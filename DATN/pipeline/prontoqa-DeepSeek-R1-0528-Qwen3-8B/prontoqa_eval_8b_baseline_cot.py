# # ProntoQA Evaluation: DeepSeek-R1-0528-Qwen3-8B — Automated Full Benchmark
#
import os, json, re, time, asyncio, argparse, aiofiles
from dotenv import load_dotenv
load_dotenv() 

os.environ["SSL_VERIFY"] = "false"
os.environ["CURL_CA_BUNDLE"] = ""
os.environ["REQUESTS_CA_BUNDLE"] = ""
os.environ["PYTHONHTTPSVERIFY"] = "0"

import ssl
ssl._create_default_https_context = ssl._create_unverified_context

import pandas as pd
import litellm
from litellm import acompletion
from tqdm.asyncio import tqdm
from pathlib import Path
from pydantic import BaseModel
import sys

litellm.ssl_verify = False
litellm.set_verbose = False
litellm.suppress_debug_info = True
os.environ["LITELLM_LOG"] = "ERROR"

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

from _runtime import resolve_output_paths, setup_logging, write_json

# ── 1. CONFIGURATION ─────────────────────────────────────────────────────────
MODEL_NAME        = os.environ.get("MODEL_NAME", "enferAI/DeepSeek-R1-0528-Qwen3-8B-FP8-dynamic")
API_BASE_URL      = os.environ.get("MODEL_API_BASE_URL", "https://my-container-qtamb-2r7h13ku-8000.serverless.fptcloud.com/v1")
API_KEY           = "your_api_key" 
JUDGE_MODEL       = "openai/gpt-4o-mini"
DATASET_PATH      = str(Path(__file__).resolve().parents[2] / "dataset" / "data" / "prontoqa" / "prontoqa_full_benchmark.json")

# ── 2. LLM-AS-A-JUDGE LOGIC ──────────────────────────────────────────────────
async def validate_smart(raw_response, ground_truth_chain, query, logger, pbar):
    total_steps = len(re.split(r'\n|\.', ground_truth_chain)) - 1
    if total_steps <= 0: total_steps = 1
    prompt = f"Mục tiêu: {query}\nChuỗi chuẩn: {ground_truth_chain}\nAI trả lời: {raw_response}\nTrả về JSON: {{\"final_correct\": bool, \"steps_matched\": int (trong {total_steps} bước)}}"
    
    # Thêm Retry cho Judge để tránh Rate Limit của OpenAI
    for attempt in range(1, 4):
        try:
            response = await acompletion(model=JUDGE_MODEL, messages=[{"role": "user", "content": prompt}], response_format={"type": "json_object"}, temperature=0.0)
            result = json.loads(response.choices[0].message.content)
            final_correct = result.get("final_correct", False)
            matched = min(result.get("steps_matched", 0), total_steps)
            return final_correct, (matched / total_steps if total_steps > 0 else 0.0)
        except Exception as e:
            if "rate_limit" in str(e).lower():
                pbar.write(f"⏳ Judge Rate Limited. Thử lại lần {attempt} sau 2s...")
                await asyncio.sleep(2)
                continue
            pbar.write(f"⚠️ Judge Error: {e}")
            break
            
    return (query.lower() in raw_response.lower()), 0.0

# ── 3. STATE MANAGER ─────────────────────────────────────────────────────────
class OptimizedStateManager:
    def __init__(self, output_path, samples):
        self.output_path = output_path
        self.lock = asyncio.Lock()
        self.save_threshold = 10
        self.unsaved_updates = 0
        if os.path.exists(self.output_path) and os.path.getsize(self.output_path) > 0:
            try:
                with open(self.output_path, 'r', encoding='utf-8') as f: self.state = json.load(f)
                for item in self.state:
                    if item["status"] in ["running", "failed"]: item["status"] = "pending"
            except:
                self.state = [{"id": s["id"], "category": s.get("category",""), "status": "pending", "final_correct": None, "proof_accuracy": None, "time": None} for s in samples]
                write_json(self.output_path, self.state)
        else:
            self.state = [{"id": s["id"], "category": s.get("category",""), "status": "pending", "final_correct": None, "proof_accuracy": None, "time": None} for s in samples]
            write_json(self.output_path, self.state)

    async def _async_save(self):
        async with aiofiles.open(self.output_path, mode='w', encoding='utf-8') as f:
            await f.write(json.dumps(self.state, ensure_ascii=False, indent=2))

    async def update(self, sample_id, result):
        async with self.lock:
            for item in self.state:
                if item["id"] == sample_id:
                    item.update(result); item["status"] = "completed"; self.unsaved_updates += 1; break
            if self.unsaved_updates >= self.save_threshold:
                await self._async_save(); self.unsaved_updates = 0

    async def force_save(self):
        async with self.lock:
            if self.unsaved_updates > 0: await self._async_save(); self.unsaved_updates = 0

# ── 4. RUNNER ENGINE ─────────────────────────────────────────────────────────
async def run_evaluation(mode, concurrency):
    filename = f"prontoqa_8b_{mode}_results.json"
    out_path, log_path = resolve_output_paths(__file__, filename)
    logger = setup_logging(log_path, "INFO")
    with open(DATASET_PATH, 'r', encoding='utf-8') as f: data = json.load(f)
    manager = OptimizedStateManager(str(out_path), data)
    semaphore = asyncio.Semaphore(concurrency)
    pending = [s for s in manager.state if s["status"]=="pending"]
    if not pending: print(f"✅ 8B {mode.upper()} done."); return
    pbar = tqdm(total=len(pending), desc=f"8B {mode.upper()}", dynamic_ncols=True)

    async def call_llm(prompt, sid):
        for attempt in range(1, 6):
            try:
                async with semaphore:
                    res = await acompletion(model=f"openai/{MODEL_NAME}", messages=[{"role":"user","content":prompt}], max_tokens=(512 if mode=="baseline" else 3072), temperature=(0.1 if mode=="baseline" else 0.3), api_base=API_BASE_URL, api_key=API_KEY, timeout=300)
                    return res.choices[0].message.content or ""
            except Exception as e:
                pbar.write(f"🔄 Retry #{attempt} for {sid}: {e}"); await asyncio.sleep(attempt * 5)
        raise Exception(f"Failed {sid}")

    async def worker():
        while True:
            sid = None
            async with manager.lock:
                for item in manager.state:
                    if item["status"] == "pending": item["status"] = "running"; sid = item["id"]; break
            if sid is None: break
            s = next(x for x in data if x["id"] == sid)
            prompt = f"Facts:\n{s['context']}\n\nQuery:\n{s['query']}\n"
            prompt += "Show reasoning and end with final statement." if mode == "cot" else "Answer with only the final factual statement."
            start = time.time()
            try:
                raw = await call_llm(prompt, sid)
                correct, acc = await validate_smart(raw, s["chain_of_thought"], s["query"], logger, pbar)
                await manager.update(sid, {"raw_response": raw, "final_correct": correct, "proof_accuracy": round(acc, 4), "time": round(time.time()-start, 2)})
            except Exception as e:
                pbar.write(f"❌ Error {sid}: {e}")
                async with manager.lock:
                    for item in manager.state:
                        if item["id"] == sid: item["status"] = "pending"; break 
            finally: pbar.update(1)

    await asyncio.gather(*[worker() for _ in range(concurrency)])
    await manager.force_save(); pbar.close()

async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--concurrency", type=int, default=10) # Giảm mặc định xuống 10
    args = parser.parse_args()
    
    print("🚀 [PHASE 1] 8B BASELINE")
    await run_evaluation("baseline", args.concurrency)
    print("\n🚀 [PHASE 2] 8B COT")
    await run_evaluation("cot", args.concurrency)

if __name__ == "__main__": asyncio.run(main())