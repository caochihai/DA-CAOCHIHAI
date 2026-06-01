# # ProntoQA Evaluation: DeepSeek-R1-Distill-Qwen-7B — Chain-of-Thought (CoT)
#
# ## Tích hợp LiteLLM & SSL Bypass
#
import os
os.environ["SSL_VERIFY"] = "false"
os.environ["CURL_CA_BUNDLE"] = ""
os.environ["REQUESTS_CA_BUNDLE"] = ""
os.environ["PYTHONHTTPSVERIFY"] = "0"

import ssl
ssl._create_default_https_context = ssl._create_unverified_context

import json, re, time, asyncio
import pandas as pd
import litellm
from litellm import acompletion
from tqdm.asyncio import tqdm
from pathlib import Path
import sys

litellm.ssl_verify = False
litellm.set_verbose = False

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

from _runtime import get_wandb, init_wandb, resolve_output_paths, setup_logging, write_json

wandb = get_wandb()

MODEL_NAME        = os.environ.get("MODEL_NAME", "RedHatAI/DeepSeek-R1-Distill-Qwen-7B-FP8-dynamic")
API_BASE_URL      = os.environ.get("MODEL_API_BASE_URL", "https://my-container-distil-e4s7enuy-8000.serverless.fptcloud.com/v1")
API_KEY           = "your_api_key"
TOTAL_CONCURRENCY = int(os.environ.get("MODEL_CONCURRENCY", "32"))
REQUEST_TIMEOUT   = float(os.environ.get("MODEL_TIMEOUT", "300"))
MAX_RETRIES       = int(os.environ.get("MODEL_MAX_RETRIES", "3"))
LOG_LEVEL         = os.environ.get("PIPELINE_LOG_LEVEL", "INFO")

# Semaphore để kiểm soát concurrency
semaphore = asyncio.Semaphore(TOTAL_CONCURRENCY)

# # 1. PRONTOQA VALIDATION
def validate_prontoqa(raw_response, ground_truth_chain, query):
    raw_lower = raw_response.lower()
    final_gt = ground_truth_chain[-1].strip().lower() if ground_truth_chain else ""
    query_statement = re.sub(r'^Prove:\s*', '', query, flags=re.I).strip().lower()
    final_correct = (final_gt in raw_lower) or (query_statement in raw_lower)
    total = len(ground_truth_chain)
    matched = sum(1 for step in ground_truth_chain if step.strip().lower() in raw_lower)
    accuracy = matched / total if total > 0 else 0.0
    return final_correct, accuracy, matched, total

# # 2. LITELLM ASYNC CALLER
async def call_litellm(prompt, max_tokens, temperature, request_id=""):
    model_str = f"openai/{MODEL_NAME}"
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            async with semaphore:
                response = await acompletion(
                    model=model_str,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=max_tokens,
                    temperature=temperature,
                    api_base=API_BASE_URL,
                    api_key=API_KEY,
                    timeout=REQUEST_TIMEOUT,
                )
                return response.choices[0].message.content or ""
        except Exception as e:
            logger.warning(f"LiteLLM retry id={request_id} attempt={attempt}/{MAX_RETRIES} error={e}")
            if attempt < MAX_RETRIES:
                await asyncio.sleep(2 ** attempt)
            else:
                raise

# # 3. CONFIG
OUTPUT_PATH, LOG_PATH = resolve_output_paths(__file__, "prontoqa_7b_cot_results.json")
logger = setup_logging(LOG_PATH, LOG_LEVEL)

CONFIG = {
    "model_name": MODEL_NAME,
    "api_base_url": API_BASE_URL,
    "dataset_path": os.environ.get("DATASET_PATH", str(Path(__file__).resolve().parents[2] / "dataset" / "data" / "prontoqa" / "prontoqa_combined_285.json")),
    "output_path": str(OUTPUT_PATH),
    "log_path": str(LOG_PATH),
    "limit": None,
    "concurrency": TOTAL_CONCURRENCY,
    "wandb_project": "ProntoQA_DeepSeek7B",
    "wandb_key": os.environ.get("WANDB_API_KEY", ""),
}

# # 4. DATA LOADER
def load_prontoqa(config):
    if not os.path.exists(config["dataset_path"]):
        return []
    with open(config["dataset_path"], 'r', encoding='utf-8') as f:
        data = json.load(f)
    samples = []
    limit = config["limit"] or len(data)
    for i, entry in enumerate(data[:limit]):
        test = entry["test_example"]
        samples.append({"id": i, "question": test["question"], "query": test["query"],
                        "ground_truth": test["chain_of_thought"], "num_hops": len(test["chain_of_thought"])})
    return samples

# # 5. STATE MANAGER
class FullStateManager:
    def __init__(self, config, samples):
        self.output_path = config["output_path"]
        self.lock = asyncio.Lock()
        if os.path.exists(self.output_path):
            with open(self.output_path, 'r', encoding='utf-8') as f:
                self.state = json.load(f)
            for item in self.state:
                if item["status"] == "running": item["status"] = "pending"
        else:
            self.state = [{"id": s["id"], "query": s["query"], "num_hops": s["num_hops"],
                           "status": "pending", "raw_response": None, "final_correct": None,
                           "proof_accuracy": None, "steps_matched": None, "total_gt_steps": None,
                           "time": None, "truncated": None, "has_answer_tag": None} for s in samples]
            self._save_sync()

    def _save_sync(self):
        write_json(self.output_path, self.state)

    async def update(self, sample_id, result):
        async with self.lock:
            for item in self.state:
                if item["id"] == sample_id:
                    item.update(result); item["status"] = "completed"
                    await asyncio.get_event_loop().run_in_executor(None, self._save_sync); break

# # 6. WORKER
async def worker(wid, manager, gt_lookup, pbar):
    while True:
        sid = None
        async with manager.lock:
            for item in manager.state:
                if item["status"] == "pending":
                    item["status"] = "running"; sid = item["id"]; break
        if sid is None: break
        s = gt_lookup[sid]
        start = time.time()
        prompt = f"Facts:\n{s['question']}\n\nTarget:\n{s['query']}\nShow your step-by-step reasoning and end with the final factual statement."
        try:
            raw = await call_litellm(prompt, max_tokens=1024, temperature=0.3, request_id=f"cot-{sid}")
            duration = round(time.time() - start, 2)
            final_correct, proof_acc, matched, total = validate_prontoqa(raw, s["ground_truth"], s["query"])
            await manager.update(sid, {
                "raw_response": raw, "final_correct": final_correct,
                "proof_accuracy": round(proof_acc, 4), "steps_matched": matched,
                "total_gt_steps": total, "time": duration, "truncated": False, "has_answer_tag": final_correct
            })
            logger.info(f"{'✅' if final_correct else '❌'} [W{wid}] #{sid} | proof:{matched}/{total} ({duration}s)")
            wandb.log({"final_correct": int(final_correct), "proof_accuracy": proof_acc, "time": duration})
        except Exception as e:
            logger.error(f"🚨 [W{wid}] Error #{sid}: {e}")
            await manager.update(sid, {"raw_response": str(e), "final_correct": False, "proof_accuracy": 0, "steps_matched": 0, "total_gt_steps": len(s["ground_truth"]), "time": 0, "truncated": False, "has_answer_tag": False})
        finally: pbar.update(1)

# # 7. RUNNER
async def main():
    samples = load_prontoqa(CONFIG)
    if not samples: return
    gt_lookup = {s["id"]: s for s in samples}
    init_wandb(wandb, CONFIG, "7B_ProntoQA_CoT_LiteLLM")
    manager = FullStateManager(CONFIG, samples)
    pending = [s for s in manager.state if s["status"] == "pending"]
    if not pending: logger.info("✅ Done!"); wandb.finish(); return
    pbar = tqdm(total=len(pending), desc="7B ProntoQA CoT LiteLLM")
    await asyncio.gather(*[worker(i, manager, gt_lookup, pbar) for i in range(TOTAL_CONCURRENCY)])
    wandb.finish()

if __name__ == "__main__":
    asyncio.run(main())
