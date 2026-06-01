# # ProntoQA Evaluation: DeepSeek-R1-0528-Qwen3-8B — Chain-of-Thought (CoT)

import os, json, re, time, asyncio
from tqdm.asyncio import tqdm
import wandb

from pathlib import Path
import sys

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

from _runtime import AsyncLLMClient, init_wandb, resolve_output_paths, setup_logging, write_json

MODEL_NAME = os.environ.get("MODEL_NAME", "Qwen/Qwen3-4B-Thinking-2507-FP8")
API_BASE_URL = os.environ.get(
    "MODEL_API_BASE_URL",
    "https://qwenthinking-nr6so7ef-8000.serverless.fptcloud.com/v1",
)
API_KEY = os.environ.get("MODEL_API_KEY", os.environ.get("OPENAI_API_KEY", "none"))
TOTAL_CONCURRENCY = int(os.environ.get("MODEL_CONCURRENCY", "32"))
REQUEST_TIMEOUT = float(os.environ.get("MODEL_TIMEOUT", "300"))
MAX_RETRIES = int(os.environ.get("MODEL_MAX_RETRIES", "3"))
LOG_LEVEL = os.environ.get("PIPELINE_LOG_LEVEL", "INFO")


# # 1. Extraction & Validation — ProntoQA
def extract_proof_steps(text):
    matches = list(re.finditer(r'<answer>(.*?)(?:</answer>|$)', text, re.S | re.I))
    if matches:
        proof_text = matches[-1].group(1).strip()
    else:
        proof_text = text
    lines = [l.strip().rstrip('.') + '.' for l in proof_text.split('\n') if l.strip()]
    proof_steps = [l for l in lines if re.search(r'\w+ is (?:a |)', l, re.I)]
    return proof_steps

def validate_prontoqa(raw_response, ground_truth_chain, query):
    raw_lower = raw_response.lower()
    final_gt = ground_truth_chain[-1].strip().lower() if ground_truth_chain else ""
    query_statement = re.sub(r'^Prove:\s*', '', query, flags=re.I).strip().lower()
    final_correct = (final_gt in raw_lower) or (query_statement in raw_lower)
    total = len(ground_truth_chain)
    matched = sum(1 for step in ground_truth_chain if step.strip().lower() in raw_lower)
    accuracy = matched / total if total > 0 else 0.0
    return final_correct, accuracy, matched, total

# # 2. Configuration — 8B CoT
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "16000"))
TEMPERATURE = float(os.environ.get("TEMPERATURE", "0.3"))
OUTPUT_PATH, LOG_PATH = resolve_output_paths(__file__, "prontoqa_8b_cot_results.json")
logger = setup_logging(LOG_PATH, LOG_LEVEL)

CONFIG = {
    "model_name": MODEL_NAME,
    "api_base_url": API_BASE_URL,
    "dataset_path": os.environ.get("DATASET_PATH", "/kaggle/input/prontoqa-hard/prontoqa_hard.json"),
    "output_path": str(OUTPUT_PATH),
    "log_path": str(LOG_PATH),
    "limit": 90,
    "concurrency": TOTAL_CONCURRENCY,
    "wandb_project": "ProntoQA_DeepSeek8B",
    "wandb_key": os.environ.get("WANDB_API_KEY", ""),
}

def build_prompt(question, query):
    return (
        f"Given the following facts and rules:\n{question}\n\n"
        f"{query}\n\n"
        f"Think step by step. At each step:\n"
        f"1. Identify what you currently know about the entity\n"
        f"2. Find which rule from the facts above applies\n"
        f"3. Apply the rule to derive a new fact\n"
        f"4. Continue until you reach the conclusion\n\n"
        f"Show your reasoning, then put your final proof chain inside <answer> tags.\n"
        f"Write one step per line.\n"
        f"Example format:\n<answer>\nX is a Y.\nX is propZ.\nX is a propZ Y.\nEvery propZ Y is a W.\nX is a W.\n</answer>"
    )

# # 3. Data Loader
def load_prontoqa(config):
    with open(config["dataset_path"], 'r', encoding='utf-8') as f:
        data = json.load(f)
    samples = []
    for i, entry in enumerate(data[:config["limit"]]):
        test = entry["test_example"]
        samples.append({"id": i, "question": test["question"], "query": test["query"],
                        "ground_truth": test["chain_of_thought"], "num_hops": len(test["chain_of_thought"])})
    return samples

# # 4. State Manager
class FullStateManager:
    def __init__(self, config, samples):
        self.output_path = config["output_path"]
        self.lock = asyncio.Lock()
        if os.path.exists(self.output_path):
            with open(self.output_path, 'r', encoding='utf-8') as f: self.state = json.load(f)
            for item in self.state:
                if item["status"] == "running": item["status"] = "pending"
        else:
            logger.info(f"📄 Pre-creating output for {len(samples)} samples...")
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

# # 5. Model Pool & Worker
llm_client = AsyncLLMClient(
    model=MODEL_NAME,
    base_url=API_BASE_URL,
    api_key=API_KEY,
    concurrency=TOTAL_CONCURRENCY,
    timeout=REQUEST_TIMEOUT,
    max_retries=MAX_RETRIES,
    logger=logger,
)


samples = load_prontoqa(CONFIG)
gt_lookup = {s["id"]: s for s in samples}

async def worker(wid, manager, pbar):
    while True:
        sid, question, query, gt_chain = None, None, None, None
        async with manager.lock:
            for item in manager.state:
                if item["status"] == "pending":
                    item["status"] = "running"; sid = item["id"]
                    s = gt_lookup[sid]; question, query, gt_chain = s["question"], s["query"], s["ground_truth"]; break
        if sid is None: break
        start_time = time.time()
        try:
            prompt = build_prompt(question, query)
            result = await llm_client.generate(
                prompt,
                max_tokens=MAX_TOKENS,
                temperature=TEMPERATURE,
                request_id=f"worker-{wid}",
            )
            raw = result.text; duration = round(time.time()-start_time, 2)
            final_correct, proof_acc, matched, total = validate_prontoqa(raw, gt_chain, query)
            truncated = result.finish_reason == 'length'
            has_tag = bool(re.search(r'<answer>', raw, re.I))
            await manager.update(sid, {"raw_response": raw, "final_correct": final_correct,
                "proof_accuracy": round(proof_acc, 4), "steps_matched": matched,
                "total_gt_steps": total, "time": duration, "truncated": truncated, "has_answer_tag": has_tag})
            tw = " ⚠️TRUNC" if truncated else ""
            logger.info(f"{'✅' if final_correct else '❌'} [W{wid}] #{sid} | {query[:50]}... | proof:{matched}/{total} ({duration}s){tw}")
            wandb.log({"final_correct": int(final_correct), "proof_accuracy": proof_acc,
                       "truncated": int(truncated), "has_answer_tag": int(has_tag), "time": duration})
        except Exception as e:
            logger.info(f"🚨 [W{wid}] Error #{sid}: {e}")
            await manager.update(sid, {"raw_response":"","final_correct":False,"proof_accuracy":0,
                                       "steps_matched":0,"total_gt_steps":len(gt_chain),"time":0,
                                       "truncated":False,"has_answer_tag":False,"error":str(e)})
        finally: pbar.update(1)

# # 6. Runner
async def main():
    init_wandb(wandb, CONFIG, "8B_CoT")
    manager = FullStateManager(CONFIG, samples)
    pending = [s for s in manager.state if s["status"] == "pending"]
    if not pending: logger.info("✅ Done!"); wandb.finish(); return
    logger.info(f"🚀 [8B ProntoQA CoT] {len(pending)} samples via API service...")
    pbar = tqdm(total=len(pending), desc="8B ProntoQA CoT")
    await asyncio.gather(*[worker(i, manager, pbar) for i in range(TOTAL_CONCURRENCY)])
    completed = [s for s in manager.state if s["status"]=="completed"]
    fc = sum(1 for s in completed if s.get("final_correct")); tc = sum(1 for s in completed if s.get("truncated"))
    tg = sum(1 for s in completed if s.get("has_answer_tag")); t = len(completed)
    avg_proof = sum(s.get("proof_accuracy",0) for s in completed) / max(t,1)
    logger.info(f"\n{'='*60}\n📊 Final Correct: {fc}/{t} ({100*fc/max(t,1):.1f}%)\n📊 Avg Proof Accuracy: {100*avg_proof:.1f}%\n📊 Format: {tg}/{t} | Truncated: {tc}/{t}\n{'='*60}")
    wandb.finish()

if __name__ == "__main__":
    asyncio.run(main())
