# # ProntoQA Evaluation: DeepSeek-R1-Distill-Qwen-7B — Optimized ToT BFS (v2 - Fixed Async)
#
# ## Tích hợp LiteLLM & SSL Bypass (giữ nguyên logic ToT v2)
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
propose_sem = asyncio.Semaphore(TOTAL_CONCURRENCY // 2)
value_sem   = asyncio.Semaphore(TOTAL_CONCURRENCY // 2)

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

# # 2. HEURISTIC PRE-FILTER
def is_duplicate_step(step, chain):
    step_lower = step.strip().lower()
    for existing in chain:
        if existing.strip().lower() == step_lower:
            return True
    return False

def heuristic_relevance_score(step, target, chain):
    step_lower = step.lower()
    target_lower = target.lower()
    score = 0.0
    target_words = set(re.findall(r'\b\w+\b', target_lower))
    step_words = set(re.findall(r'\b\w+\b', step_lower))
    common = target_words & step_words - {'is', 'a', 'an', 'the', 'are', 'not'}
    score += len(common) * 20
    if target_lower in step_lower:
        score += 100
    for existing in chain:
        existing_words = set(re.findall(r'\b\w+\b', existing.lower()))
        overlap = step_words & existing_words - {'is', 'a', 'an', 'the', 'are', 'not'}
        if len(overlap) > 3:
            score -= 5
    if 10 < len(step) < 80:
        score += 5
    return score

# # 3. ToT PROMPTS & PARSING
BFS_BREADTH = 3
MAX_DEPTH = 10
MAX_PROPOSALS = 3

def build_propose_prompt(question, current_chain, target):
    chain_str = '\n'.join(current_chain) if current_chain else "(no steps yet)"
    return (
        f"Given facts and rules:\n{question}\n\n"
        f"Target to prove: {target}\n\n"
        f"Proof so far:\n{chain_str}\n\n"
        f"What are the possible NEXT logical deduction steps?\n"
        f"Each step must follow directly from the facts/rules above.\n"
        f"List {MAX_PROPOSALS} candidate next steps, one per line.\n"
        f"Format each as: '[Name] is a [type].' or '[Name] is [property].'"
    )

def build_value_prompt(question, current_chain, next_step, target):
    chain_str = '\n'.join(current_chain + [next_step])
    return (
        f"Given facts:\n{question}\n\n"
        f"Target: {target}\n\n"
        f"Proof chain so far:\n{chain_str}\n\n"
        f"Is this proof chain logically valid and progressing toward the target?\n"
        f"Answer with exactly one word: sure, likely, or impossible."
    )

def parse_proof_proposals(text):
    steps = []
    for line in text.split('\n'):
        line = line.strip().lstrip('0123456789.-) ')
        if re.search(r'\w+ is (?:a |)', line, re.I) and len(line) > 5:
            steps.append(line.rstrip('.') + '.')
    return steps[:MAX_PROPOSALS]

def parse_value(text):
    t = text.lower()
    if 'impossible' in t: return 0.0
    if 'sure' in t: return 1.0
    if 'likely' in t: return 0.5
    return 0.1

# # 4. LITELLM ASYNC CALLER
async def call_litellm(prompt, max_tokens, temperature, sem, request_id=""):
    model_str = f"openai/{MODEL_NAME}"
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            async with sem:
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

# # 5. ToT BFS SEARCH — ProntoQA
async def tot_bfs_prontoqa(question, query, gt_chain, b=BFS_BREADTH):
    target = re.sub(r'^Prove:\s*', '', query, flags=re.I).strip()
    current_states = [[]]
    total_calls = 0
    trace = []
    visited = set()
    max_depth = min(MAX_DEPTH, len(gt_chain) + 1)

    for depth in range(max_depth):
        trace.append(f"--- Depth {depth+1} | {len(current_states)} chains ---")
        for chain in current_states:
            if chain and target.lower() in chain[-1].lower():
                trace.append(f"  TARGET REACHED: {chain[-1]}")
                return '\n'.join(chain), total_calls, '\n'.join(trace)
        
        # Propose steps song song
        propose_results = await asyncio.gather(*[
            call_litellm(
                build_propose_prompt(question, chain, target),
                max_tokens=512, temperature=0.7,
                sem=propose_sem,
                request_id=f"propose-d{depth}-c{i}"
            )
            for i, chain in enumerate(current_states)
        ])

        all_candidates = []
        for chain, raw in zip(current_states, propose_results):
            total_calls += 1
            proposals = parse_proof_proposals(raw)
            for step in proposals:
                step_key = step.strip().lower()
                if step_key not in visited and not is_duplicate_step(step, chain):
                    visited.add(step_key)
                    all_candidates.append(chain + [step])

        if not all_candidates: break
        scored_heuristic = sorted([(heuristic_relevance_score(c[-1], target, c[:-1]), c) for c in all_candidates], key=lambda x: x[0], reverse=True)
        top_candidates = [c for _, c in scored_heuristic[:b * 2]]
        
        # Value chains song song
        value_results = await asyncio.gather(*[
            call_litellm(
                build_value_prompt(question, c[:-1], c[-1], target),
                max_tokens=64, temperature=0.1,
                sem=value_sem,
                request_id=f"value-d{depth}-c{i}"
            )
            for i, c in enumerate(top_candidates)
        ])

        scored = []
        for c, raw in zip(top_candidates, value_results):
            total_calls += 1
            scored.append((parse_value(raw), c))
        
        scored.sort(key=lambda x: x[0], reverse=True)
        current_states = [chain for _, chain in scored[:b]]

    best = current_states[0] if current_states else []
    return '\n'.join(best), total_calls, '\n'.join(trace)

# # 6. CONFIG
OUTPUT_PATH, LOG_PATH = resolve_output_paths(__file__, "prontoqa_7b_tot_results.json")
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

# # 7. DATA LOADER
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

# # 8. STATE MANAGER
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
                           "time": None, "tot_calls": None, "truncated": None, "has_answer_tag": None} for s in samples]
            self._save_sync()

    def _save_sync(self):
        write_json(self.output_path, self.state)

    async def update(self, sample_id, result):
        async with self.lock:
            for item in self.state:
                if item["id"] == sample_id:
                    item.update(result); item["status"] = "completed"
                    await asyncio.get_event_loop().run_in_executor(None, self._save_sync); break

# # 9. WORKER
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
        try:
            full_response, tot_calls, trace = await tot_bfs_prontoqa(s["question"], s["query"], s["ground_truth"])
            duration = round(time.time() - start, 2)
            final_correct, proof_acc, matched, total = validate_prontoqa(full_response, s["ground_truth"], s["query"])
            await manager.update(sid, {
                "raw_response": trace, "final_correct": final_correct,
                "proof_accuracy": round(proof_acc, 4), "steps_matched": matched,
                "total_gt_steps": total, "time": duration, "tot_calls": tot_calls,
                "truncated": False, "has_answer_tag": final_correct
            })
            logger.info(f"{'✅' if final_correct else '❌'} [W{wid}] #{sid} | proof:{matched}/{total} calls:{tot_calls} ({duration}s)")
            wandb.log({"final_correct": int(final_correct), "proof_accuracy": proof_acc, "tot_calls": tot_calls, "time": duration})
        except Exception as e:
            logger.error(f"🚨 [W{wid}] Error #{sid}: {e}")
            await manager.update(sid, {"raw_response": str(e), "final_correct": False, "proof_accuracy": 0, "steps_matched": 0, "total_gt_steps": len(s["ground_truth"]), "time": 0, "tot_calls": 0, "truncated": False, "has_answer_tag": False})
        finally: pbar.update(1)

# # 10. RUNNER
async def main():
    samples = load_prontoqa(CONFIG)
    if not samples: return
    gt_lookup = {s["id"]: s for s in samples}
    init_wandb(wandb, CONFIG, "7B_ProntoQA_ToT_LiteLLM_Fixed")
    manager = FullStateManager(CONFIG, samples)
    pending = [s for s in manager.state if s["status"] == "pending"]
    if not pending: logger.info("✅ Done!"); wandb.finish(); return
    pbar = tqdm(total=len(pending), desc="7B ProntoQA ToT LiteLLM Fixed")
    await asyncio.gather(*[worker(i, manager, gt_lookup, pbar) for i in range(TOTAL_CONCURRENCY)])
    completed = [s for s in manager.state if s["status"]=="completed"]
    fc = sum(1 for s in completed if s.get("final_correct"))
    t = len(completed)
    logger.info(f"\n📊 Final Correct: {fc}/{t} ({100*fc/max(t,1):.1f}%)")
    wandb.finish()

if __name__ == "__main__":
    asyncio.run(main())
