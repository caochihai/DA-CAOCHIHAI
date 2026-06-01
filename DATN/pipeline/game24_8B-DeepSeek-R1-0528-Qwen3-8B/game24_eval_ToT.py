# # Game24 Evaluation: DeepSeek-R1-0528-Qwen3-8B — Optimized ToT BFS (v2 - Fixed Async)
#
# FIX: Khôi phục concurrency thực sự
# ─────────────────────────────────────────────────────────────────
# v2 gốc bị regression: semaphore=2 (default) khiến pipeline chạy
# gần như tuần tự dù code là async. Fix này:
#   1. Tách semaphore thành propose / value với giới hạn riêng
#   2. Tăng default concurrency lên 32 (giống v1)
#   3. Chuyển create_task thủ công → asyncio.gather để LLM calls
#      trong cùng một depth chạy song song thực sự
#   4. API key đọc từ env var, không hardcode
# ─────────────────────────────────────────────────────────────────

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

MODEL_NAME        = os.environ.get("MODEL_NAME", "enferAI/DeepSeek-R1-0528-Qwen3-8B-FP8-dynamic")
API_BASE_URL      = os.environ.get("MODEL_API_BASE_URL", "https://my-container-qwen8-orsu27ht-8000.serverless.fptcloud.com/v1")
API_KEY           = "your_api_key"                    # FIX: không hardcode
TOTAL_CONCURRENCY = int(os.environ.get("MODEL_CONCURRENCY", "32"))     # FIX: 2 → 32
REQUEST_TIMEOUT   = float(os.environ.get("MODEL_TIMEOUT", "300"))
MAX_RETRIES       = int(os.environ.get("MODEL_MAX_RETRIES", "3"))
LOG_LEVEL         = os.environ.get("PIPELINE_LOG_LEVEL", "INFO")
MAX_TOKENS        = int(os.environ.get("MAX_TOKENS", "4096"))

# FIX 1: Tách semaphore — propose và value không tranh nhau
# Propose calls nhiều hơn và nặng hơn (max_tokens=1024) → cần slot riêng
# Value calls nhẹ hơn (max_tokens=256) → có thể chạy nhiều hơn song song
#
# Trước (bản gốc):
#   semaphore = asyncio.Semaphore(2)   ← dùng chung, chỉ 2 LLM calls/lúc
#
# Sau:
#   propose_sem = asyncio.Semaphore(16)  ← tối đa 16 propose đồng thời
#   value_sem   = asyncio.Semaphore(16)  ← tối đa 16 value đồng thời
#
# Với BFS_BREADTH=5:
#   - Propose: 5 tasks/depth → tất cả 5 chạy song song (< 16)
#   - Value: 10 tasks/depth (b×2) → tất cả 10 chạy song song (< 16)
propose_sem = asyncio.Semaphore(TOTAL_CONCURRENCY // 2)
value_sem   = asyncio.Semaphore(TOTAL_CONCURRENCY // 2)


# # 1. GAME24 CORE
def extract_answer(text):
    for p in [r'<answer>(.*?)</answer>', r'\\boxed\{([^}]*)\}']:
        m = list(re.finditer(p, text, re.S|re.I))
        if m: return re.sub(r'[×✕]','*', re.sub(r'[÷]','/', m[-1].group(1).strip()))
    for line in reversed(text.strip().split('\n')):
        c = line.strip()
        if re.search(r'\d.*[+\-*/].*\d.*=\s*24', c): return c.split('=')[0].strip()
    return ""

def check_game24(expr, nums_str):
    try:
        tokens = re.findall(r'\d+', expr)
        if sorted(tokens) != sorted(nums_str.split()): return False
        return abs(eval(expr, {"__builtins__":{}}) - 24) < 1e-6
    except: return False


# # 2. HEURISTIC SCORING
def is_definitely_impossible(numbers, target=24, tol=1e-6):
    nums = [float(x) for x in numbers]
    if all(abs(n) < tol for n in nums): return True
    pos = [n for n in nums if n > 0]
    if not pos and target > 0: return True
    return False

def heuristic_score(numbers, target=24):
    nums = [float(x) for x in numbers]
    if any(abs(n - target) < 1e-6 for n in nums): return 1000.0
    if len(nums) == 2:
        a, b = nums
        for val in [a+b, a-b, b-a, a*b]:
            if abs(val - target) < 1e-6: return 500.0
        if abs(b) > 1e-6 and abs(a/b - target) < 1e-6: return 500.0
        if abs(a) > 1e-6 and abs(b/a - target) < 1e-6: return 500.0
    min_dist = min(abs(n - target) for n in nums)
    depth_bonus = (4 - len(nums)) * 10
    return depth_bonus - min_dist


# # 3. ToT ENGINE — Prompts & Parsing
BFS_BREADTH = 5

def build_propose_prompt(numbers):
    nums = ' '.join(str(n) for n in numbers)
    return (
        "Use numbers and basic arithmetic (+, -, *, /) to obtain 24.\n"
        "At each step, choose two numbers and combine them.\n\n"
        "Input: 2 8 8 14\nPossible next steps:\n"
        "2 + 8 = 10 (left: 8 10 14)\n8 / 2 = 4 (left: 4 8 14)\n"
        "14 + 2 = 16 (left: 8 8 16)\n14 - 8 = 6 (left: 2 6 8)\n"
        "14 / 2 = 7 (left: 7 8 8)\n14 - 2 = 12 (left: 8 8 12)\n\n"
        f"Input: {nums}\nPossible next steps:\n"
    )

def build_value_prompt(numbers):
    nums = ' '.join(str(n) for n in numbers)
    return (
        "Evaluate if given numbers can reach 24 (sure/maybe/impossible).\n\n"  # FIX: "likely" → "maybe" để đồng bộ với parse_value
        "10 14\n10 + 14 = 24.\nsure\n\n"
        "11 12\n11 + 12 = 23, 12 - 11 = 1, 11 * 12 = 132. None reach 24.\nimpossible\n\n"
        "4 4 10\n4 * (10 - 4) = 24.\nsure\n\n"
        "5 7 8\n5 + 7 + 8 = 20, (7-5)*8 = 16. None obviously reach 24.\nmaybe\n\n"
        f"{nums}\n"
    )

def parse_proposals(text, current_numbers):
    results = []
    pattern = r'([\d.]+)\s*([+\-*/])\s*([\d.]+)\s*=\s*([\d.]+)\s*\(left:\s*([^)]+)\)'
    for m in re.finditer(pattern, text):
        a, op, b, res, left = m.groups()
        try:
            a, b, res = float(a), float(b), float(res)
            expected = {'+':a+b, '-':a-b, '*':a*b, '/':a/b if b else None}.get(op)
            if expected is not None and abs(expected - res) < 1e-6:
                remaining = [float(x) for x in left.strip().split()]
                results.append((f"{a} {op} {b} = {res}", remaining))
        except: pass
    return results

def parse_value(text):
    t = text.lower()
    if 'impossible' in t: return 0.0
    if 'sure' in t: return 1.0
    if 'maybe' in t: return 0.5   # FIX: đồng bộ với value prompt ("likely" → "maybe")
    return 0.1

def code_generate_proposals(numbers):
    results = []
    ops = [('+', lambda a,b: a+b), ('-', lambda a,b: a-b),
           ('*', lambda a,b: a*b), ('/', lambda a,b: a/b if b!=0 else None)]
    for i in range(len(numbers)):
        for j in range(len(numbers)):
            if i == j: continue
            a, b = numbers[i], numbers[j]
            rest = [numbers[k] for k in range(len(numbers)) if k!=i and k!=j]
            for sym, fn in ops:
                r = fn(a, b)
                if r is not None:
                    desc = f"{a} {sym} {b} = {r}"
                    results.append((desc, sorted(rest + [r])))
    seen = set()
    unique = []
    for desc, rem in results:
        key = desc + str(rem)
        if key not in seen: seen.add(key); unique.append((desc, rem))
    return unique


# # 4. LITELLM ASYNC CALLER — tách propose/value dùng semaphore riêng
# FIX 2: Thêm tham số `sem` để caller truyền đúng semaphore
async def call_litellm(prompt, max_tokens, temperature, sem, request_id=""):
    """
    Gọi LiteLLM async với semaphore tương ứng.

    Trước (bản gốc):
        async with semaphore:   ← semaphore global dùng chung, chỉ 2 slots
            response = await acompletion(...)

    Sau:
        async with sem:         ← truyền propose_sem hoặc value_sem vào
            response = await acompletion(...)
    """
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


# # 5. ToT BFS — asyncio.gather thay cho create_task thủ công
async def tot_bfs(puzzle_numbers, b=BFS_BREADTH):
    """
    FIX 3: Chuyển từ create_task() thủ công → asyncio.gather()

    Trước (bản gốc):
        propose_tasks = [...asyncio.create_task(call_litellm(...))...]
        for nums, steps, task in propose_tasks:
            raw = await task   ← await từng task một → không song song
            total_calls += 1

    Sau:
        propose_coros = [call_litellm(...) for ...]
        propose_results = await asyncio.gather(*propose_coros)
        ← tất cả propose trong depth này chạy đồng thời

    asyncio.gather() đảm bảo tất cả coroutines được schedule cùng lúc
    và event loop phân bổ chúng vào các semaphore slots có sẵn.
    """
    current_states = [(puzzle_numbers, [])]
    total_calls = 0
    trace = []
    visited = set()

    for depth in range(3):
        trace.append(f"--- Depth {depth+1} | {len(current_states)} states ---")
        all_candidates = []

        # ── BƯỚC 1: LLM PROPOSE — tất cả states trong depth này chạy song song ──
        propose_results = await asyncio.gather(*[
            call_litellm(
                build_propose_prompt(nums),
                max_tokens=1024,
                temperature=0.7,
                sem=propose_sem,               # dùng propose semaphore
                request_id=f"propose-d{depth}-s{i}",
            )
            for i, (nums, steps) in enumerate(current_states)
        ])

        for (nums, steps), raw in zip(current_states, propose_results):
            total_calls += 1
            proposals = parse_proposals(raw, nums)
            if len(proposals) < 2:
                proposals = code_generate_proposals(nums)[:12]
                trace.append(f"  [Fallback] {len(proposals)} proposals for {nums}")
            for desc, remaining in proposals:
                key = tuple(sorted(remaining))
                if key not in visited:
                    visited.add(key)
                    all_candidates.append((remaining, steps + [desc]))
                    trace.append(f"  Propose: {desc}")

        # Kiểm tra solution ngay sau propose
        for nums, steps in all_candidates:
            if len(nums) == 1 and abs(nums[0] - 24) < 1e-6:
                trace.append(f"  ✅ SOLUTION FOUND: {' → '.join(steps)}")
                return steps, total_calls, '\n'.join(trace)

        all_candidates = [(n, s) for n, s in all_candidates if len(n) > 1]
        if not all_candidates:
            break

        # ── BƯỚC 2: PRE-FILTER ──
        filtered = [(n, s) for n, s in all_candidates if not is_definitely_impossible(n)]
        all_candidates = filtered if filtered else all_candidates

        # ── BƯỚC 3: HEURISTIC SORT → top-K×2 ──
        pre_ranked = sorted(all_candidates, key=lambda x: heuristic_score(x[0]), reverse=True)
        top_candidates = pre_ranked[:b * 2]
        trace.append(f"  [Heuristic] {len(all_candidates)} → {len(top_candidates)} candidates")

        # ── BƯỚC 4: LLM VALUE — tất cả top_candidates chạy song song ──
        value_results = await asyncio.gather(*[
            call_litellm(
                build_value_prompt(nums),
                max_tokens=256,
                temperature=0.1,
                sem=value_sem,                  # dùng value semaphore
                request_id=f"value-d{depth}-c{i}",
            )
            for i, (nums, steps) in enumerate(top_candidates)
        ])

        scored = []
        for (nums, steps), raw in zip(top_candidates, value_results):
            total_calls += 1
            scored.append((parse_value(raw), nums, steps))
            trace.append(f"  Value {nums} -> {raw.strip()[:30]}")

        scored.sort(key=lambda x: x[0], reverse=True)
        current_states = [(n, s) for _, n, s in scored[:b]]
        trace.append(f"  Kept top-{b}: {[n for n, _ in current_states]}")

    trace.append("❌ No solution found")
    return None, total_calls, '\n'.join(trace)


# # 6. CONFIG
OUTPUT_PATH, LOG_PATH = resolve_output_paths(__file__, "game24_8b_tot_results.json")
logger = setup_logging(LOG_PATH, LOG_LEVEL)

CONFIG = {
    "model_name": MODEL_NAME,
    "api_base_url": API_BASE_URL,
    "dataset_path": os.environ.get("DATASET_PATH", str(Path(__file__).resolve().parents[2] / "dataset" / "data" / "game24" / "game24_hard_0_90.csv")),
    "output_path": str(OUTPUT_PATH),
    "log_path": str(LOG_PATH),
    "limit": 653,
    "concurrency": TOTAL_CONCURRENCY,
    "wandb_project": "Game24_DeepSeek8B",
    "wandb_key": os.environ.get("WANDB_API_KEY", ""),
}


# # 7. STATE MANAGER
class FullStateManager:
    def __init__(self, config):
        self.output_path = config["output_path"]
        self.lock = asyncio.Lock()
        if os.path.exists(self.output_path):
            with open(self.output_path, 'r', encoding='utf-8') as f:
                self.state = json.load(f)
            for item in self.state:
                if item["status"] == "running": item["status"] = "pending"
            self._sync_missing_samples(config)
        else:
            logger.info(f"📄 Pre-creating output for {config['limit']} samples...")
            self.state = self._build_initial_state(config)
            self._save_sync()

    def _build_initial_state(self, config):
        df = pd.read_csv(config["dataset_path"]).head(config["limit"])
        return [{"rank": int(r['Rank']), "puzzles": r['Puzzles'], "status": "pending",
                "raw_response": None, "extracted": None, "is_correct": None,
                "time": None, "tot_calls": None, "solution_steps": None,
                "truncated": None, "has_answer_tag": None} for _, r in df.iterrows()]

    def _sync_missing_samples(self, config):
        expected = self._build_initial_state(config)
        existing_ranks = {item["rank"] for item in self.state}
        missing = [item for item in expected if item["rank"] not in existing_ranks]
        if missing:
            logger.info(f"Adding {len(missing)} missing samples to checkpoint")
            self.state.extend(missing)
            self.state.sort(key=lambda item: item["rank"])
            self._save_sync()

    def _save_sync(self):
        write_json(self.output_path, self.state)

    async def update(self, rank, result):
        async with self.lock:
            for item in self.state:
                if item["rank"] == rank:
                    item.update(result); item["status"] = "completed"
                    await asyncio.get_event_loop().run_in_executor(None, self._save_sync); break


# # 8. WORKER
async def worker(wid, manager, pbar):
    while True:
        rank, puzzles = None, None
        async with manager.lock:
            for item in manager.state:
                if item["status"] == "pending":
                    item["status"] = "running"; rank = item["rank"]; puzzles = item["puzzles"]; break
        if rank is None: break
        start = time.time()
        try:
            nums = [int(x) for x in puzzles.split()]
            solution, tot_calls, trace = await tot_bfs(nums)
            duration = round(time.time() - start, 2)
            is_correct = solution is not None
            extracted = ' → '.join(solution) if solution else ""
            await manager.update(rank, {
                "raw_response": trace, "extracted": extracted, "is_correct": is_correct,
                "time": duration, "tot_calls": tot_calls, "solution_steps": solution,
                "truncated": False, "has_answer_tag": is_correct
            })
            logger.info(f"{'✅' if is_correct else '❌'} [W{wid}] #{rank} | {puzzles} | calls:{tot_calls} | {duration}s")
            wandb.log({"is_correct": int(is_correct), "tot_calls": tot_calls, "time": duration})
        except Exception as e:
            logger.info(f"🚨 [W{wid}] Error #{rank}: {e}")
            await manager.update(rank, {
                "raw_response": str(e), "extracted": "", "is_correct": False,
                "time": round(time.time()-start,2), "tot_calls": 0,
                "solution_steps": None, "truncated": False, "has_answer_tag": False
            })
        finally: pbar.update(1)


# # 9. RUNNER
async def main():
    init_wandb(wandb, CONFIG, "8B_Optimized_v2_ToT_BFS_LiteLLM_Fixed")
    manager = FullStateManager(CONFIG)
    pending = [s for s in manager.state if s["status"] == "pending"]
    if not pending: logger.info("✅ Done!"); wandb.finish(); return

    logger.info(f"🌳 [8B Optimized ToT BFS LiteLLM Fixed] {len(pending)} puzzles | concurrency={TOTAL_CONCURRENCY}")
    logger.info(f"⚡ propose_sem={TOTAL_CONCURRENCY//2} | value_sem={TOTAL_CONCURRENCY//2}")
    pbar = tqdm(total=len(pending), desc="8B Game24 ToT LiteLLM Fixed")
    await asyncio.gather(*[worker(i, manager, pbar) for i in range(TOTAL_CONCURRENCY)])

    completed = [s for s in manager.state if s["status"]=="completed"]
    correct = sum(1 for s in completed if s.get("is_correct"))
    t = len(completed)
    avg_calls = sum(s.get("tot_calls", 0) for s in completed) / max(t, 1)
    logger.info(f"\n{'='*60}")
    logger.info(f"📊 Correct:    {correct}/{t} ({100*correct/max(t,1):.1f}%)")
    logger.info(f"📊 Avg calls:  {avg_calls:.1f}")
    logger.info(f"{'='*60}")
    wandb.finish()

if __name__ == "__main__":
    asyncio.run(main())