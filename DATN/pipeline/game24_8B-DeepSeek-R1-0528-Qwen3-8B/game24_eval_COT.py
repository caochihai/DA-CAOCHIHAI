# # Game24 Evaluation: DeepSeek-R1-0528-Qwen3-8B — Chain-of-Thought (CoT)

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
API_BASE_URL      = os.environ.get("MODEL_API_BASE_URL", "https://qwen8b-deepseek-5vgqdj8p-8000.serverless.fptcloud.com/v1")
API_KEY           = os.environ.get("MODEL_API_KEY", "your_api_key")
TOTAL_CONCURRENCY = int(os.environ.get("MODEL_CONCURRENCY", "32"))
REQUEST_TIMEOUT   = float(os.environ.get("MODEL_TIMEOUT", "300"))
MAX_RETRIES       = int(os.environ.get("MODEL_MAX_RETRIES", "3"))
LOG_LEVEL         = os.environ.get("PIPELINE_LOG_LEVEL", "INFO")


# ── 1. Extraction & Validation ───────────────────────────────────────────────

def clean_expression(text):
    if not text: return ""
    text = re.sub(r'\\boxed\{(.*?)\}', r'\1', text)
    text = re.sub(r'\\times', '*', text)
    text = re.sub(r'\\div', '/', text)
    text = re.sub(r'\\cdot', '*', text)
    text = re.sub(r'\\frac\{(.*?)\}\{(.*?)\}', r'(\1)/(\2)', text)
    text = re.sub(r'\\left|\\right', '', text)
    text = re.sub(r'\\text\{.*?\}', '', text)
    text = text.replace('×', '*').replace('÷', '/').replace('−', '-')
    text = re.sub(r'\s*=\s*24\s*$', '', text)
    text = re.sub(r'[^0-9+\-*/().\s]', '', text)
    return text.strip()

def extract_answer(text):
    matches = list(re.finditer(r'<answer>(.*?)(?:</answer>|$)', text, re.S | re.I))
    if matches: return clean_expression(matches[-1].group(1).strip())
    boxed = list(re.finditer(r'\\boxed\{(.*?)\}', text, re.S))
    if boxed: return clean_expression(boxed[-1].group(1).strip())
    dollar = list(re.finditer(r'\$([^$]+)\$', text))
    if dollar: return clean_expression(dollar[-1].group(1).strip())
    eq24 = list(re.finditer(r'([\d+\-*/().\s×÷]+)\s*=\s*24', text))
    if eq24: return clean_expression(eq24[-1].group(1).strip())
    return ""

def check_game24(expression, original_numbers):
    try:
        if not expression: return False
        if not re.match(r'^[\d\+\-\*\/\(\)\.\s]+$', expression): return False
        nums_in_expr  = sorted([int(float(n)) for n in re.findall(r'\d+(?:\.\d+)?', expression)])
        nums_original = sorted([int(n) for n in original_numbers.split()])
        if nums_in_expr != nums_original: return False
        return abs(eval(expression) - 24) < 1e-6
    except:
        return False


# ── 2. Configuration ──────────────────────────────────────────────────────────

MAX_TOKENS  = int(os.environ.get("MAX_TOKENS", "16000"))
TEMPERATURE = float(os.environ.get("TEMPERATURE", "0.3"))
OUTPUT_PATH, LOG_PATH = resolve_output_paths(__file__, "game24_8b_cot_results.json")
logger = setup_logging(LOG_PATH, LOG_LEVEL)

CONFIG = {
    "model_name"   : MODEL_NAME,
    "api_base_url" : API_BASE_URL,
    "dataset_path" : os.environ.get("DATASET_PATH", str(
        Path(__file__).resolve().parents[2] / "dataset" / "data" / "game24" / "game24_hard_0_90.csv"
    )),
    "output_path"  : str(OUTPUT_PATH),
    "log_path"     : str(LOG_PATH),
    "limit"        : 653,
    "concurrency"  : TOTAL_CONCURRENCY,
    "wandb_project": "Game24_DeepSeek8B",
    "wandb_key"    : os.environ.get("WANDB_API_KEY", ""),
}


# ── 3. CoT Prompt builder ─────────────────────────────────────────────────────

def build_prompt(puzzles: str) -> str:
    return (
        f"Solve the Game of 24 puzzle using the numbers {puzzles}.\n"
        f"You must use each number exactly once with +, -, *, / and parentheses to make exactly 24.\n\n"
        f"Think carefully step by step. Show your intermediate calculations.\n"
        f"If a combination doesn't work, try a different one.\n"
        f"Once you find the correct equation, verify it equals 24.\n\n"
        f"Write ONLY the final equation using plain operators (+, -, *, /), "
        f"NOT LaTeX or Unicode, inside <answer> tags.\n"
        f"Example: <answer>(1+2+3)*4</answer>\n\n"
        f"Numbers: {puzzles}\nReasoning:"
    )


# ── 4. LiteLLM async caller ───────────────────────────────────────────────────

async def call_litellm(
    prompt: str,
    semaphore: asyncio.Semaphore,
    request_id: str = "",
) -> tuple[str, str, float]:
    model_str = f"openai/{MODEL_NAME}"

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            async with semaphore:
                start    = time.time()
                response = await acompletion(
                    model       = model_str,
                    messages    = [{"role": "user", "content": prompt}],
                    max_tokens  = MAX_TOKENS,
                    temperature = TEMPERATURE,
                    api_base    = API_BASE_URL,
                    api_key     = API_KEY,
                    timeout     = REQUEST_TIMEOUT,
                )
                duration = round(time.time() - start, 2)

            raw           = response.choices[0].message.content or ""
            finish_reason = response.choices[0].finish_reason   or ""
            return raw, finish_reason, duration

        except Exception as e:
            logger.warning(f"LiteLLM retry id={request_id} attempt={attempt}/{MAX_RETRIES} error={e}")
            if attempt < MAX_RETRIES:
                await asyncio.sleep(2 ** attempt)
            else:
                raise


# ── 5. State Manager ──────────────────────────────────────────────────────────

class FullStateManager:
    def __init__(self, config):
        self.output_path = config["output_path"]
        self.lock        = asyncio.Lock()

        if os.path.exists(self.output_path):
            with open(self.output_path, 'r', encoding='utf-8') as f:
                self.state = json.load(f)
            for item in self.state:
                if item["status"] == "running":
                    item["status"] = "pending"
            self._sync_missing_samples(config)
        else:
            logger.info(f"📄 Pre-creating output for {config['limit']} samples...")
            df         = pd.read_csv(config["dataset_path"]).head(config["limit"])
            self.state = self._rows_to_state(df)
            self._save_sync()

    @staticmethod
    def _rows_to_state(df):
        return [
            {"rank": int(r["Rank"]), "puzzles": r["Puzzles"], "status": "pending",
             "raw_response": None, "extracted": None, "is_correct": None,
             "time": None, "truncated": None, "has_answer_tag": None}
            for _, r in df.iterrows()
        ]

    def _build_initial_state(self, config):
        df = pd.read_csv(config["dataset_path"]).head(config["limit"])
        return self._rows_to_state(df)

    def _sync_missing_samples(self, config):
        expected       = self._build_initial_state(config)
        existing_ranks = {item["rank"] for item in self.state}
        missing        = [item for item in expected if item["rank"] not in existing_ranks]
        if missing:
            logger.info(f"Adding {len(missing)} missing samples to checkpoint")
            self.state.extend(missing)
            self.state.sort(key=lambda x: x["rank"])
            self._save_sync()

    def _save_sync(self):
        write_json(self.output_path, self.state)

    async def get_pending_task(self) -> tuple[int, str] | None:
        async with self.lock:
            for item in self.state:
                if item["status"] == "pending":
                    item["status"] = "running"
                    return item["rank"], item["puzzles"]
        return None

    async def complete_task(self, rank: int, result: dict):
        async with self.lock:
            for item in self.state:
                if item["rank"] == rank:
                    item.update(result)
                    item["status"] = "completed"
                    await asyncio.get_event_loop().run_in_executor(None, self._save_sync)
                    break


# ── 6. Worker ─────────────────────────────────────────────────────────────────

async def worker(wid: int, manager: FullStateManager, semaphore: asyncio.Semaphore, pbar):
    while True:
        task = await manager.get_pending_task()
        if task is None:
            break
        rank, puzzles = task

        try:
            raw, finish_reason, duration = await call_litellm(
                build_prompt(puzzles),
                semaphore,
                request_id=f"worker-{wid}",
            )

            ans       = extract_answer(raw)
            correct   = check_game24(ans, puzzles)
            truncated = finish_reason == "length"
            has_tag   = bool(re.search(r"<answer>", raw, re.I))

            await manager.complete_task(rank, {
                "raw_response"  : raw,
                "extracted"     : ans,
                "is_correct"    : correct,
                "time"          : duration,
                "truncated"     : truncated,
                "has_answer_tag": has_tag,
            })

            tw = " ⚠️TRUNC" if truncated else ""
            logger.info(f"{'✅' if correct else '❌'} [W{wid}] Rank {rank} | {puzzles} ➔ {ans} ({duration}s){tw}")
            wandb.log({
                "is_correct"    : int(correct),
                "truncated"     : int(truncated),
                "has_answer_tag": int(has_tag),
                "time"          : duration,
            })

        except Exception as e:
            logger.error(f"🚨 [W{wid}] Failed Rank {rank}: {e}")
            await manager.complete_task(rank, {
                "raw_response": "", "extracted": "", "is_correct": False,
                "time": 0, "truncated": False, "has_answer_tag": False, "error": str(e),
            })
        finally:
            pbar.update(1)


# ── 7. Runner ─────────────────────────────────────────────────────────────────

async def main():
    init_wandb(wandb, CONFIG, "8B_CoT")
    manager = FullStateManager(CONFIG)
    pending = [s for s in manager.state if s["status"] == "pending"]

    if not pending:
        logger.info("✅ All done — nothing to process.")
        wandb.finish()
        return

    logger.info(f"🚀 [8B CoT] {len(pending)} samples | concurrency={TOTAL_CONCURRENCY}")

    semaphore = asyncio.Semaphore(TOTAL_CONCURRENCY)
    pbar      = tqdm(total=len(pending), desc="8B Chain-of-Thought")

    await asyncio.gather(*[
        worker(i, manager, semaphore, pbar)
        for i in range(TOTAL_CONCURRENCY)
    ])

    completed = [s for s in manager.state if s["status"] == "completed"]
    cc = sum(1 for s in completed if s.get("is_correct"))
    tc = sum(1 for s in completed if s.get("truncated"))
    tg = sum(1 for s in completed if s.get("has_answer_tag"))
    t  = len(completed)
    logger.info(
        f"\n{'='*50}\n"
        f"📊 Accuracy: {cc}/{t} ({100*cc/max(t,1):.1f}%) | "
        f"Format: {tg}/{t} | Truncated: {tc}/{t}\n"
        f"{'='*50}"
    )
    wandb.finish()


if __name__ == "__main__":
    asyncio.run(main())