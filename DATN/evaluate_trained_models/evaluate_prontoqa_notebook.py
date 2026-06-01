# %%
# ================================================================
# EVALUATE PRONTOQA - ASYNC CALL MODEL SERVER
# ================================================================
# Chay file nay nhu notebook/cell trong VS Code/Jupyter.
# Notebook KHONG load model local. Model da duoc serve qua endpoint:
#   https://my-container-q5964md8-8000.serverless.fptcloud.jp/v1/chat/completions
# ================================================================


import asyncio
import json
import re
import time
from pathlib import Path

import litellm
from litellm import acompletion
from tqdm import tqdm


def find_file(filename: str) -> Path:
    candidates = [
        Path.cwd(),
        Path.cwd() / "evaluate_trained_models",
        Path("/kaggle/working"),
        Path("/kaggle/working/evaluate_trained_models"),
        Path("/content"),
        Path("/content/evaluate_trained_models"),
        Path("/root"),
        Path("/root/evaluate_trained_models"),
    ]
    for base in candidates:
        path = base / filename
        if path.exists():
            return path

    found = list(Path.cwd().rglob(filename))
    if found:
        return found[0]

    raise FileNotFoundError(
        f"Khong tim thay {filename}. Hay copy file vao cung thu muc notebook "
        f"hoac sua TEST_DATA_PATH thanh duong dan day du."
    )


# ----------------------------------------------------------------
# Config
# ----------------------------------------------------------------

TEST_DATA_PATH = r"D:\DATN\dataset\data\prontoqa\prontoqa_full_benchmark.json"
OUTPUT_DIR = Path(r"D:\DATN\evaluate_trained_models\outputs\prontoqa_test_async_server")

SERVER_BASE_URL = "https://my-container-q5964md8-8000.serverless.fptcloud.jp/v1"
SERVER_API_KEY = "your_api_key"
MODEL_NAME = "hai1710/Deepseek-Distill-7B-ProofWriter-sft"
LITELLM_MODEL_NAME = f"openai/{MODEL_NAME}"

LIMIT = None
BATCH_SIZE = 512
CONCURRENT_REQUESTS = 128
MAX_NEW_TOKENS = 512
TEMPERATURE = 0.0
TOP_P = 0.95
REQUEST_TIMEOUT = 240
REQUEST_RETRIES = 3

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

litellm.drop_params = True
litellm.request_timeout = REQUEST_TIMEOUT

SYSTEM_PROMPT = (
    "You are a logical reasoning assistant. Solve ProntoQA/ProofWriter-style tasks. "
    "Use the provided context and rules only. Reason step by step inside <thought> tags, "
    "then give only True, False, or Unknown inside <answer> tags."
)


# ----------------------------------------------------------------
# Prompt and metric helpers
# ----------------------------------------------------------------

def normalize_label(text) -> str | None:
    value = str(text).strip().lower()
    answer_match = re.search(r"<answer>\s*(.*?)\s*</answer>", value, flags=re.DOTALL)
    if answer_match:
        value = answer_match.group(1).strip().lower()

    if re.search(r"\b(true|yes|entailed|correct|dung)\b", value):
        return "true"
    if re.search(r"\b(false|no|contradiction|incorrect|sai)\b", value):
        return "false"
    if re.search(r"\b(unknown|uncertain|undetermined|not enough|khong xac dinh)\b", value):
        return "unknown"
    return None


def build_user_prompt(example: dict) -> str:
    return (
        "Context:\n"
        f"{example['context']}\n\n"
        "Question:\n"
        f"{example['query']}\n\n"
        "Decide whether the query is True, False, or Unknown. "
        "Show concise reasoning, then provide the final label."
    )


def build_messages(example: dict) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(example)},
    ]


# ----------------------------------------------------------------
# Async LiteLLM client
# ----------------------------------------------------------------

async def call_model_server_once(
    messages: list[dict],
) -> str:
    response = await acompletion(
        model=LITELLM_MODEL_NAME,
        messages=messages,
        api_base=SERVER_BASE_URL,
        api_key=SERVER_API_KEY,
        temperature=TEMPERATURE,
        top_p=TOP_P,
        max_tokens=MAX_NEW_TOKENS,
        timeout=REQUEST_TIMEOUT,
    )
    return response["choices"][0]["message"]["content"].strip()


async def call_model_server_with_retry(
    messages: list[dict],
    semaphore: asyncio.Semaphore,
    idx: int,
) -> tuple[int, str]:
    last_error = None
    async with semaphore:
        for attempt in range(1, REQUEST_RETRIES + 1):
            try:
                result = await call_model_server_once(messages)
                return idx, result
            except Exception as exc:
                last_error = exc
                wait_s = min(20, 2 * attempt)
                print(f"[WARN] idx={idx} attempt {attempt}/{REQUEST_RETRIES} failed: {exc}. Retry in {wait_s}s")
                await asyncio.sleep(wait_s)

    return idx, f"[ERROR] model_server_failed: {last_error}"


async def call_model_server_batch_async(messages_list: list[list[dict]]) -> list[str]:
    semaphore = asyncio.Semaphore(CONCURRENT_REQUESTS)
    tasks = [
        call_model_server_with_retry(messages, semaphore, idx)
        for idx, messages in enumerate(messages_list)
    ]

    outputs: list[str | None] = [None] * len(messages_list)
    done = 0
    for coro in asyncio.as_completed(tasks):
        idx, text = await coro
        outputs[idx] = text
        done += 1
        if done % max(1, min(50, CONCURRENT_REQUESTS)) == 0 or done == len(messages_list):
            print(f"  async progress: {done}/{len(messages_list)}")

    return [text if text is not None else "" for text in outputs]


def run_async(coro):
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    # Jupyter/VS Code notebooks may already have a running loop.
    import threading

    result_box = {}
    error_box = {}

    def runner():
        try:
            result_box["value"] = asyncio.run(coro)
        except Exception as exc:
            error_box["error"] = exc

    thread = threading.Thread(target=runner, daemon=True)
    thread.start()
    thread.join()

    if "error" in error_box:
        raise error_box["error"]
    return result_box["value"]


def call_model_server_batch(messages_list: list[list[dict]]) -> list[str]:
    return run_async(call_model_server_batch_async(messages_list))


# ----------------------------------------------------------------
# Load data
# ----------------------------------------------------------------

examples = json.loads(Path(TEST_DATA_PATH).read_text(encoding="utf-8"))
if LIMIT is not None:
    examples = examples[:LIMIT]

print("=" * 70)
print("ProntoQA async server evaluation")
print("=" * 70)
print("Data       :", TEST_DATA_PATH)
print("Server     :", SERVER_BASE_URL)
print("Model      :", MODEL_NAME)
print("Samples    :", len(examples))
print("Batch size :", BATCH_SIZE)
print("Concurrent :", CONCURRENT_REQUESTS)


# ----------------------------------------------------------------
# Quick test
# ----------------------------------------------------------------

sample_prediction = call_model_server_batch([build_messages(examples[0])])[0]
print("\nPreview")
print("Gold:", normalize_label(examples[0].get("answer", "")))
print("Pred:", normalize_label(sample_prediction))
print(sample_prediction[:800])


# ----------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------

pred_path = OUTPUT_DIR / "predictions.jsonl"
report_path = OUTPUT_DIR / "report.json"

total = 0
correct = 0
invalid = 0
t0 = time.time()

with pred_path.open("w", encoding="utf-8") as f:
    for start in tqdm(range(0, len(examples), BATCH_SIZE)):
        batch_t0 = time.time()
        batch = examples[start : start + BATCH_SIZE]
        messages_list = [build_messages(example) for example in batch]
        prediction_texts = call_model_server_batch(messages_list)

        for offset, (example, prediction_text) in enumerate(zip(batch, prediction_texts)):
            idx = start + offset
            pred_label = normalize_label(prediction_text)
            gold_label = normalize_label(str(example.get("answer", "")))
            is_correct = pred_label == gold_label and pred_label is not None

            total += 1
            correct += int(is_correct)
            invalid += int(pred_label is None)

            record = {
                "idx": idx,
                "id": example.get("id"),
                "category": example.get("category"),
                "gold": gold_label,
                "pred": pred_label,
                "correct": is_correct,
                "prediction_text": prediction_text,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

        f.flush()
        elapsed = max(1e-6, time.time() - batch_t0)
        done = min(start + BATCH_SIZE, len(examples))
        print(
            f"{done}/{len(examples)} | "
            f"acc={correct / total:.4f} | "
            f"batch={elapsed:.1f}s | "
            f"throughput={len(batch) / elapsed:.2f} req/s"
        )


# ----------------------------------------------------------------
# Report
# ----------------------------------------------------------------

report = {
    "task": "prontoqa",
    "data": TEST_DATA_PATH,
    "split": "test_benchmark",
    "model": MODEL_NAME,
    "server_base_url": SERVER_BASE_URL,
    "total": total,
    "correct": correct,
    "invalid": invalid,
    "accuracy": correct / total if total else 0.0,
    "runtime_sec": round(time.time() - t0, 2),
    "batch_size": BATCH_SIZE,
    "concurrent_requests": CONCURRENT_REQUESTS,
    "max_new_tokens": MAX_NEW_TOKENS,
    "prediction_file": str(pred_path),
}

report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(report, indent=2, ensure_ascii=False))
