import asyncio
import json
import math
import os
import re
import time
import uuid
from fractions import Fraction
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
os.environ.setdefault("VLLM_SKIP_DEEP_GEMM_WARMUP", "1")
os.environ.setdefault("VLLM_USE_DEEP_GEMM", "0")

from tqdm import tqdm
from transformers import AutoTokenizer
from vllm import SamplingParams

try:
    from vllm import AsyncEngineArgs, AsyncLLMEngine
except ImportError:
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.engine.async_llm_engine import AsyncLLMEngine


# =========================
# User Config
# =========================
# Chay local vLLM AsyncLLMEngine trong cung process:
#   python build_dpo_dataset_async.py

INPUT_FILE = r"D:\math\dapo_math_cleaned.json"
OUTPUT_DIR = r"D:\math\output\dpo_vllm_async_engine_grpo"

MODEL = "Makrrr/Qwen3-1.7B-GSM8K-GRPO-verl"
TOKENIZER_MODEL = MODEL

RUN_MODE = "full"  # "test" hoac "full"
TEST_LIMIT = 100

MAX_INPUT_TOKENS = 1024
MAX_OUTPUT_TOKENS = 4096
MAX_MODEL_LEN = 6144

# So sample task duoc giu trong pipeline cung luc.
# Task nao xong thi sample moi duoc nap vao ngay.
MAX_ACTIVE_SAMPLE_TASKS = 192

# Retry hard sample: 1 request sinh 5 completion mot luc.
RETRY_GENERATIONS = 5
MAX_TOTAL_ATTEMPTS = 1 + RETRY_GENERATIONS

TEMPERATURE = 0.7
TOP_P = 0.9
TOP_K = 50
REPETITION_PENALTY = 1.0
SEED = 42

TENSOR_PARALLEL_SIZE = 1
GPU_MEMORY_UTILIZATION = 0.94
MAX_NUM_SEQS = 256
MAX_NUM_BATCHED_TOKENS = 98304
DTYPE = "bfloat16"
TRUST_REMOTE_CODE = True

SAVE_STATE_EVERY_DONE = 10


def extract_boxed(text):
    matches = re.findall(r"\\boxed\s*\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", text or "")
    return matches[-1] if matches else None


def extract_answer(text):
    if not text:
        return ""
    matches = re.findall(r"(?i)(?:^|\n)\s*answer\s*:\s*(.+?)(?:\n|$)", text.strip(), flags=re.DOTALL)
    if matches:
        return matches[-1].strip()
    boxed = extract_boxed(text)
    if boxed is not None:
        return boxed.strip()
    numbers = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", text)
    return numbers[-1].strip() if numbers else ""


def latex_frac_to_plain(value):
    pattern = re.compile(r"\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}")
    while True:
        new_value = pattern.sub(r"(\1)/(\2)", value)
        if new_value == value:
            return value
        value = new_value


def normalize_answer(value):
    text = str(value or "").strip()
    text = extract_answer(text) if "Answer:" in text or "\\boxed" in text else text
    text = latex_frac_to_plain(text.strip().strip("$").strip())
    replacements = {
        "\\left": "",
        "\\right": "",
        "\\,": "",
        "\\!": "",
        "\\cdot": "*",
        "\\times": "*",
        "\\div": "/",
        "\\sqrt": "sqrt",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    text = text.replace(",", "")
    text = re.sub(r"\s+", "", text)
    return text.strip(".;:").lower()


def to_number(value):
    if not value:
        return None
    try:
        return float(Fraction(value))
    except Exception:
        pass
    try:
        return float(value)
    except Exception:
        return None


def answers_match(prediction, ground_truth):
    pred = normalize_answer(extract_answer(prediction))
    gold = normalize_answer(ground_truth)
    if not pred or not gold:
        return False
    if pred == gold:
        return True
    pred_num = to_number(pred)
    gold_num = to_number(gold)
    if pred_num is not None and gold_num is not None:
        return math.isclose(pred_num, gold_num, rel_tol=1e-6, abs_tol=1e-6)
    return pred.replace("$", "") == gold.replace("$", "")


def get_sample_id(item, fallback_index):
    if item.get("id_index") is not None:
        return str(item["id_index"])
    extra = item.get("extra_info") or {}
    if isinstance(extra, dict) and extra.get("index") is not None:
        return str(extra["index"])
    return str(fallback_index)


def get_ground_truth(item):
    reward_model = item.get("reward_model") or {}
    return str(reward_model.get("ground_truth", ""))


def assistant_message(content):
    return [{"role": "assistant", "content": content}]


def append_jsonl(path, row):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def save_json_atomic(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    tmp.replace(path)


def load_state(path):
    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            state = json.load(f)
        state.setdefault("done", {})
        return state
    return {"done": {}}


def make_base_row(item, sample_id, ground_truth):
    return {
        "id": sample_id,
        "id_index": item.get("id_index"),
        "data_source": item.get("data_source"),
        "ability": item.get("ability"),
        "ground_truth": ground_truth,
        "prompt": item["prompt"],
        "extra_info": item.get("extra_info"),
    }


def truncate_messages(messages, tokenizer):
    token_ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
    )
    if len(token_ids) <= MAX_INPUT_TOKENS:
        return messages

    user_messages = [msg for msg in messages if msg.get("role") == "user"]
    if not user_messages:
        return messages

    last_user = dict(user_messages[-1])
    original = str(last_user.get("content", ""))
    encoded = tokenizer.encode(original, add_special_tokens=False)
    kept = encoded[-MAX_INPUT_TOKENS:]
    last_user["content"] = tokenizer.decode(kept, skip_special_tokens=True)
    return [last_user]


def messages_to_prompt(messages, tokenizer):
    messages = truncate_messages(messages, tokenizer)
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


def write_run_config(output_dir):
    config = {
        "input_file": INPUT_FILE,
        "output_dir": OUTPUT_DIR,
        "model": MODEL,
        "run_mode": RUN_MODE,
        "test_limit": TEST_LIMIT,
        "max_input_tokens": MAX_INPUT_TOKENS,
        "max_output_tokens": MAX_OUTPUT_TOKENS,
        "max_model_len": MAX_MODEL_LEN,
        "max_active_sample_tasks": MAX_ACTIVE_SAMPLE_TASKS,
        "retry_generations": RETRY_GENERATIONS,
        "max_total_attempts": MAX_TOTAL_ATTEMPTS,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "top_k": TOP_K,
        "repetition_penalty": REPETITION_PENALTY,
        "tensor_parallel_size": TENSOR_PARALLEL_SIZE,
        "gpu_memory_utilization": GPU_MEMORY_UTILIZATION,
        "max_num_seqs": MAX_NUM_SEQS,
        "max_num_batched_tokens": MAX_NUM_BATCHED_TOKENS,
        "dtype": DTYPE,
        "created_at": time.time(),
    }
    save_json_atomic(output_dir / "run_config.json", config)


async def generate_texts(engine, prompt, sampling_params, request_prefix):
    request_id = f"{request_prefix}-{uuid.uuid4().hex}"
    final_output = None
    async for request_output in engine.generate(prompt, sampling_params, request_id):
        final_output = request_output

    if final_output is None:
        raise RuntimeError(f"Empty vLLM output for request_id={request_id}")

    return [completion.text for completion in final_output.outputs]


async def process_one(engine, first_sampling, retry_sampling, row, paths):
    first_completion = (await generate_texts(engine, row["prompt_text"], first_sampling, "first"))[0]
    first_answer = extract_answer(first_completion)

    if answers_match(first_completion, row["ground_truth"]):
        return {
            "status": "ez",
            "sample_id": row["sample_id"],
            "path": "ez",
            "record": {
                **row["base_row"],
                "split": "ez_sample",
                "chosen": assistant_message(first_completion),
                "chosen_text": first_completion,
                "chosen_answer": first_answer,
                "attempt": 1,
                "created_at": time.time(),
            },
        }

    hard_record = {
        **row["base_row"],
        "split": "hard_sample_first_wrong",
        "rejected": assistant_message(first_completion),
        "rejected_text": first_completion,
        "rejected_answer": first_answer,
        "attempt": 1,
        "created_at": time.time(),
    }

    retry_completions = await generate_texts(engine, row["prompt_text"], retry_sampling, "retry")
    retry_results = []
    rejected_candidates = []
    chosen_completion = None
    chosen_answer = ""
    chosen_attempt = None

    for offset, retry_completion in enumerate(retry_completions, start=2):
        answer = extract_answer(retry_completion)
        correct = answers_match(retry_completion, row["ground_truth"])
        retry_results.append(
            {
                "attempt": offset,
                "answer": answer,
                "correct": bool(correct),
            }
        )
        if not correct:
            rejected_candidates.append(
                {
                    "text": retry_completion,
                    "answer": answer,
                    "attempt": offset,
                    "source": "retry_wrong",
                }
            )
        if correct and chosen_completion is None:
            chosen_completion = retry_completion
            chosen_answer = answer
            chosen_attempt = offset

    if chosen_completion is not None:
        result_record = {
            **row["base_row"],
            "split": "dpo_hard",
            "chosen": assistant_message(chosen_completion),
            "rejected": assistant_message(first_completion),
            "chosen_text": chosen_completion,
            "rejected_text": first_completion,
            "chosen_answer": chosen_answer,
            "rejected_answer": first_answer,
            "first_wrong_attempt": 1,
            "chosen_attempt": chosen_attempt,
            "max_total_attempts": MAX_TOTAL_ATTEMPTS,
            "retry_results": retry_results,
            "rejected_candidates": rejected_candidates,
            "created_at": time.time(),
        }
        return {
            "status": "dpo_hard",
            "sample_id": row["sample_id"],
            "hard_record": hard_record,
            "path": "dpo",
            "record": result_record,
        }

    unsolved_record = {
        **row["base_row"],
        "split": "unsolved",
        "rejected": assistant_message(first_completion),
        "rejected_text": first_completion,
        "rejected_answer": first_answer,
        "max_total_attempts": MAX_TOTAL_ATTEMPTS,
        "retry_results": retry_results,
        "created_at": time.time(),
    }
    return {
        "status": "unsolved",
        "sample_id": row["sample_id"],
        "hard_record": hard_record,
        "path": "unsolved",
        "record": unsolved_record,
    }


def handle_result(result, paths, state, stats):
    status = result["status"]
    sample_id = result["sample_id"]

    if "hard_record" in result:
        append_jsonl(paths["hard"], result["hard_record"])
        stats["hard_first_wrong"] += 1

    append_jsonl(paths[result["path"]], result["record"])
    state["done"][sample_id] = status
    stats[status] += 1
    stats["completed"] += 1


def handle_error(row, exc, paths, stats):
    append_jsonl(
        paths["errors"],
        {
            **row["base_row"],
            "split": "error",
            "error": repr(exc),
            "created_at": time.time(),
        },
    )
    stats["errors"] += 1


async def run_sliding_window(engine, first_sampling, retry_sampling, rows, paths, state):
    stats = {
        "completed": 0,
        "ez": 0,
        "hard_first_wrong": 0,
        "dpo_hard": 0,
        "unsolved": 0,
        "errors": 0,
    }
    start = time.time()
    next_index = 0
    active = {}

    def submit_next():
        nonlocal next_index
        if next_index >= len(rows):
            return False
        row = rows[next_index]
        next_index += 1
        task = asyncio.create_task(process_one(engine, first_sampling, retry_sampling, row, paths))
        active[task] = row
        return True

    for _ in range(min(MAX_ACTIVE_SAMPLE_TASKS, len(rows))):
        submit_next()

    pbar = tqdm(total=len(rows), desc="Building DPO data", dynamic_ncols=True)
    last_state_save = 0

    while active:
        done_tasks, _ = await asyncio.wait(active.keys(), return_when=asyncio.FIRST_COMPLETED)

        for task in done_tasks:
            row = active.pop(task)
            try:
                result = task.result()
                handle_result(result, paths, state, stats)
            except Exception as exc:
                handle_error(row, exc, paths, stats)

            pbar.update(1)
            if stats["completed"] - last_state_save >= SAVE_STATE_EVERY_DONE:
                save_json_atomic(paths["state"], state)
                last_state_save = stats["completed"]

            elapsed = max(1e-9, time.time() - start)
            pbar.set_postfix(
                {
                    "done": stats["completed"],
                    "ez": stats["ez"],
                    "dpo": stats["dpo_hard"],
                    "unsolved": stats["unsolved"],
                    "errors": stats["errors"],
                    "samples_hour": round((stats["completed"] / elapsed) * 3600, 2),
                },
                refresh=False,
            )

            submit_next()

    pbar.close()
    return stats, time.time() - start


async def main_async():
    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    paths = {
        "ez": output_dir / "ez_sample.jsonl",
        "hard": output_dir / "hard_sample.jsonl",
        "dpo": output_dir / "dpo_pairs.jsonl",
        "unsolved": output_dir / "unsolved.jsonl",
        "errors": output_dir / "errors.jsonl",
        "state": output_dir / "state.json",
    }

    state = load_state(paths["state"])
    write_run_config(output_dir)

    print("Loading dataset:", INPUT_FILE)
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)
    if RUN_MODE == "test":
        data = data[:TEST_LIMIT]

    print("Loading tokenizer:", TOKENIZER_MODEL)
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_MODEL, trust_remote_code=True)

    print("Preparing prompts before starting vLLM engine...")
    rows = []
    for idx, item in enumerate(data):
        sample_id = get_sample_id(item, idx)
        if sample_id in state["done"]:
            continue
        ground_truth = get_ground_truth(item)
        rows.append(
            {
                "sample_id": sample_id,
                "ground_truth": ground_truth,
                "prompt_text": messages_to_prompt(item["prompt"], tokenizer),
                "base_row": make_base_row(item, sample_id, ground_truth),
            }
        )

    print("Loading AsyncLLMEngine:", MODEL)
    engine_args = AsyncEngineArgs(
        model=MODEL,
        tokenizer=TOKENIZER_MODEL,
        trust_remote_code=TRUST_REMOTE_CODE,
        tensor_parallel_size=TENSOR_PARALLEL_SIZE,
        gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
        max_model_len=MAX_MODEL_LEN,
        max_num_seqs=MAX_NUM_SEQS,
        max_num_batched_tokens=MAX_NUM_BATCHED_TOKENS,
        dtype=DTYPE,
        seed=SEED,
    )
    engine = AsyncLLMEngine.from_engine_args(engine_args)

    first_sampling = SamplingParams(
        n=1,
        temperature=TEMPERATURE,
        top_p=TOP_P,
        top_k=TOP_K,
        repetition_penalty=REPETITION_PENALTY,
        max_tokens=MAX_OUTPUT_TOKENS,
    )
    retry_sampling = SamplingParams(
        n=RETRY_GENERATIONS,
        temperature=TEMPERATURE,
        top_p=TOP_P,
        top_k=TOP_K,
        repetition_penalty=REPETITION_PENALTY,
        max_tokens=MAX_OUTPUT_TOKENS,
    )

    print("Output dir:", output_dir)
    print("Model:", MODEL)
    print("Total loaded:", len(data))
    print("Already done:", len(state["done"]))
    print("To process:", len(rows))
    print("Max active sample tasks:", MAX_ACTIVE_SAMPLE_TASKS)
    print("Retry generations per hard sample:", RETRY_GENERATIONS)
    print("vLLM max_num_seqs:", MAX_NUM_SEQS)
    print("vLLM max_num_batched_tokens:", MAX_NUM_BATCHED_TOKENS)
    print("GPU memory utilization:", GPU_MEMORY_UTILIZATION)
    print("Max input/output:", MAX_INPUT_TOKENS, MAX_OUTPUT_TOKENS)

    stats, elapsed = await run_sliding_window(engine, first_sampling, retry_sampling, rows, paths, state)
    save_json_atomic(paths["state"], state)

    completed = stats["completed"]
    elapsed = max(1e-9, elapsed)
    print("Done.")
    print("Stats:", stats)
    print(f"Samples/hour: {completed / elapsed * 3600:.2f}")
    print("ez_sample:", paths["ez"])
    print("hard_sample:", paths["hard"])
    print("dpo_pairs:", paths["dpo"])
    print("unsolved:", paths["unsolved"])
    print("errors:", paths["errors"])
    print("state:", paths["state"])


def run_main():
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        asyncio.run(main_async())
        return

    # Jupyter/Notebook already owns an event loop. Patch it so vLLM initializes
    # in the main thread instead of a helper thread.
    try:
        import nest_asyncio
    except ImportError as exc:
        raise RuntimeError(
            "Notebook detected. Install nest_asyncio or run `await main_async()` "
            "instead of executing the whole script cell."
        ) from exc

    nest_asyncio.apply(loop)
    loop.run_until_complete(main_async())


if __name__ == "__main__":
    run_main()
