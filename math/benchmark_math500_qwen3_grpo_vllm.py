import json
import math
import os
import re
import time
from fractions import Fraction
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TRANSFORMERS_NO_TORCHVISION", "1")
os.environ.setdefault("TRANSFORMERS_NO_VISION", "1")
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
os.environ.setdefault("VLLM_SKIP_DEEP_GEMM_WARMUP", "1")
os.environ.setdefault("VLLM_USE_DEEP_GEMM", "0")

from datasets import load_dataset
from tqdm.auto import tqdm
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams


# =========================
# Config
# =========================

MODEL_ID = "Makrrr/Qwen3-1.7B-GSM8K-GRPO-verl"

OUTPUT_DIR = Path("/root/math500_eval_qwen3_grpo_vllm")
if os.name == "nt":
    OUTPUT_DIR = Path("math500_eval_qwen3_grpo_vllm")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PRED_PATH = OUTPUT_DIR / "predictions_math500.jsonl"
METRICS_PATH = OUTPUT_DIR / "metrics_math500.json"

MATH500_MAX_SAMPLES = None
BATCH_SIZE = 64
MAX_INPUT_TOKENS = 1024
MAX_NEW_TOKENS = 4096

TENSOR_PARALLEL_SIZE = 1
GPU_MEMORY_UTILIZATION = 0.90
MAX_MODEL_LEN = MAX_INPUT_TOKENS + MAX_NEW_TOKENS
DTYPE = "bfloat16"
TRUST_REMOTE_CODE = True
ENFORCE_EAGER = True

TEMPERATURE = 0.0
TOP_P = 1.0
TOP_K = -1
SEED = 42


# =========================
# Answer parser
# =========================

def extract_boxed(text):
    matches = re.findall(r"\\boxed\s*\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", text or "")
    return matches[-1] if matches else None


def extract_answer(text):
    if not text:
        return ""
    text = str(text)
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


# =========================
# Data and prompt
# =========================

def render_prompt(tokenizer, problem):
    messages = [
        {
            "role": "user",
            "content": (
                "Solve the following math problem. "
                "Reason step by step. "
                "Put the final answer on its own line after 'Answer:'.\n\n"
                f"{problem}"
            ),
        }
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def truncate_prompt(prompt, tokenizer):
    token_ids = tokenizer.encode(prompt, add_special_tokens=False)
    if len(token_ids) <= MAX_INPUT_TOKENS:
        return prompt
    return tokenizer.decode(token_ids[-MAX_INPUT_TOKENS:], skip_special_tokens=True)


def load_math500_examples():
    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    examples = []
    for idx, row in enumerate(ds):
        problem = row.get("problem") or row.get("question") or row.get("prompt")
        answer = row.get("answer") or row.get("solution") or row.get("target")
        if not problem or not answer:
            continue
        examples.append(
            {
                "id": row.get("unique_id", row.get("id", idx)),
                "problem": str(problem),
                "answer": str(answer),
                "subject": row.get("subject"),
                "level": row.get("level"),
            }
        )
    if MATH500_MAX_SAMPLES is not None:
        examples = examples[:MATH500_MAX_SAMPLES]
    return examples


def batched(items, batch_size):
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


# =========================
# Eval
# =========================

def main():
    print("MODEL_ID:", MODEL_ID)
    print("OUTPUT_DIR:", OUTPUT_DIR)
    print("BATCH_SIZE:", BATCH_SIZE)
    print("MAX_INPUT_TOKENS:", MAX_INPUT_TOKENS)
    print("MAX_NEW_TOKENS:", MAX_NEW_TOKENS)
    print("MAX_MODEL_LEN:", MAX_MODEL_LEN)
    print("TENSOR_PARALLEL_SIZE:", TENSOR_PARALLEL_SIZE)
    print("ENFORCE_EAGER:", ENFORCE_EAGER)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=TRUST_REMOTE_CODE)
    examples = load_math500_examples()
    print("MATH-500 samples:", len(examples), flush=True)

    for example in examples:
        prompt = render_prompt(tokenizer, example["problem"])
        example["prompt"] = truncate_prompt(prompt, tokenizer)

    llm = LLM(
        model=MODEL_ID,
        tokenizer=MODEL_ID,
        trust_remote_code=TRUST_REMOTE_CODE,
        tensor_parallel_size=TENSOR_PARALLEL_SIZE,
        gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
        max_model_len=MAX_MODEL_LEN,
        dtype=DTYPE,
        seed=SEED,
        enforce_eager=ENFORCE_EAGER,
    )

    sampling = SamplingParams(
        n=1,
        temperature=TEMPERATURE,
        top_p=TOP_P,
        top_k=TOP_K,
        max_tokens=MAX_NEW_TOKENS,
    )

    correct = 0
    total = 0
    start_time = time.time()

    with PRED_PATH.open("w", encoding="utf-8") as f:
        pbar = tqdm(
            list(batched(examples, BATCH_SIZE)),
            desc="vLLM Eval MATH-500",
            dynamic_ncols=True,
        )
        for batch_examples in pbar:
            batch_t0 = time.time()
            prompts = [example["prompt"] for example in batch_examples]
            outputs = llm.generate(prompts, sampling, use_tqdm=False)

            batch_correct = 0
            for example, output in zip(batch_examples, outputs):
                completion = output.outputs[0].text
                prediction = extract_answer(completion)
                is_correct = answers_match(prediction, example["answer"]) or answers_match(
                    completion,
                    example["answer"],
                )

                correct += int(is_correct)
                batch_correct += int(is_correct)
                total += 1

                row = {
                    **{k: v for k, v in example.items() if k != "prompt"},
                    "model": MODEL_ID,
                    "prediction": prediction,
                    "correct": bool(is_correct),
                    "completion": completion,
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()

            elapsed = max(1e-9, time.time() - start_time)
            acc = correct / max(1, total)
            pbar.set_postfix(
                {
                    "seen": total,
                    "correct": correct,
                    "acc": round(acc, 4),
                    "batch_ok": f"{batch_correct}/{len(batch_examples)}",
                    "sec/batch": round(time.time() - batch_t0, 1),
                    "sample/h": round(total / elapsed * 3600, 1),
                }
            )

    accuracy = correct / max(1, total)
    metrics = {
        "model": MODEL_ID,
        "engine": "vllm",
        "dataset": "HuggingFaceH4/MATH-500",
        "split": "test",
        "correct": correct,
        "total": total,
        "accuracy": accuracy,
        "accuracy_percent": accuracy * 100,
        "batch_size": BATCH_SIZE,
        "max_input_tokens": MAX_INPUT_TOKENS,
        "max_new_tokens": MAX_NEW_TOKENS,
        "max_model_len": MAX_MODEL_LEN,
        "tensor_parallel_size": TENSOR_PARALLEL_SIZE,
        "predictions_file": str(PRED_PATH),
        "created_at": time.time(),
    }

    with METRICS_PATH.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print("MATH-500 result:", flush=True)
    print(metrics, flush=True)
    print("Predictions saved to:", PRED_PATH, flush=True)
    print("Metrics saved to:", METRICS_PATH, flush=True)


if __name__ == "__main__":
    main()
