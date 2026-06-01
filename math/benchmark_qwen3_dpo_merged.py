import gc
import json
import math
import os
import re
import time
from fractions import Fraction
from pathlib import Path

import torch
from tqdm.auto import tqdm
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, logging as hf_logging


os.environ.setdefault("TRANSFORMERS_NO_TORCHVISION", "1")
os.environ.setdefault("TRANSFORMERS_NO_VISION", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
hf_logging.set_verbosity_error()


# =========================
# Config
# =========================

MODEL_ID = "hai1710/Qwen3-1.7B-DPO"
BASE_MODEL_ID = "Makrrr/Qwen3-1.7B-GSM8K-GRPO-verl"
BENCHMARK_FILE = Path("/root/merged_math_benchmarks.json")
if not BENCHMARK_FILE.exists():
    BENCHMARK_FILE = Path("merged_math_benchmarks.json")

OUTPUT_DIR = Path("/root/qwen3-dpo-benchmark")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 8
MAX_INPUT_TOKENS = 1024
MAX_NEW_TOKENS = 4096
DTYPE = torch.bfloat16
ATTN_IMPL = "eager"

# Set to a small number, e.g. 20, only when debugging.
MAX_SAMPLES_PER_BENCHMARK = None


# =========================
# Answer parsing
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
# Prompting
# =========================

def render_prompt(tokenizer, problem, benchmark):
    if benchmark == "gsm8k_test":
        instruction = (
            "Solve the following grade-school math word problem. "
            "Reason step by step. Put the final answer on its own line after 'Answer:'."
        )
    else:
        instruction = (
            "Solve the following math problem. "
            "Reason step by step. Put the final answer on its own line after 'Answer:'."
        )

    messages = [{"role": "user", "content": f"{instruction}\n\n{problem}"}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def batched(items, batch_size):
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


def load_tokenizer():
    try:
        return AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    except Exception as exc:
        print("Tokenizer load from DPO repo failed, falling back to base tokenizer:", repr(exc))
        return AutoTokenizer.from_pretrained(BASE_MODEL_ID, trust_remote_code=True)


def load_model(device):
    try:
        return AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            torch_dtype=DTYPE,
            attn_implementation=ATTN_IMPL,
            trust_remote_code=True,
        ).to(device)
    except ValueError as exc:
        print("DPO repo config is not recognized. Loading Qwen3 config from base model:", BASE_MODEL_ID)
        print("Original error:", repr(exc))
        config = AutoConfig.from_pretrained(BASE_MODEL_ID, trust_remote_code=True)
        return AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            config=config,
            torch_dtype=DTYPE,
            attn_implementation=ATTN_IMPL,
            trust_remote_code=True,
        ).to(device)


# =========================
# Benchmark
# =========================

def load_benchmark_rows(path):
    with path.open("r", encoding="utf-8") as f:
        obj = json.load(f)

    rows = obj["data"] if isinstance(obj, dict) and "data" in obj else obj
    grouped = {}
    for row in rows:
        benchmark = row.get("benchmark", "unknown")
        grouped.setdefault(benchmark, []).append(row)

    if MAX_SAMPLES_PER_BENCHMARK is not None:
        grouped = {
            name: values[:MAX_SAMPLES_PER_BENCHMARK]
            for name, values in grouped.items()
        }
    return grouped


@torch.inference_mode()
def benchmark_one(model, tokenizer, device, benchmark, rows):
    pred_path = OUTPUT_DIR / f"predictions_{benchmark}.jsonl"
    correct = 0
    total = 0
    start_time = time.time()

    original_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    try:
        with pred_path.open("w", encoding="utf-8") as f:
            pbar = tqdm(
                list(batched(rows, BATCH_SIZE)),
                desc=f"Benchmark {benchmark}",
                dynamic_ncols=True,
            )
            for batch_rows in pbar:
                batch_t0 = time.time()
                prompts = [
                    render_prompt(tokenizer, row["problem"], benchmark)
                    for row in batch_rows
                ]

                inputs = tokenizer(
                    prompts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=MAX_INPUT_TOKENS,
                )
                inputs = {k: v.to(device) for k, v in inputs.items()}

                outputs = model.generate(
                    **inputs,
                    max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )

                prompt_len = inputs["input_ids"].shape[1]
                batch_correct = 0

                for row, output_ids in zip(batch_rows, outputs):
                    completion = tokenizer.decode(output_ids[prompt_len:], skip_special_tokens=True)
                    prediction = extract_answer(completion)
                    is_correct = answers_match(prediction, row.get("answer", "")) or answers_match(
                        completion,
                        row.get("answer", ""),
                    )

                    correct += int(is_correct)
                    batch_correct += int(is_correct)
                    total += 1

                    f.write(
                        json.dumps(
                            {
                                **row,
                                "model": MODEL_ID,
                                "prediction": prediction,
                                "correct": bool(is_correct),
                                "completion": completion,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                f.flush()

                elapsed = max(1e-9, time.time() - start_time)
                pbar.set_postfix(
                    {
                        "seen": total,
                        "correct": correct,
                        "acc": round(correct / max(1, total), 4),
                        "batch_ok": f"{batch_correct}/{len(batch_rows)}",
                        "sec/batch": round(time.time() - batch_t0, 1),
                        "sample/h": round(total / elapsed * 3600, 1),
                    }
                )
    finally:
        tokenizer.padding_side = original_padding_side
        gc.collect()
        torch.cuda.empty_cache()

    accuracy = correct / max(1, total)
    return {
        "benchmark": benchmark,
        "model": MODEL_ID,
        "correct": correct,
        "total": total,
        "accuracy": accuracy,
        "accuracy_percent": accuracy * 100,
        "predictions_file": str(pred_path),
        "created_at": time.time(),
    }


def main():
    print("MODEL_ID:", MODEL_ID)
    print("BENCHMARK_FILE:", BENCHMARK_FILE)
    print("OUTPUT_DIR:", OUTPUT_DIR)
    print("BATCH_SIZE:", BATCH_SIZE)
    print("MAX_INPUT_TOKENS:", MAX_INPUT_TOKENS)
    print("MAX_NEW_TOKENS:", MAX_NEW_TOKENS)

    grouped = load_benchmark_rows(BENCHMARK_FILE)
    print("Loaded benchmarks:", {k: len(v) for k, v in grouped.items()})

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    tokenizer = load_tokenizer()
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = load_model(device)
    model.eval()
    model.config.use_cache = True

    metrics = []
    for benchmark in ("gsm8k_test", "math500", "amc23"):
        if benchmark not in grouped:
            print("Skip missing benchmark:", benchmark)
            continue
        row = benchmark_one(model, tokenizer, device, benchmark, grouped[benchmark])
        metrics.append(row)
        print(
            f"{benchmark}: {row['correct']}/{row['total']} "
            f"= {row['accuracy_percent']:.2f}%"
        )

    metrics_path = OUTPUT_DIR / "benchmark_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "model": MODEL_ID,
                "benchmark_file": str(BENCHMARK_FILE),
                "batch_size": BATCH_SIZE,
                "max_input_tokens": MAX_INPUT_TOKENS,
                "max_new_tokens": MAX_NEW_TOKENS,
                "metrics": metrics,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print("Saved metrics:", metrics_path)


if __name__ == "__main__":
    main()
