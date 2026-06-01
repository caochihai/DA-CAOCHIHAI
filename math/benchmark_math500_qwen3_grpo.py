import gc
import json
import math
import os
import re
import time
from fractions import Fraction
from pathlib import Path

import torch
from datasets import load_dataset
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, logging as hf_logging


os.environ.setdefault("TRANSFORMERS_NO_TORCHVISION", "1")
os.environ.setdefault("TRANSFORMERS_NO_VISION", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
hf_logging.set_verbosity_error()


# =========================
# Config
# =========================

MODEL_ID = "Makrrr/Qwen3-1.7B-GSM8K-GRPO-verl"

OUTPUT_DIR = Path("/root/math500_eval_qwen3_grpo")
if os.name == "nt":
    OUTPUT_DIR = Path("math500_eval_qwen3_grpo")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PRED_PATH = OUTPUT_DIR / "predictions_math500.jsonl"
METRICS_PATH = OUTPUT_DIR / "metrics_math500.json"

MATH500_MAX_SAMPLES = None
BATCH_SIZE = 4
MAX_INPUT_TOKENS = 1024
MAX_NEW_TOKENS = 4096

DTYPE = torch.bfloat16
ATTN_IMPL = "eager"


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
# Prompt and data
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


# =========================
# Eval
# =========================

def main():
    print("MODEL_ID:", MODEL_ID)
    print("OUTPUT_DIR:", OUTPUT_DIR)
    print("BATCH_SIZE:", BATCH_SIZE)
    print("MAX_INPUT_TOKENS:", MAX_INPUT_TOKENS)
    print("MAX_NEW_TOKENS:", MAX_NEW_TOKENS)

    examples = load_math500_examples()
    print("MATH-500 samples:", len(examples), flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device, flush=True)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0), flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=DTYPE,
        attn_implementation=ATTN_IMPL,
        trust_remote_code=True,
    ).to(device)
    model.eval()
    model.config.use_cache = True

    gc.collect()
    torch.cuda.empty_cache()

    correct = 0
    total = 0
    start_time = time.time()

    original_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    try:
        with PRED_PATH.open("w", encoding="utf-8") as f:
            pbar = tqdm(
                range(0, len(examples), BATCH_SIZE),
                desc="Eval MATH-500",
                total=(len(examples) + BATCH_SIZE - 1) // BATCH_SIZE,
                dynamic_ncols=True,
            )
            for start in pbar:
                batch_t0 = time.time()
                batch_examples = examples[start : start + BATCH_SIZE]
                prompts = [render_prompt(tokenizer, ex["problem"]) for ex in batch_examples]

                inputs = tokenizer(
                    prompts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=MAX_INPUT_TOKENS,
                )
                inputs = {k: v.to(device) for k, v in inputs.items()}

                with torch.inference_mode():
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

                for ex, output_ids in zip(batch_examples, outputs):
                    completion = tokenizer.decode(output_ids[prompt_len:], skip_special_tokens=True)
                    pred = extract_answer(completion)
                    ok = answers_match(pred, ex["answer"]) or answers_match(completion, ex["answer"])

                    correct += int(ok)
                    batch_correct += int(ok)
                    total += 1

                    f.write(
                        json.dumps(
                            {
                                **ex,
                                "model": MODEL_ID,
                                "prediction": pred,
                                "correct": bool(ok),
                                "completion": completion,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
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
    finally:
        tokenizer.padding_side = original_padding_side
        gc.collect()
        torch.cuda.empty_cache()

    accuracy = correct / max(1, total)
    metrics = {
        "model": MODEL_ID,
        "dataset": "HuggingFaceH4/MATH-500",
        "split": "test",
        "correct": correct,
        "total": total,
        "accuracy": accuracy,
        "accuracy_percent": accuracy * 100,
        "batch_size": BATCH_SIZE,
        "max_input_tokens": MAX_INPUT_TOKENS,
        "max_new_tokens": MAX_NEW_TOKENS,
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
