# %%
# ================================================================
# EVALUATE MATH LEVEL 5
# Model: Math Level 5 SFT
# Chay tung cell trong VS Code/Jupyter hoac convert sang .ipynb bang jupytext.
# ================================================================

from pathlib import Path
import json
import re
import sys


def find_file(filename: str) -> Path:
    candidates = [
        Path.cwd(),
        Path.cwd() / "evaluate_trained_models",
        Path.cwd() / "traning_data" / "math_lv5",
        Path("/kaggle/working"),
        Path("/kaggle/working/evaluate_trained_models"),
        Path("/content"),
        Path("/content/evaluate_trained_models"),
        Path("/root"),
        Path("/root/evaluate_trained_models"),
        Path("/root/traning_data/math_lv5"),
    ]
    for base in candidates:
        path = base / filename
        if path.exists():
            return path

    found = list(Path.cwd().rglob(filename))
    if found:
        return found[0]

    raise FileNotFoundError(
        f"Khong tim thay {filename}. Hay upload file benchmark va common.py len cloud."
    )


COMMON_PATH = find_file("common.py")
if str(COMMON_PATH.parent) not in sys.path:
    sys.path.insert(0, str(COMMON_PATH.parent))

print("Loaded common.py from:", COMMON_PATH)

from common import (
    build_chat_prompt,
    generate_text,
    generate_text_batch,
    load_model_and_tokenizer,
    read_hf_token,
)


# %%
# ================================================================
# CELL 1: CAU HINH
# ================================================================

# Mac dinh benchmark tren tap dev 300 mau.
TEST_DATA_PATH = str(find_file("math_level5_dev_300.jsonl"))

# Mac dinh dung model da merge sau khi train Math SFT.
MODEL_NAME = "hai1710/Deepseek-Qwen3-math-SFT"
ADAPTER_NAME = None

# Neu muon dung base + LoRA adapter thi doi nhu sau:
# MODEL_NAME = "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B"
# ADAPTER_NAME = "hai1710/Deepseek-Qwen3-math-SFT-lora"

OUTPUT_DIR = str(COMMON_PATH.parent / "outputs" / "math_lv5_test")

LIMIT = None          # Dat 20 de test nhanh, None de chay toan bo
BATCH_SIZE = 32
LOAD_IN_4BIT = False # A100/H100/H200 nen de False de tranh loi bitsandbytes
MAX_NEW_TOKENS = 2048
TEMPERATURE = 0.0


# %%
# ================================================================
# CELL 2: PROMPT TEMPLATE
# ================================================================

SYSTEM_PROMPT = (
    "You are a mathematical reasoning assistant. Solve the problem carefully. "
    "Show concise step-by-step reasoning and provide the final answer in LaTeX, "
    "using \\boxed{} when appropriate."
)


def build_user_prompt(example: dict) -> str:
    return example["problem"]


# %%
# ================================================================
# CELL 3: HAM DOC JSONL
# ================================================================

def read_jsonl(path: str) -> list[dict]:
    records = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


examples = read_jsonl(TEST_DATA_PATH)
if LIMIT is not None:
    examples = examples[:LIMIT]

print(f"Loaded Math Level 5 TEST/DEV samples: {len(examples):,}")
print(examples[0].keys())
print("Type:", examples[0].get("type"))
print("Problem:", examples[0]["problem"][:500])


# %%
# ================================================================
# CELL 4: HAM TRICH VA SO SANH DAP AN
# ================================================================

def extract_boxed(text: str) -> str | None:
    if not text:
        return None

    # Bat \boxed{...} co xu ly ngoac long nhau don gian.
    marker = r"\boxed{"
    start = text.rfind(marker)
    if start == -1:
        return None

    i = start + len(marker)
    depth = 1
    chars = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
            chars.append(ch)
        elif ch == "}":
            depth -= 1
            if depth > 0:
                chars.append(ch)
        else:
            chars.append(ch)
        i += 1

    return "".join(chars).strip() if depth == 0 else None


def extract_final_answer(text: str) -> str | None:
    boxed = extract_boxed(text)
    if boxed:
        return boxed

    answer_tag = re.search(r"<answer>\s*(.*?)\s*</answer>", text, flags=re.DOTALL | re.IGNORECASE)
    if answer_tag:
        return answer_tag.group(1).strip()

    patterns = [
        r"(?:final answer|answer|therefore|thus)\s*(?:is|:)?\s*([^\n.]+)",
        r"\$([^$]+)\$",
    ]
    for pattern in patterns:
        matches = re.findall(pattern, text, flags=re.IGNORECASE)
        if matches:
            return matches[-1].strip()

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1] if lines else None


def normalize_answer(ans: str | None) -> str | None:
    if ans is None:
        return None
    ans = ans.strip()
    ans = ans.replace("\\left", "").replace("\\right", "")
    ans = ans.replace("\\,", "").replace("\\!", "")
    ans = ans.replace("$", "")
    ans = re.sub(r"\\text\{([^}]*)\}", r"\1", ans)
    ans = re.sub(r"\s+", "", ans)
    ans = ans.rstrip(".")
    return ans.lower()


def is_answer_correct(prediction_text: str, gold_solution: str) -> tuple[bool, str | None, str | None]:
    pred_answer = extract_final_answer(prediction_text)
    gold_answer = extract_final_answer(gold_solution)
    pred_norm = normalize_answer(pred_answer)
    gold_norm = normalize_answer(gold_answer)
    return pred_norm is not None and pred_norm == gold_norm, pred_answer, gold_answer


# %%
# ================================================================
# CELL 5: LOAD MODEL
# ================================================================

hf_token = read_hf_token()

model, tokenizer = load_model_and_tokenizer(
    MODEL_NAME,
    adapter_name=ADAPTER_NAME,
    load_in_4bit=LOAD_IN_4BIT,
    token=hf_token,
)

print("Model loaded.")
print("Model:", MODEL_NAME)
print("Adapter:", ADAPTER_NAME)


# %%
# ================================================================
# CELL 6: TEST 1 SAMPLE
# ================================================================

sample = examples[0]
prompt = build_chat_prompt(tokenizer, SYSTEM_PROMPT, build_user_prompt(sample))

prediction_text = generate_text(
    model,
    tokenizer,
    prompt,
    max_new_tokens=MAX_NEW_TOKENS,
    temperature=TEMPERATURE,
)

ok, pred_answer, gold_answer = is_answer_correct(prediction_text, sample["solution"])

print("GOLD:", gold_answer)
print("PRED:", pred_answer)
print("OK:", ok)
print(prediction_text[:2000])


# %%
# ================================================================
# CELL 7: CHAY EVALUATION TOAN BO CO RESUME
# ================================================================

output_dir = Path(OUTPUT_DIR)
output_dir.mkdir(parents=True, exist_ok=True)

pred_path = output_dir / "predictions.jsonl"
report_path = output_dir / "report.json"

done_indices = set()
total = 0
correct = 0
invalid = 0

if pred_path.exists():
    with pred_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
                idx = item.get("idx")
                if idx is None:
                    continue
                idx = int(idx)
                if idx in done_indices:
                    continue
                done_indices.add(idx)
                total += 1
                correct += int(item.get("correct") is True)
                invalid += int(item.get("pred_answer") is None)
            except Exception as e:
                print("Skip broken line:", e)

print(f"Already done: {total}/{len(examples)} | acc={correct / total:.4f}" if total else "No previous results.")
print(f"Remaining: {len(examples) - len(done_indices)}")

remaining_indices = [idx for idx in range(len(examples)) if idx not in done_indices]

with pred_path.open("a", encoding="utf-8") as f:
    for batch_start in range(0, len(remaining_indices), BATCH_SIZE):
        batch_indices = remaining_indices[batch_start : batch_start + BATCH_SIZE]
        batch = [examples[idx] for idx in batch_indices]

        prompts = [
            build_chat_prompt(tokenizer, SYSTEM_PROMPT, build_user_prompt(example))
            for example in batch
        ]

        prediction_texts = generate_text_batch(
            model,
            tokenizer,
            prompts,
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=TEMPERATURE,
        )

        for idx, example, prediction_text in zip(batch_indices, batch, prediction_texts):
            is_correct, pred_answer, gold_answer = is_answer_correct(prediction_text, example["solution"])

            total += 1
            correct += int(is_correct)
            invalid += int(pred_answer is None)

            record = {
                "idx": idx,
                "type": example.get("type"),
                "level": example.get("level"),
                "gold_answer": gold_answer,
                "pred_answer": pred_answer,
                "gold_norm": normalize_answer(gold_answer),
                "pred_norm": normalize_answer(pred_answer),
                "correct": is_correct,
                "problem": example.get("problem"),
                "prediction_text": prediction_text,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()

        report = {
            "task": "math_lv5",
            "data": TEST_DATA_PATH,
            "split": "dev_or_test",
            "model": MODEL_NAME,
            "adapter": ADAPTER_NAME,
            "total": total,
            "correct": correct,
            "invalid": invalid,
            "accuracy": correct / total if total else 0.0,
            "prediction_file": str(pred_path),
        }
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

        print(f"{total}/{len(examples)} | acc={correct / total:.4f}")

print("DONE")
print(json.dumps(report, indent=2, ensure_ascii=False))


# %%
# ================================================================
# CELL 8: THONG KE THEO TYPE
# ================================================================

from collections import defaultdict

by_type = defaultdict(lambda: {"total": 0, "correct": 0})

with pred_path.open("r", encoding="utf-8") as f:
    for line in f:
        if not line.strip():
            continue
        item = json.loads(line)
        key = item.get("type", "unknown")
        by_type[key]["total"] += 1
        by_type[key]["correct"] += int(item.get("correct") is True)

for key, stat in sorted(by_type.items()):
    acc = stat["correct"] / stat["total"] if stat["total"] else 0.0
    print(f"{key:25s} {stat['correct']:4d}/{stat['total']:<4d} acc={acc:.4f}")
