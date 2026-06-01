# %%
# ================================================================
# EVALUATE GAME24
# Model: Game24 GRPO LoRA
# Chay tung cell trong VS Code/Jupyter hoac convert sang .ipynb bang jupytext.
# ================================================================

from pathlib import Path
from collections import Counter
from fractions import Fraction
import ast
import csv
import json
import operator
import re
import sys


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
        f"Khong tim thay {filename}. Hay upload ca folder evaluate_trained_models "
        f"hoac copy {filename} vao cung thu muc voi notebook."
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

DATA_PATH = str(find_file("game24_hard_0_90.csv"))

# File train GRPO chi day LoRA adapter, nen mac dinh load base + adapter.
MODEL_NAME = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
ADAPTER_NAME = "hai1710/Deepseek-Distill-7B-Game24-GRPO-lora"

# Neu sau nay ban merge model Game24 len HF, co the doi thanh:
# MODEL_NAME = "hai1710/Deepseek-Distill-7B-Game24-GRPO"
# ADAPTER_NAME = None

OUTPUT_DIR = str(COMMON_PATH.parent / "outputs" / "game24")

LIMIT = None          # Dat 20 de test nhanh, None de chay toan bo
BATCH_SIZE = 32
LOAD_IN_4BIT = True
MAX_NEW_TOKENS = 256
TEMPERATURE = 0.0


# %%
# ================================================================
# CELL 2: PROMPT TEMPLATE
# ================================================================

SYSTEM_PROMPT = (
    "You are a mathematical reasoning assistant. Solve Game 24 puzzles. "
    "Use each given number exactly once. Think briefly inside <thought> tags, "
    "then put only the final expression inside <answer> tags."
)


def build_user_prompt(numbers: list[int]) -> str:
    joined = " ".join(str(x) for x in numbers)
    return (
        "Solve this Game 24 puzzle. Use each number exactly once and combine them "
        "with +, -, *, / and parentheses to make 24.\n"
        f"Numbers: {joined}"
    )


# %%
# ================================================================
# CELL 3: HAM DOC DU LIEU
# ================================================================

def parse_numbers(value: str) -> list[int]:
    return [int(x) for x in re.findall(r"-?\d+", value)]


def load_game24_csv(path: str) -> list[dict]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


rows = load_game24_csv(DATA_PATH)
if LIMIT is not None:
    rows = rows[:LIMIT]

print(f"Loaded Game24 samples: {len(rows):,}")
print(rows[0])
print("Numbers:", parse_numbers(rows[0]["Puzzles"]))


# %%
# ================================================================
# CELL 4: HAM VERIFY GAME24
# ================================================================

BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


def extract_answer_expr(text: str) -> str | None:
    match = re.search(r"<answer>\s*(.*?)\s*</answer>", text, flags=re.DOTALL | re.IGNORECASE)
    if match:
        expr = match.group(1).strip()
    else:
        candidates = re.findall(r"[0-9+\-*/().\s]+(?:=\s*24)?", text)
        candidates = [item.strip() for item in candidates if any(op in item for op in "+-*/")]
        expr = candidates[-1] if candidates else ""

    expr = expr.replace("Ġ", " ").replace("Ċ", "\n")
    expr = expr.replace("×", "*").replace("÷", "/")
    expr = re.sub(r"=\s*24\s*\.?$", "", expr).strip()
    expr = expr.strip("` ")
    return expr or None


def safe_fraction_eval(expr: str) -> Fraction:
    tree = ast.parse(expr, mode="eval")

    def visit(node):
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return Fraction(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -visit(node.operand)
        if isinstance(node, ast.BinOp) and type(node.op) in BIN_OPS:
            left = visit(node.left)
            right = visit(node.right)
            if isinstance(node.op, ast.Div):
                if right == 0:
                    raise ZeroDivisionError("division by zero")
                return left / right
            return BIN_OPS[type(node.op)](left, right)
        raise ValueError(f"Unsupported expression node: {type(node).__name__}")

    return visit(tree)


def numbers_used(expr: str) -> list[int]:
    tree = ast.parse(expr, mode="eval")
    values = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            values.append(int(node.value))
    return values


def verify_game24(expr: str | None, numbers: list[int], target: int = 24) -> tuple[bool, str]:
    if not expr:
        return False, "missing_expression"
    try:
        used = numbers_used(expr)
        if Counter(used) != Counter(numbers):
            return False, "wrong_numbers"
        value = safe_fraction_eval(expr)
        if value != target:
            return False, f"wrong_value:{value}"
        return True, "ok"
    except Exception as exc:
        return False, f"invalid_expression:{exc}"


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

sample = rows[0]
numbers = parse_numbers(sample["Puzzles"])
prompt = build_chat_prompt(tokenizer, SYSTEM_PROMPT, build_user_prompt(numbers))

prediction_text = generate_text(
    model,
    tokenizer,
    prompt,
    max_new_tokens=MAX_NEW_TOKENS,
    temperature=TEMPERATURE,
)

expr = extract_answer_expr(prediction_text)
ok, reason = verify_game24(expr, numbers)

print("PUZZLE:", numbers)
print("EXPR:", expr)
print("OK:", ok, "|", reason)
print(prediction_text)


# %%
# ================================================================
# CELL 7: CHAY EVALUATION TOAN BO
# ================================================================

output_dir = Path(OUTPUT_DIR)
output_dir.mkdir(parents=True, exist_ok=True)

pred_path = output_dir / "predictions.jsonl"
report_path = output_dir / "report.json"

total = 0
correct = 0
error_counts = Counter()

with pred_path.open("w", encoding="utf-8") as f:
    for start in range(0, len(rows), BATCH_SIZE):
        batch = rows[start : start + BATCH_SIZE]
        batch_numbers = [parse_numbers(row["Puzzles"]) for row in batch]
        prompts = [
            build_chat_prompt(tokenizer, SYSTEM_PROMPT, build_user_prompt(numbers))
            for numbers in batch_numbers
        ]

        prediction_texts = generate_text_batch(
            model,
            tokenizer,
            prompts,
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=TEMPERATURE,
        )

        for offset, (row, numbers, prediction_text) in enumerate(
            zip(batch, batch_numbers, prediction_texts)
        ):
            idx = start + offset
            expr = extract_answer_expr(prediction_text)
            ok, reason = verify_game24(expr, numbers)

            total += 1
            correct += int(ok)
            error_counts[reason] += 1

            record = {
                "idx": idx,
                "rank": row.get("Rank"),
                "puzzle": row.get("Puzzles"),
                "numbers": numbers,
                "difficulty": row.get("Difficulty"),
                "solved_rate": row.get("Solved rate"),
                "expr": expr,
                "correct": ok,
                "reason": reason,
                "prediction_text": prediction_text,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

        print(f"{min(start + BATCH_SIZE, len(rows))}/{len(rows)} | acc={correct / total:.4f}")


# %%
# ================================================================
# CELL 8: LUU REPORT
# ================================================================

report = {
    "task": "game24",
    "data": DATA_PATH,
    "model": MODEL_NAME,
    "adapter": ADAPTER_NAME,
    "total": total,
    "correct": correct,
    "accuracy": correct / total if total else 0.0,
    "error_counts": dict(error_counts),
    "prediction_file": str(pred_path),
}

report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(report, indent=2, ensure_ascii=False))
