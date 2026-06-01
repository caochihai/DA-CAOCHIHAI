import argparse
import ast
import csv
import json
import operator
import re
from collections import Counter
from fractions import Fraction
from pathlib import Path

from common import build_chat_prompt, generate_text_batch, load_model_and_tokenizer, read_hf_token


DEFAULT_DATA_PATH = r"D:\DATN\dataset\data\game24\game24_hard_0_90.csv"
DEFAULT_BASE_MODEL = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
DEFAULT_ADAPTER = "hai1710/Deepseek-Distill-7B-Game24-GRPO-lora"

SYSTEM_PROMPT = (
    "You are a mathematical reasoning assistant. Solve Game 24 puzzles. "
    "Use each given number exactly once. Think briefly inside <thought> tags, "
    "then put only the final expression inside <answer> tags."
)

BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


def parse_numbers(value: str) -> list[int]:
    return [int(x) for x in re.findall(r"-?\d+", value)]


def build_user_prompt(numbers: list[int]) -> str:
    joined = " ".join(str(x) for x in numbers)
    return (
        "Solve this Game 24 puzzle. Use each number exactly once and combine them "
        "with +, -, *, / and parentheses to make 24.\n"
        f"Numbers: {joined}"
    )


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


def load_game24_csv(path: str) -> list[dict]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    parser = argparse.ArgumentParser(description="Evaluate Game24 GRPO LoRA model.")
    parser.add_argument("--data", default=DEFAULT_DATA_PATH)
    parser.add_argument("--model", default=DEFAULT_BASE_MODEL, help="Base model repo/path.")
    parser.add_argument("--adapter", default=DEFAULT_ADAPTER, help="LoRA adapter repo/path. Use empty string for merged model.")
    parser.add_argument("--output-dir", default=r"D:\DATN\evaluate_trained_models\outputs\game24")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--no-4bit", action="store_true")
    args = parser.parse_args()

    adapter = args.adapter or None
    token = read_hf_token()
    model, tokenizer = load_model_and_tokenizer(
        args.model,
        adapter_name=adapter,
        load_in_4bit=not args.no_4bit,
        token=token,
    )

    rows = load_game24_csv(args.data)
    if args.limit:
        rows = rows[: args.limit]

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pred_path = output_dir / "predictions.jsonl"
    report_path = output_dir / "report.json"

    total = 0
    correct = 0
    error_counts = Counter()

    with pred_path.open("w", encoding="utf-8") as f:
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start : start + args.batch_size]
            batch_numbers = [parse_numbers(row["Puzzles"]) for row in batch]
            prompts = [
                build_chat_prompt(tokenizer, SYSTEM_PROMPT, build_user_prompt(numbers))
                for numbers in batch_numbers
            ]
            prediction_texts = generate_text_batch(
                model,
                tokenizer,
                prompts,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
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

            print(f"[Game24] {min(start + args.batch_size, len(rows))}/{len(rows)} | acc={correct / total:.4f}")

    report = {
        "task": "game24",
        "data": args.data,
        "model": args.model,
        "adapter": adapter,
        "total": total,
        "correct": correct,
        "accuracy": correct / total if total else 0.0,
        "error_counts": dict(error_counts),
        "prediction_file": str(pred_path),
    }
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
