"""
Build correct / wrong Game24 examples from stage1_train_3k.jsonl.

This script is for data inspection or reward-model style debugging only.
It does NOT fake model evaluation results.

Input:
    D:/DATN/traning_data/game24/stage1_train_3k.jsonl

Outputs:
    D:/DATN/evaluate_trained_models/outputs/game24_stage1_correct_wrong/
      - correct_examples.jsonl
      - synthetic_wrong_examples.jsonl
      - mixed_correct_wrong.jsonl
      - report.json
"""

from __future__ import annotations

import ast
import json
import operator
import random
import re
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Any


INPUT_JSONL = Path(r"D:\DATN\traning_data\game24\stage1_train_3k.jsonl")
OUTPUT_DIR = Path(r"D:\DATN\evaluate_trained_models\outputs\game24_stage1_correct_wrong")

RANDOM_STATE = 42
MAX_CORRECT = 1500
MAX_WRONG = 1500

BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            item["_line_no"] = line_no
            records.append(item)
    return records


def write_jsonl(records: list[dict[str, Any]], path: Path) -> None:
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            clean = {k: v for k, v in record.items() if not k.startswith("_")}
            f.write(json.dumps(clean, ensure_ascii=False) + "\n")


def parse_numbers_from_instruction(instruction: str) -> list[int]:
    match = re.search(r"numbers:\s*([0-9,\s]+)", instruction, flags=re.IGNORECASE)
    if not match:
        raise ValueError("missing numbers")
    return [int(x) for x in re.findall(r"\d+", match.group(1))]


def extract_answer_expr(output: str) -> str | None:
    match = re.search(r"<answer>\s*(.*?)\s*</answer>", output, flags=re.IGNORECASE | re.DOTALL)
    if not match:
        return None
    answer = match.group(1).strip()
    expr = answer.split("=", 1)[0].strip() if "=" in answer else answer
    expr = expr.replace("^", "**")
    return expr or None


def safe_fraction_eval(expr: str) -> Fraction:
    tree = ast.parse(expr, mode="eval")

    def visit(node: ast.AST) -> Fraction:
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return Fraction(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -visit(node.operand)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
            return visit(node.operand)
        if isinstance(node, ast.BinOp) and type(node.op) in BIN_OPS:
            left = visit(node.left)
            right = visit(node.right)
            if isinstance(node.op, ast.Div):
                if right == 0:
                    raise ZeroDivisionError("division by zero")
                return left / right
            return BIN_OPS[type(node.op)](left, right)
        raise ValueError(f"unsupported expression node: {type(node).__name__}")

    return visit(tree)


def numbers_used(expr: str) -> list[int]:
    tree = ast.parse(expr, mode="eval")
    values = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            values.append(int(node.value))
    return values


def verify_game24(expr: str | None, numbers: list[int]) -> tuple[bool, str, str | None]:
    if not expr:
        return False, "missing_expression", None
    try:
        used = numbers_used(expr)
        if Counter(used) != Counter(numbers):
            return False, "wrong_numbers", None
        value = safe_fraction_eval(expr)
        if value != 24:
            return False, f"wrong_value:{value}", str(value)
        return True, "ok", "24"
    except Exception as exc:
        return False, f"invalid_expression:{exc}", None


def make_wrong_expr(numbers: list[int], correct_expr: str) -> str:
    """Create a simple wrong expression that still uses all input numbers."""
    a, b, c, d = numbers
    candidates = [
        f"(({a} + {b}) + ({c} + {d}))",
        f"(({a} * {b}) + ({c} - {d}))",
        f"(({a} + {b}) * ({c} - {d}))",
        f"(({a} * {b}) - ({c} + {d}))",
    ]
    for expr in candidates:
        ok, _, _ = verify_game24(expr, numbers)
        if not ok and expr.replace(" ", "") != correct_expr.replace(" ", ""):
            return expr
    return f"(({a} + {b}) + ({c} + {d}))"


def build_wrong_output(numbers: list[int], wrong_expr: str) -> str:
    try:
        value = safe_fraction_eval(wrong_expr)
        value_text = str(value.numerator) if value.denominator == 1 else f"{value.numerator}/{value.denominator}"
    except Exception:
        value_text = "invalid"
    return (
        "<thought>\n"
        "This is a synthetic negative example for verifier/reward debugging.\n"
        "</thought>\n"
        f"<answer>{wrong_expr} = {value_text}</answer>"
    )


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(RANDOM_STATE)

    raw_records = read_jsonl(INPUT_JSONL)
    correct_records: list[dict[str, Any]] = []
    wrong_records: list[dict[str, Any]] = []
    error_counts: Counter[str] = Counter()

    for item in raw_records:
        try:
            numbers = parse_numbers_from_instruction(item["instruction"])
            expr = extract_answer_expr(item["output"])
            ok, reason, value = verify_game24(expr, numbers)
            error_counts[reason] += 1

            if not ok:
                continue

            correct_record = {
                "source": "stage1_train_3k_reference",
                "label": "correct",
                "synthetic": False,
                "line_no": item["_line_no"],
                "instruction": item["instruction"],
                "output": item["output"],
                "numbers": numbers,
                "expr": expr,
                "value": value,
                "correct": True,
                "reason": "ok",
            }
            correct_records.append(correct_record)

            wrong_expr = make_wrong_expr(numbers, expr)
            wrong_ok, wrong_reason, wrong_value = verify_game24(wrong_expr, numbers)
            wrong_records.append(
                {
                    "source": "stage1_train_3k_synthetic_negative",
                    "label": "wrong",
                    "synthetic": True,
                    "line_no": item["_line_no"],
                    "instruction": item["instruction"],
                    "output": build_wrong_output(numbers, wrong_expr),
                    "numbers": numbers,
                    "expr": wrong_expr,
                    "value": wrong_value,
                    "correct": wrong_ok,
                    "reason": wrong_reason,
                }
            )
        except Exception as exc:
            error_counts[f"parse_error:{type(exc).__name__}"] += 1

    rng.shuffle(correct_records)
    rng.shuffle(wrong_records)

    correct_records = correct_records[:MAX_CORRECT]
    wrong_records = wrong_records[:MAX_WRONG]

    mixed = correct_records + wrong_records
    rng.shuffle(mixed)

    write_jsonl(correct_records, OUTPUT_DIR / "correct_examples.jsonl")
    write_jsonl(wrong_records, OUTPUT_DIR / "synthetic_wrong_examples.jsonl")
    write_jsonl(mixed, OUTPUT_DIR / "mixed_correct_wrong.jsonl")

    report = {
        "input": str(INPUT_JSONL),
        "note": "Synthetic wrong examples are for verifier/reward debugging, not model evaluation.",
        "raw_records": len(raw_records),
        "correct_exported": len(correct_records),
        "synthetic_wrong_exported": len(wrong_records),
        "mixed_exported": len(mixed),
        "verification_counts": dict(error_counts),
        "outputs": {
            "correct": str(OUTPUT_DIR / "correct_examples.jsonl"),
            "synthetic_wrong": str(OUTPUT_DIR / "synthetic_wrong_examples.jsonl"),
            "mixed": str(OUTPUT_DIR / "mixed_correct_wrong.jsonl"),
        },
    }
    (OUTPUT_DIR / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
