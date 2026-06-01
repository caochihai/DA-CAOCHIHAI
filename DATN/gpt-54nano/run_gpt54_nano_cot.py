"""
Sequential Chain-of-Thought style evaluation with OpenAI GPT-5.4 Nano.

Inputs:
    D:/DATN/dataset/data/game24/game24_hard_0_90.json
    D:/DATN/dataset/data/prontoqa/prontoqa_full_benchmark.json

Outputs:
    D:/DATN/gpt-54nano/outputs_gpt54nano_cot/game24_cot_predictions.jsonl
    D:/DATN/gpt-54nano/outputs_gpt54nano_cot/game24_cot_report.json
    D:/DATN/gpt-54nano/outputs_gpt54nano_cot/prontoqa_cot_predictions.jsonl
    D:/DATN/gpt-54nano/outputs_gpt54nano_cot/prontoqa_cot_report.json
    D:/DATN/gpt-54nano/outputs_gpt54nano_cot/combined_cot_report.json

Install:
    pip install -U openai python-dotenv tqdm

Run:
    python D:/DATN/gpt-54nano/run_gpt54_nano_cot.py

Environment:
    OPENAI_API_KEY=...

Optional:
    MODEL_NAME=gpt-5.4-nano
    LIMIT=20
"""

from __future__ import annotations

import ast
import json
import operator
import os
import re
import time
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI
from tqdm import tqdm


ROOT = Path(r"D:\DATN")
GAME24_PATH = ROOT / "dataset" / "data" / "game24" / "game24_hard_0_90.json"
PRONTOQA_PATH = ROOT / "dataset" / "data" / "prontoqa" / "prontoqa_full_benchmark.json"
OUTPUT_DIR = ROOT / "gpt-54nano" / "outputs_gpt54nano_cot"

MODEL_NAME = os.environ.get("MODEL_NAME", "gpt-5.4-nano")
METHOD_NAME = "cot_sequential"
MAX_OUTPUT_TOKENS = int(os.environ.get("MAX_OUTPUT_TOKENS", "512"))
LIMIT = os.environ.get("LIMIT")
LIMIT = int(LIMIT) if LIMIT not in (None, "", "None", "none") else None
SLEEP_BETWEEN_CALLS = float(os.environ.get("SLEEP_BETWEEN_CALLS", "0"))
REQUEST_RETRIES = int(os.environ.get("REQUEST_RETRIES", "3"))

BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


def load_api_key() -> None:
    load_dotenv(ROOT / ".env")
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError(
            "Missing OPENAI_API_KEY. Put it in D:/DATN/.env or set it in the environment."
        )


def read_json(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected list JSON: {path}")
    return data[:LIMIT] if LIMIT is not None else data


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def read_done_indices(path: Path) -> set[int]:
    if not path.exists():
        return set()
    done: set[int] = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                item = json.loads(line)
                done.add(int(item["idx"]))
            except Exception:
                continue
    return done


def call_openai_model(client: OpenAI, system_prompt: str, user_prompt: str) -> str:
    """Call model sequentially. Prefer Responses API, fallback to Chat Completions."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    last_error: Exception | None = None

    for attempt in range(1, REQUEST_RETRIES + 1):
        try:
            response = client.responses.create(
                model=MODEL_NAME,
                input=messages,
                max_output_tokens=MAX_OUTPUT_TOKENS,
            )
            return response.output_text.strip()
        except Exception as exc:
            last_error = exc
            try:
                response = client.chat.completions.create(
                    model=MODEL_NAME,
                    messages=messages,
                    max_completion_tokens=MAX_OUTPUT_TOKENS,
                )
                return (response.choices[0].message.content or "").strip()
            except Exception as chat_exc:
                last_error = chat_exc
                wait_s = min(30, 2 * attempt)
                print(f"[WARN] OpenAI call failed attempt {attempt}/{REQUEST_RETRIES}: {chat_exc}")
                time.sleep(wait_s)

    raise RuntimeError(f"OpenAI call failed after retries: {last_error}")


def call_openai_or_error(client: OpenAI, system_prompt: str, user_prompt: str) -> tuple[str, str | None]:
    try:
        return call_openai_model(client, system_prompt, user_prompt), None
    except Exception as exc:
        return "", str(exc)


# ---------------------------------------------------------------------------
# Game24
# ---------------------------------------------------------------------------


GAME24_SYSTEM = (
    "You are a mathematical reasoning assistant. Solve Game 24 puzzles. "
    "Use each given number exactly once. Provide a concise explanation, "
    "then return the final expression inside <answer> tags. Do not reveal hidden chain-of-thought."
)


def build_game24_prompt(numbers_text: str) -> str:
    return (
        "Solve this Game 24 puzzle. Use each number exactly once and combine them "
        "with +, -, *, /, and parentheses to make 24.\n"
        f"Numbers: {numbers_text}\n"
        "Give a brief solution summary in <solution>...</solution>. "
        "Put only the final expression in <answer>...</answer>."
    )


def clean_expression(text: str) -> str:
    text = text.replace("×", "*").replace("÷", "/").replace("−", "-")
    text = re.sub(r"\\times|\\cdot", "*", text)
    text = re.sub(r"\\div", "/", text)
    text = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", text)
    text = re.sub(r"\\left|\\right", "", text)
    text = re.sub(r"\s*=\s*24\s*\.?$", "", text)
    text = re.sub(r"[^0-9+\-*/().\s]", "", text)
    return text.strip()


def extract_game24_expr(text: str) -> str | None:
    matches = list(re.finditer(r"<answer>\s*(.*?)\s*</answer>", text, flags=re.I | re.S))
    if matches:
        return clean_expression(matches[-1].group(1))

    eq24 = list(re.finditer(r"([\d+\-*/().\s×÷−]+)\s*=\s*24", text))
    if eq24:
        return clean_expression(eq24[-1].group(1))

    return None


def safe_fraction_eval(expr: str) -> Fraction:
    tree = ast.parse(expr, mode="eval")

    def visit(node: ast.AST) -> Fraction:
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return Fraction(node.value)
        if isinstance(node, ast.Constant) and isinstance(node.value, float):
            return Fraction(str(node.value))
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
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            value = Fraction(str(node.value))
            if value.denominator != 1:
                raise ValueError("non-integer literal")
            values.append(int(value))
    return values


def verify_game24(expr: str | None, numbers: list[int]) -> tuple[bool, str]:
    if not expr:
        return False, "missing_expression"
    try:
        if Counter(numbers_used(expr)) != Counter(numbers):
            return False, "wrong_numbers"
        value = safe_fraction_eval(expr)
        if value != 24:
            return False, f"wrong_value:{value}"
        return True, "ok"
    except Exception as exc:
        return False, f"invalid_expression:{exc}"


def evaluate_game24(client: OpenAI) -> dict[str, Any]:
    rows = read_json(GAME24_PATH)
    pred_path = OUTPUT_DIR / "game24_cot_predictions.jsonl"
    report_path = OUTPUT_DIR / "game24_cot_report.json"
    done = read_done_indices(pred_path)

    total = len(rows)
    correct = 0
    error_counts: Counter[str] = Counter()

    # Count existing results when resuming.
    if pred_path.exists():
        with pred_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                item = json.loads(line)
                correct += int(bool(item.get("correct")))
                error_counts[str(item.get("reason", "unknown"))] += 1

    for idx, row in enumerate(tqdm(rows, desc=f"Game24 {MODEL_NAME} CoT")):
        if idx in done:
            continue

        numbers_text = str(row["Puzzles"])
        numbers = [int(x) for x in re.findall(r"-?\d+", numbers_text)]
        prompt = build_game24_prompt(numbers_text)
        started = time.time()
        prediction, call_error = call_openai_or_error(client, GAME24_SYSTEM, prompt)
        if call_error:
            prediction = f"[ERROR] {call_error}"
        expr = extract_game24_expr(prediction)
        ok, reason = verify_game24(expr, numbers)
        if call_error:
            reason = "api_error"
        duration = round(time.time() - started, 3)

        correct += int(ok)
        error_counts[reason] += 1

        append_jsonl(
            pred_path,
            {
                "idx": idx,
                "rank": row.get("Rank"),
                "puzzle": numbers_text,
                "numbers": numbers,
                "difficulty": row.get("Difficulty"),
                "solved_rate": row.get("Solved rate"),
                "prediction_text": prediction,
                "expr": expr,
                "correct": ok,
                "reason": reason,
                "api_error": call_error,
                "time": duration,
            },
        )
        if SLEEP_BETWEEN_CALLS > 0:
            time.sleep(SLEEP_BETWEEN_CALLS)

    completed = len(read_done_indices(pred_path))
    report = {
        "task": "game24",
        "method": METHOD_NAME,
        "model": MODEL_NAME,
        "data": str(GAME24_PATH),
        "total": total,
        "completed": completed,
        "correct": correct,
        "accuracy": correct / completed if completed else 0.0,
        "error_counts": dict(error_counts),
        "prediction_file": str(pred_path),
    }
    write_json(report_path, report)
    return report


# ---------------------------------------------------------------------------
# ProntoQA
# ---------------------------------------------------------------------------


PRONTO_SYSTEM = (
    "You are a logical reasoning assistant. Use the provided context only. "
    "Provide a concise explanation, then return the final answer as True, False, "
    "or Unknown inside <answer> tags. Do not reveal hidden chain-of-thought."
)


def build_pronto_prompt(example: dict[str, Any]) -> str:
    return (
        "Context:\n"
        f"{example['context']}\n\n"
        "Question:\n"
        f"{example['query']}\n\n"
        "Decide whether the query is True, False, or Unknown. "
        "Give a brief solution summary in <solution>...</solution>, then give the final label in <answer>...</answer>."
    )


def normalize_label(text: Any) -> str | None:
    value = str(text).strip().lower()
    answer_match = re.search(r"<answer>\s*(.*?)\s*</answer>", value, flags=re.S | re.I)
    if answer_match:
        value = answer_match.group(1).strip().lower()

    if re.search(r"\b(true|yes|entailed|correct)\b", value):
        return "true"
    if re.search(r"\b(false|no|contradiction|incorrect)\b", value):
        return "false"
    if re.search(r"\b(unknown|uncertain|undetermined|not enough|cannot determine)\b", value):
        return "unknown"
    return None


def evaluate_prontoqa(client: OpenAI) -> dict[str, Any]:
    rows = read_json(PRONTOQA_PATH)
    pred_path = OUTPUT_DIR / "prontoqa_cot_predictions.jsonl"
    report_path = OUTPUT_DIR / "prontoqa_cot_report.json"
    done = read_done_indices(pred_path)

    total = len(rows)
    correct = 0
    invalid = 0

    if pred_path.exists():
        with pred_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                item = json.loads(line)
                correct += int(bool(item.get("correct")))
                invalid += int(item.get("pred") is None)

    for idx, row in enumerate(tqdm(rows, desc=f"ProntoQA {MODEL_NAME} CoT")):
        if idx in done:
            continue

        prompt = build_pronto_prompt(row)
        started = time.time()
        prediction, call_error = call_openai_or_error(client, PRONTO_SYSTEM, prompt)
        if call_error:
            prediction = f"[ERROR] {call_error}"
        pred_label = normalize_label(prediction)
        gold_label = normalize_label(row.get("answer", ""))
        ok = pred_label == gold_label and pred_label is not None
        duration = round(time.time() - started, 3)

        correct += int(ok)
        invalid += int(pred_label is None)

        append_jsonl(
            pred_path,
            {
                "idx": idx,
                "id": row.get("id"),
                "category": row.get("category"),
                "gold": gold_label,
                "pred": pred_label,
                "correct": ok,
                "prediction_text": prediction,
                "api_error": call_error,
                "time": duration,
            },
        )
        if SLEEP_BETWEEN_CALLS > 0:
            time.sleep(SLEEP_BETWEEN_CALLS)

    completed = len(read_done_indices(pred_path))
    report = {
        "task": "prontoqa",
        "method": METHOD_NAME,
        "model": MODEL_NAME,
        "data": str(PRONTOQA_PATH),
        "total": total,
        "completed": completed,
        "correct": correct,
        "invalid": invalid,
        "accuracy": correct / completed if completed else 0.0,
        "prediction_file": str(pred_path),
    }
    write_json(report_path, report)
    return report


def main() -> None:
    load_api_key()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    client = OpenAI()

    print("=" * 70)
    print("Sequential OpenAI CoT evaluation")
    print("=" * 70)
    print("Model   :", MODEL_NAME)
    print("Game24  :", GAME24_PATH)
    print("ProntoQA:", PRONTOQA_PATH)
    print("Output  :", OUTPUT_DIR)
    print("Limit   :", LIMIT)

    game24_report = evaluate_game24(client)
    print(json.dumps(game24_report, indent=2, ensure_ascii=False))

    prontoqa_report = evaluate_prontoqa(client)
    print(json.dumps(prontoqa_report, indent=2, ensure_ascii=False))

    combined = {
        "model": MODEL_NAME,
        "method": METHOD_NAME,
        "game24": game24_report,
        "prontoqa": prontoqa_report,
    }
    write_json(OUTPUT_DIR / "combined_cot_report.json", combined)
    print("=" * 70)
    print("Done.")


if __name__ == "__main__":
    main()
