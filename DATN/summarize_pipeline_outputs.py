from __future__ import annotations

import csv
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(r"D:\DATN\pipeline_outputs")
OUT_DIR = ROOT / "_summary"


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def infer_task(path: Path) -> str:
    text = str(path).lower()
    if "game24" in text:
        return "game24"
    if "prontoqa" in text or "pronto" in text:
        return "prontoqa"
    return "unknown"


def infer_model(path: Path) -> str:
    rel = path.relative_to(ROOT)
    return rel.parts[0] if rel.parts else "unknown"


def infer_strategy(path: Path) -> str:
    name = path.stem.lower()
    parent = path.parent.name.lower()
    text = f"{parent} {name}"

    if "tot" in name:
        return "tot"
    if "cot" in name:
        return "cot"
    if "baseline" in name:
        return "baseline"
    if "tot" in parent:
        return "tot"
    if "cot" in parent and "baseline" not in parent:
        return "cot"
    if "baseline" in parent:
        return "baseline"
    return "unknown"


def get_correct(record: dict[str, Any], task: str) -> bool | None:
    if task == "game24":
        value = record.get("is_correct", record.get("correct"))
    elif task == "prontoqa":
        value = record.get("final_correct", record.get("is_correct", record.get("correct")))
    else:
        value = record.get("is_correct", record.get("final_correct", record.get("correct")))

    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes", "correct"}:
            return True
        if lowered in {"false", "0", "no", "incorrect"}:
            return False
    return None


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def median(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def pct(value: float | None) -> str:
    return "" if value is None else f"{value * 100:.2f}%"


def number(value: float | None) -> str:
    return "" if value is None else f"{value:.4f}"


def summarize_file(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    data = load_json(path)
    if not isinstance(data, list):
        raise ValueError(f"{path} is not a JSON list")

    task = infer_task(path)
    model = infer_model(path)
    strategy = infer_strategy(path)

    total = len(data)
    status_counts = Counter(str(row.get("status", "missing")) for row in data if isinstance(row, dict))
    correct_values = [get_correct(row, task) for row in data if isinstance(row, dict)]
    valid_correct_values = [value for value in correct_values if value is not None]
    correct = sum(1 for value in valid_correct_values if value)

    times = [
        float(row["time"])
        for row in data
        if isinstance(row, dict) and isinstance(row.get("time"), (int, float))
    ]
    proof_scores = [
        float(row["proof_accuracy"])
        for row in data
        if isinstance(row, dict) and isinstance(row.get("proof_accuracy"), (int, float))
    ]

    has_answer_tag_values = [
        bool(row.get("has_answer_tag"))
        for row in data
        if isinstance(row, dict) and "has_answer_tag" in row
    ]
    truncated_values = [
        bool(row.get("truncated"))
        for row in data
        if isinstance(row, dict) and "truncated" in row
    ]

    summary = {
        "task": task,
        "model": model,
        "strategy": strategy,
        "file": str(path),
        "total": total,
        "scored": len(valid_correct_values),
        "correct": correct,
        "accuracy": correct / len(valid_correct_values) if valid_correct_values else None,
        "avg_time": mean(times),
        "median_time": median(times),
        "avg_proof_accuracy": mean(proof_scores),
        "has_answer_tag_rate": mean([1.0 if x else 0.0 for x in has_answer_tag_values]),
        "truncated_rate": mean([1.0 if x else 0.0 for x in truncated_values]),
        "status_counts": dict(status_counts),
    }

    group_rows: list[dict[str, Any]] = []
    for group_key in ["category", "Difficulty", "difficulty"]:
        grouped: dict[str, list[bool]] = defaultdict(list)
        for row in data:
            if not isinstance(row, dict) or group_key not in row:
                continue
            correct_value = get_correct(row, task)
            if correct_value is not None:
                grouped[str(row[group_key])].append(correct_value)
        for group_name, values in sorted(grouped.items()):
            group_rows.append(
                {
                    "task": task,
                    "model": model,
                    "strategy": strategy,
                    "group_type": group_key,
                    "group": group_name,
                    "total": len(values),
                    "correct": sum(1 for value in values if value),
                    "accuracy": sum(1 for value in values if value) / len(values) if values else None,
                    "file": str(path),
                }
            )

    error_rows: list[dict[str, Any]] = []
    if task == "game24":
        reason_counts = Counter()
        for row in data:
            if not isinstance(row, dict):
                continue
            if get_correct(row, task):
                reason_counts["correct"] += 1
            else:
                reason_counts[str(row.get("reason", "incorrect_or_missing_reason"))] += 1
        for reason, count in reason_counts.most_common():
            error_rows.append(
                {
                    "task": task,
                    "model": model,
                    "strategy": strategy,
                    "reason": reason,
                    "count": count,
                    "rate": count / total if total else None,
                    "file": str(path),
                }
            )

    return summary, group_rows, error_rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return

    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)

    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path: Path, summaries: list[dict[str, Any]]) -> None:
    lines = [
        "# Pipeline Output Summary",
        "",
        "| Task | Model | Strategy | Total | Correct | Accuracy | Avg time | Avg proof acc | Answer tag | Truncated |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in sorted(summaries, key=lambda x: (x["task"], x["model"], x["strategy"])):
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["task"]),
                    str(row["model"]),
                    str(row["strategy"]),
                    str(row["total"]),
                    str(row["correct"]),
                    pct(row["accuracy"]),
                    number(row["avg_time"]),
                    number(row["avg_proof_accuracy"]),
                    pct(row["has_answer_tag_rate"]),
                    pct(row["truncated_rate"]),
                ]
            )
            + " |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    if not ROOT.exists():
        raise FileNotFoundError(f"Folder not found: {ROOT}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    summaries: list[dict[str, Any]] = []
    group_rows: list[dict[str, Any]] = []
    error_rows: list[dict[str, Any]] = []

    result_files = [
        path
        for path in ROOT.rglob("*.json")
        if path.is_file() and "_summary" not in path.parts and "results" in path.name.lower()
    ]

    for path in sorted(result_files):
        summary, groups, errors = summarize_file(path)
        summaries.append(summary)
        group_rows.extend(groups)
        error_rows.extend(errors)

    json_ready = {
        "root": str(ROOT),
        "num_files": len(result_files),
        "summaries": summaries,
        "groups": group_rows,
        "errors": error_rows,
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(json_ready, indent=2, ensure_ascii=False), encoding="utf-8")
    write_csv(OUT_DIR / "summary.csv", summaries)
    write_csv(OUT_DIR / "group_breakdown.csv", group_rows)
    write_csv(OUT_DIR / "game24_error_breakdown.csv", error_rows)
    write_markdown(OUT_DIR / "summary.md", summaries)

    print(f"Found result files: {len(result_files)}")
    print(f"Wrote: {OUT_DIR / 'summary.csv'}")
    print(f"Wrote: {OUT_DIR / 'summary.md'}")
    print()
    for row in sorted(summaries, key=lambda x: (x["task"], x["model"], x["strategy"])):
        print(
            f"{row['task']:8s} | {row['strategy']:8s} | "
            f"{row['model']} | {row['correct']}/{row['scored']} | {pct(row['accuracy'])}"
        )


if __name__ == "__main__":
    main()
