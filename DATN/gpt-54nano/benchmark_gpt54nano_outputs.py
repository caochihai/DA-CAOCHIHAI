from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUTS_DIR = SCRIPT_DIR / "outputs_gpt54nano_cot"
DEFAULT_REPORT_DIR = DEFAULT_OUTPUTS_DIR / "benchmark_reports"


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return data


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows

    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_no}: {exc}") from exc
            if isinstance(item, dict):
                rows.append(item)
    return rows


def infer_task(path: Path, report: dict[str, Any]) -> str:
    if report.get("task"):
        return str(report["task"])
    name = path.name.lower()
    if "game24" in name:
        return "game24"
    if "prontoqa" in name or "pronto" in name:
        return "prontoqa"
    return "unknown"


def infer_method(path: Path, report: dict[str, Any]) -> str:
    if report.get("method"):
        return str(report["method"])
    name = path.name.lower()
    if "cot" in name:
        return "cot"
    if "baseline" in name:
        return "baseline"
    return "unknown"


def resolve_prediction_file(report_path: Path, report: dict[str, Any]) -> Path | None:
    if report.get("prediction_file"):
        prediction_path = Path(str(report["prediction_file"]))
        if prediction_path.exists():
            return prediction_path

    task = infer_task(report_path, report)
    candidates = sorted(report_path.parent.glob(f"{task}*predictions*.jsonl"))
    return candidates[0] if candidates else None


def as_bool(value: Any) -> bool | None:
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
    return "-" if value is None else f"{value * 100:.2f}%"


def seconds(value: float | None) -> str:
    return "-" if value is None else f"{value:.3f}s"


def number(value: int | float | None) -> str:
    return "-" if value is None else str(value)


def summarize_report(report_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    report = read_json(report_path)
    task = infer_task(report_path, report)
    method = infer_method(report_path, report)
    model = str(report.get("model", "unknown"))
    prediction_path = resolve_prediction_file(report_path, report)
    rows = read_jsonl(prediction_path) if prediction_path else []

    completed = len(rows) if rows else int(report.get("completed", 0) or 0)
    total = int(report.get("total", completed) or completed)

    correct_values = [as_bool(row.get("correct")) for row in rows if "correct" in row]
    scored_values = [value for value in correct_values if value is not None]
    if scored_values:
        correct = sum(1 for value in scored_values if value)
    else:
        correct = int(report.get("correct", 0) or 0)

    denominator = len(scored_values) if scored_values else completed
    accuracy = correct / denominator if denominator else None

    times = [
        float(row["time"])
        for row in rows
        if isinstance(row.get("time"), (int, float)) and row["time"] >= 0
    ]
    if rows and task == "prontoqa":
        invalid = sum(1 for row in rows if row.get("pred") is None)
    elif rows and task == "game24":
        invalid = sum(
            1
            for row in rows
            if str(row.get("reason", "")).startswith("invalid_expression")
            or str(row.get("reason", "")) == "missing_expression"
        )
    else:
        invalid = report.get("invalid")
    api_errors = sum(1 for row in rows if row.get("api_error"))

    reasons = Counter()
    if rows:
        for row in rows:
            if row.get("reason"):
                reasons[str(row["reason"])] += 1
            elif as_bool(row.get("correct")) is True:
                reasons["ok"] += 1
            elif task == "prontoqa":
                reasons["incorrect_or_invalid"] += 1
    else:
        reasons.update({str(k): int(v) for k, v in dict(report.get("error_counts", {})).items()})

    summary = {
        "task": task,
        "model": model,
        "method": method,
        "report_file": str(report_path),
        "prediction_file": str(prediction_path) if prediction_path else "",
        "total": total,
        "completed": completed,
        "scored": len(scored_values) if scored_values else completed,
        "correct": correct,
        "accuracy": accuracy,
        "avg_time": mean(times),
        "median_time": median(times),
        "invalid": invalid,
        "api_errors": api_errors,
    }

    group_rows = summarize_groups(rows, summary)
    error_rows = [
        {
            "task": task,
            "model": model,
            "method": method,
            "reason": reason,
            "count": count,
            "rate": count / completed if completed else None,
            "report_file": str(report_path),
        }
        for reason, count in reasons.most_common()
    ]

    return summary, group_rows, error_rows


def summarize_groups(rows: list[dict[str, Any]], summary: dict[str, Any]) -> list[dict[str, Any]]:
    group_rows: list[dict[str, Any]] = []
    for group_key in ("difficulty", "category", "solved_rate"):
        grouped: dict[str, list[bool]] = defaultdict(list)
        for row in rows:
            if group_key not in row:
                continue
            correct = as_bool(row.get("correct"))
            if correct is not None:
                grouped[str(row[group_key])].append(correct)

        for group_name, values in sorted(grouped.items()):
            correct_count = sum(1 for value in values if value)
            group_rows.append(
                {
                    "task": summary["task"],
                    "model": summary["model"],
                    "method": summary["method"],
                    "group_type": group_key,
                    "group": group_name,
                    "total": len(values),
                    "correct": correct_count,
                    "accuracy": correct_count / len(values) if values else None,
                    "prediction_file": summary["prediction_file"],
                }
            )
    return group_rows


def find_report_files(outputs_dir: Path) -> list[Path]:
    return sorted(
        path
        for path in outputs_dir.glob("*_report.json")
        if path.name.lower() != "combined_report.json"
        and path.name.lower() != "combined_cot_report.json"
    )


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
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


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def make_table(rows: list[dict[str, Any]]) -> str:
    headers = [
        "Task",
        "Model",
        "Method",
        "Completed",
        "Correct",
        "Accuracy",
        "Avg time",
        "Med time",
        "Invalid",
        "API errors",
    ]
    body = [
        [
            row["task"],
            row["model"],
            row["method"],
            f"{row['completed']}/{row['total']}",
            str(row["correct"]),
            pct(row["accuracy"]),
            seconds(row["avg_time"]),
            seconds(row["median_time"]),
            number(row["invalid"]),
            number(row["api_errors"]),
        ]
        for row in rows
    ]

    widths = [
        max(len(str(item)) for item in [header, *[line[index] for line in body]])
        for index, header in enumerate(headers)
    ]
    separator = "-+-".join("-" * width for width in widths)
    lines = [
        " | ".join(header.ljust(widths[index]) for index, header in enumerate(headers)),
        separator,
    ]
    for line in body:
        lines.append(" | ".join(str(item).ljust(widths[index]) for index, item in enumerate(line)))
    return "\n".join(lines)


def print_best(rows: list[dict[str, Any]]) -> None:
    print("\nBest result by task")
    print("-------------------")
    for task in sorted({row["task"] for row in rows}):
        candidates = [row for row in rows if row["task"] == task and row["accuracy"] is not None]
        if not candidates:
            print(f"{task}: no scored results")
            continue
        best = max(candidates, key=lambda row: row["accuracy"])
        print(
            f"{task}: {best['model']} / {best['method']} - "
            f"{best['correct']}/{best['scored']} ({pct(best['accuracy'])})"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark GPT-5.4 nano output folders from report JSON and prediction JSONL files."
    )
    parser.add_argument(
        "--outputs-dir",
        type=Path,
        default=DEFAULT_OUTPUTS_DIR,
        help=f"Folder that contains *_report.json and *_predictions.jsonl. Default: {DEFAULT_OUTPUTS_DIR}",
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=DEFAULT_REPORT_DIR,
        help=f"Folder for benchmark CSV/JSON files. Default: {DEFAULT_REPORT_DIR}",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Only print benchmark table; do not write CSV/JSON files.",
    )
    args = parser.parse_args()

    if not args.outputs_dir.exists():
        raise FileNotFoundError(f"Outputs folder not found: {args.outputs_dir}")

    report_files = find_report_files(args.outputs_dir)
    if not report_files:
        raise FileNotFoundError(f"No *_report.json files found in: {args.outputs_dir}")

    summaries: list[dict[str, Any]] = []
    group_rows: list[dict[str, Any]] = []
    error_rows: list[dict[str, Any]] = []
    for report_path in report_files:
        summary, groups, errors = summarize_report(report_path)
        summaries.append(summary)
        group_rows.extend(groups)
        error_rows.extend(errors)

    summaries.sort(key=lambda row: (row["task"], row["model"], row["method"]))

    print(f"Found report files: {len(report_files)}")
    print()
    print(make_table(summaries))
    print_best(summaries)

    if args.no_save:
        return

    write_csv(args.report_dir / "benchmark_summary.csv", summaries)
    write_csv(args.report_dir / "benchmark_group_breakdown.csv", group_rows)
    write_csv(args.report_dir / "benchmark_error_breakdown.csv", error_rows)
    write_json(
        args.report_dir / "benchmark_summary.json",
        {
            "outputs_dir": str(args.outputs_dir),
            "num_reports": len(report_files),
            "summaries": summaries,
            "groups": group_rows,
            "errors": error_rows,
        },
    )
    print()
    print(f"Saved: {args.report_dir / 'benchmark_summary.csv'}")
    print(f"Saved: {args.report_dir / 'benchmark_group_breakdown.csv'}")
    print(f"Saved: {args.report_dir / 'benchmark_error_breakdown.csv'}")
    print(f"Saved: {args.report_dir / 'benchmark_summary.json'}")


if __name__ == "__main__":
    main()
