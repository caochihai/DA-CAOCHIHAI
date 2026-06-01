from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


PIPELINE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PIPELINE_DIR.parent
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "pipeline_outputs"
DEFAULT_REPORT_DIR = PIPELINE_DIR / "benchmark_reports"


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def infer_dataset(path: Path) -> str:
    text = str(path).lower()
    if "game24" in text:
        return "game24"
    if "prontoqa" in text or "pronto" in text:
        return "prontoqa"
    return "unknown"


def infer_model(path: Path, output_root: Path) -> str:
    try:
        relative = path.relative_to(output_root)
    except ValueError:
        return "unknown"
    return relative.parts[0] if relative.parts else "unknown"


def infer_method(path: Path) -> str:
    name = path.stem.lower()
    parent = path.parent.name.lower()

    if "baseline" in name:
        return "baseline"
    if "tot" in name:
        return "tot"
    if "cot" in name:
        return "cot"

    if "baseline" in parent:
        return "baseline"
    if "tot" in parent:
        return "tot"
    if "cot" in parent:
        return "cot"
    return "unknown"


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


def correctness(row: dict[str, Any], dataset: str) -> bool | None:
    if dataset == "prontoqa":
        return as_bool(row.get("final_correct", row.get("is_correct", row.get("correct"))))
    return as_bool(row.get("is_correct", row.get("final_correct", row.get("correct"))))


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def median(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def pct(value: float | None) -> str:
    return "-" if value is None else f"{value * 100:.2f}%"


def seconds(value: float | None) -> str:
    return "-" if value is None else f"{value:.2f}s"


def compact_status(status_counts: dict[str, int]) -> str:
    if not status_counts:
        return "-"
    return ", ".join(f"{key}:{value}" for key, value in sorted(status_counts.items()))


def find_result_files(output_root: Path) -> list[Path]:
    return sorted(
        path
        for path in output_root.rglob("*.json")
        if path.is_file()
        and "_summary" not in path.parts
        and "_benchmark" not in path.parts
        and "results" in path.name.lower()
    )


def summarize_file(path: Path, output_root: Path) -> dict[str, Any]:
    data = load_json(path)
    if not isinstance(data, list):
        raise ValueError(f"Result file is not a JSON list: {path}")

    dataset = infer_dataset(path)
    rows = [row for row in data if isinstance(row, dict)]
    correct_values = [correctness(row, dataset) for row in rows]
    scored_values = [value for value in correct_values if value is not None]
    correct_count = sum(1 for value in scored_values if value)

    times = [
        float(row["time"])
        for row in rows
        if isinstance(row.get("time"), (int, float)) and row["time"] >= 0
    ]
    proof_scores = [
        float(row["proof_accuracy"])
        for row in rows
        if isinstance(row.get("proof_accuracy"), (int, float))
    ]
    answer_tags = [
        1.0 if row.get("has_answer_tag") else 0.0
        for row in rows
        if "has_answer_tag" in row
    ]
    truncated = [
        1.0 if row.get("truncated") else 0.0
        for row in rows
        if "truncated" in row
    ]
    status_counts = Counter(str(row.get("status", "missing")) for row in rows)

    return {
        "dataset": dataset,
        "model": infer_model(path, output_root),
        "method": infer_method(path),
        "file": str(path),
        "total": len(data),
        "scored": len(scored_values),
        "correct": correct_count,
        "accuracy": correct_count / len(scored_values) if scored_values else None,
        "avg_time": mean(times),
        "median_time": median(times),
        "avg_proof_accuracy": mean(proof_scores),
        "answer_tag_rate": mean(answer_tags),
        "truncated_rate": mean(truncated),
        "status": dict(status_counts),
    }


def summarize_groups(path: Path, output_root: Path) -> list[dict[str, Any]]:
    data = load_json(path)
    if not isinstance(data, list):
        return []

    dataset = infer_dataset(path)
    model = infer_model(path, output_root)
    method = infer_method(path)
    group_rows: list[dict[str, Any]] = []

    for group_key in ("category", "difficulty", "Difficulty", "num_hops"):
        grouped: dict[str, list[bool]] = defaultdict(list)
        for row in data:
            if not isinstance(row, dict) or group_key not in row:
                continue
            value = correctness(row, dataset)
            if value is not None:
                grouped[str(row[group_key])].append(value)

        for group_name, values in sorted(grouped.items()):
            correct_count = sum(1 for value in values if value)
            group_rows.append(
                {
                    "dataset": dataset,
                    "model": model,
                    "method": method,
                    "group_type": group_key,
                    "group": group_name,
                    "total": len(values),
                    "correct": correct_count,
                    "accuracy": correct_count / len(values) if values else None,
                    "file": str(path),
                }
            )

    return group_rows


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
        "Dataset",
        "Model",
        "Method",
        "Scored",
        "Correct",
        "Accuracy",
        "Avg time",
        "Med time",
        "Proof acc",
        "Answer tag",
        "Truncated",
    ]
    body = []
    for row in rows:
        body.append(
            [
                row["dataset"],
                row["model"],
                row["method"],
                f"{row['scored']}/{row['total']}",
                str(row["correct"]),
                pct(row["accuracy"]),
                seconds(row["avg_time"]),
                seconds(row["median_time"]),
                pct(row["avg_proof_accuracy"]),
                pct(row["answer_tag_rate"]),
                pct(row["truncated_rate"]),
            ]
        )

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


def print_best_by_dataset(rows: list[dict[str, Any]]) -> None:
    print("\nBest result by dataset")
    print("----------------------")
    for dataset in sorted({row["dataset"] for row in rows}):
        candidates = [row for row in rows if row["dataset"] == dataset and row["accuracy"] is not None]
        if not candidates:
            print(f"{dataset}: no scored results")
            continue
        best = max(candidates, key=lambda row: row["accuracy"])
        print(
            f"{dataset}: {best['model']} / {best['method']} - "
            f"{best['correct']}/{best['scored']} ({pct(best['accuracy'])})"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute benchmark metrics for every result file under pipeline_outputs."
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help=f"Folder that contains pipeline result JSON files. Default: {DEFAULT_OUTPUT_ROOT}",
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=DEFAULT_REPORT_DIR,
        help=f"Folder for benchmark CSV/JSON reports. Default: {DEFAULT_REPORT_DIR}",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Only print the benchmark table; do not write CSV/JSON files.",
    )
    args = parser.parse_args()

    if not args.output_root.exists():
        raise FileNotFoundError(f"Output folder not found: {args.output_root}")

    result_files = find_result_files(args.output_root)
    if not result_files:
        raise FileNotFoundError(f"No result JSON files found in: {args.output_root}")

    summaries = [summarize_file(path, args.output_root) for path in result_files]
    group_rows: list[dict[str, Any]] = []
    for path in result_files:
        group_rows.extend(summarize_groups(path, args.output_root))

    summaries.sort(key=lambda row: (row["dataset"], row["model"], row["method"]))

    print(f"Found result files: {len(result_files)}")
    print()
    print(make_table(summaries))
    print_best_by_dataset(summaries)

    if args.no_save:
        return

    args.report_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.report_dir / "benchmark_summary.csv", summaries)
    write_csv(args.report_dir / "benchmark_group_breakdown.csv", group_rows)
    write_json(
        args.report_dir / "benchmark_summary.json",
        {
            "output_root": str(args.output_root),
            "num_files": len(result_files),
            "summaries": summaries,
            "groups": group_rows,
        },
    )
    print()
    print(f"Saved: {args.report_dir / 'benchmark_summary.csv'}")
    print(f"Saved: {args.report_dir / 'benchmark_group_breakdown.csv'}")
    print(f"Saved: {args.report_dir / 'benchmark_summary.json'}")


if __name__ == "__main__":
    main()
