import json, os
from datetime import datetime
from common.config import RESULTS_DIR, MODEL_NAME, COST_INPUT_PER_M, COST_OUTPUT_PER_M

def save_results(dataset_name: str, records: list) -> str:
    path = os.path.join(RESULTS_DIR, f"{dataset_name}_results.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    return path

def generate_summary(all_results: dict) -> dict:
    summary = {
        "architecture": "Standard CoT (Baseline)",
        "model":        MODEL_NAME,
        "timestamp":    datetime.now().isoformat(),
        "datasets":     {}
    }

    for ds_name, records in all_results.items():
        n       = len(records)
        if n == 0: continue
        correct = sum(1 for r in records if r["eval"]["correct"])
        errors  = {}

        for r in records:
            et = r["eval"].get("error_type") or "correct"
            errors[et] = errors.get(et, 0) + 1

        avg_in  = sum(r["run"]["input_tokens"]  for r in records) / n
        avg_out = sum(r["run"]["output_tokens"] for r in records) / n
        avg_lat = sum(r["run"]["latency_ms"]    for r in records) / n

        summary["datasets"][ds_name] = {
            "n_samples":          n,
            "accuracy":           round(correct / n, 4),
            "correct_count":      correct,
            "error_distribution": errors,
            "avg_input_tokens":   round(avg_in,  1),
            "avg_output_tokens":  round(avg_out, 1),
            "avg_latency_ms":     round(avg_lat, 1),
            "estimated_cost_usd": round(
                (avg_in * COST_INPUT_PER_M + avg_out * COST_OUTPUT_PER_M) / 1_000_000 * n, 4
            )
        }

    path = os.path.join(RESULTS_DIR, "summary_report.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    _print_console_report(summary)
    return summary

def _print_console_report(summary: dict):
    print("\n" + "=" * 60)
    print("TASK 1 — STANDARD CoT BASELINE REPORT")
    print("=" * 60)
    for ds, stats in summary["datasets"].items():
        print(f"\n📊 {ds.upper()}")
        print(f"  Accuracy : {stats['accuracy']*100:.1f}%  ({stats['correct_count']}/{stats['n_samples']})")
        print(f"  Errors   : {stats['error_distribution']}")
        print(f"  Tokens   : {stats['avg_input_tokens']:.0f} in / {stats['avg_output_tokens']:.0f} out")
        print(f"  Latency  : {stats['avg_latency_ms']:.0f} ms/sample")
        print(f"  Est.Cost : ${stats['estimated_cost_usd']:.4f}")
    print("=" * 60)
