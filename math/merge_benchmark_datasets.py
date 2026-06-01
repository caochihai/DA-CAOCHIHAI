import json
from pathlib import Path

from datasets import load_dataset


OUTPUT_FILE = Path("merged_math_benchmarks.json")


def first_present(row, keys):
    for key in keys:
        value = row.get(key)
        if value is not None and str(value).strip():
            return str(value)
    return ""


def add_common_fields(rows, benchmark, dataset_id, split, domain):
    normalized = []
    for idx, row in enumerate(rows):
        problem = first_present(row, ("question", "problem", "prompt", "input"))
        answer = first_present(row, ("answer", "final_answer", "target"))
        solution = first_present(row, ("solution", "rationale"))

        if not problem:
            continue

        normalized.append(
            {
                "global_id": f"{benchmark}:{idx}",
                "benchmark": benchmark,
                "dataset_id": dataset_id,
                "split": split,
                "domain": domain,
                "source_index": row.get("id", row.get("unique_id", idx)),
                "problem": problem,
                "answer": answer,
                "solution": solution,
                "metadata": {
                    "subject": row.get("subject"),
                    "level": row.get("level"),
                },
            }
        )
    return normalized


def load_gsm8k():
    dataset_id = "openai/gsm8k"
    split = "test"
    ds = load_dataset(dataset_id, "main", split=split)
    return add_common_fields(
        [dict(row) for row in ds],
        benchmark="gsm8k_test",
        dataset_id=dataset_id,
        split=split,
        domain="grade-school math word problems",
    )


def load_math500():
    dataset_id = "HuggingFaceH4/MATH-500"
    split = "test"
    ds = load_dataset(dataset_id, split=split)
    return add_common_fields(
        [dict(row) for row in ds],
        benchmark="math500",
        dataset_id=dataset_id,
        split=split,
        domain="high-school competition math",
    )


def load_amc23():
    dataset_id = "math-ai/amc23"
    split = "test"
    ds = load_dataset(dataset_id, split=split)
    return add_common_fields(
        [dict(row) for row in ds],
        benchmark="amc23",
        dataset_id=dataset_id,
        split=split,
        domain="AMC 2023 competition math",
    )


def main():
    all_rows = []

    for loader in (load_gsm8k, load_math500, load_amc23):
        rows = loader()
        all_rows.extend(rows)
        print(f"Loaded {rows[0]['benchmark'] if rows else loader.__name__}: {len(rows)}")

    output = {
        "summary": {
            "total_samples": len(all_rows),
            "benchmarks": {
                "gsm8k_test": sum(row["benchmark"] == "gsm8k_test" for row in all_rows),
                "math500": sum(row["benchmark"] == "math500" for row in all_rows),
                "amc23": sum(row["benchmark"] == "amc23" for row in all_rows),
            },
            "sources": [
                "https://huggingface.co/datasets/openai/gsm8k",
                "https://huggingface.co/datasets/HuggingFaceH4/MATH-500",
                "https://huggingface.co/datasets/math-ai/amc23",
            ],
        },
        "data": all_rows,
    }

    with OUTPUT_FILE.open("w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print("Saved:", OUTPUT_FILE.resolve())
    print("Total samples:", len(all_rows))


if __name__ == "__main__":
    main()
