import argparse
import json
from pathlib import Path


DEFAULT_INPUT = r"D:\math\full_dpo_backup_resume_20260526_004532\output\dpo_vllm_async_engine_grpo\dpo_pairs.jsonl"
DEFAULT_OUTPUT = r"D:\math\full_dpo_backup_resume_20260526_004532\output\dpo_pairs_clean_max3.jsonl"
DEFAULT_MAX_PAIRS_PER_SAMPLE = 3


def parse_args():
    parser = argparse.ArgumentParser(description="Extract chosen/rejected DPO pairs.")
    parser.add_argument("--input", default=DEFAULT_INPUT, help="Path to dpo_pairs.jsonl")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="Path to output clean JSONL")
    parser.add_argument(
        "--max-pairs-per-sample",
        type=int,
        default=DEFAULT_MAX_PAIRS_PER_SAMPLE,
        help="Maximum DPO pairs to create from one source sample",
    )
    parser.add_argument("--preview", type=int, default=1, help="Number of examples to print")
    return parser.parse_args()


def collect_rejected_candidates(row):
    candidates = []

    primary = row.get("rejected_text")
    if primary:
        candidates.append(
            {
                "text": primary,
                "answer": row.get("rejected_answer"),
                "attempt": row.get("first_wrong_attempt", 1),
                "source": "rejected_text",
            }
        )

    # Future generated files can store extra wrong full-text completions here.
    for item in row.get("rejected_candidates") or []:
        if isinstance(item, str):
            candidates.append(
                {
                    "text": item,
                    "answer": None,
                    "attempt": None,
                    "source": "rejected_candidates",
                }
            )
        elif isinstance(item, dict) and item.get("text"):
            candidates.append(
                {
                    "text": item.get("text"),
                    "answer": item.get("answer"),
                    "attempt": item.get("attempt"),
                    "source": item.get("source", "rejected_candidates"),
                }
            )

    unique = []
    seen = set()
    for item in candidates:
        text = item["text"].strip()
        if not text or text in seen:
            continue
        seen.add(text)
        item["text"] = text
        unique.append(item)

    return unique


def main():
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    total = 0
    skipped = 0
    previews = []

    with input_path.open("r", encoding="utf-8") as fin, output_path.open("w", encoding="utf-8") as fout:
        for line_no, line in enumerate(fin, start=1):
            line = line.strip()
            if not line:
                continue

            row = json.loads(line)
            prompt = row.get("prompt")
            chosen = row.get("chosen_text")
            rejected_candidates = collect_rejected_candidates(row)

            if not prompt or not chosen or not rejected_candidates:
                skipped += 1
                continue

            for pair_idx, rejected in enumerate(
                rejected_candidates[: args.max_pairs_per_sample],
                start=1,
            ):
                pair = {
                    "id": row.get("id"),
                    "id_index": row.get("id_index"),
                    "data_source": row.get("data_source"),
                    "ability": row.get("ability"),
                    "ground_truth": row.get("ground_truth"),
                    "prompt": prompt,
                    "chosen": chosen,
                    "rejected": rejected["text"],
                    "chosen_answer": row.get("chosen_answer"),
                    "rejected_answer": rejected.get("answer"),
                    "chosen_attempt": row.get("chosen_attempt"),
                    "rejected_attempt": rejected.get("attempt"),
                    "rejected_source": rejected.get("source"),
                    "pair_index_for_sample": pair_idx,
                    "max_pairs_per_sample": args.max_pairs_per_sample,
                    "source_line": line_no,
                }

                fout.write(json.dumps(pair, ensure_ascii=False) + "\n")
                total += 1

                if len(previews) < args.preview:
                    previews.append(pair)

    print("Input:", input_path)
    print("Output:", output_path)
    print("Max pairs per sample:", args.max_pairs_per_sample)
    print("Extracted pairs:", total)
    print("Skipped rows:", skipped)

    for idx, pair in enumerate(previews, start=1):
        print(f"\nPreview #{idx}")
        print(json.dumps(pair, ensure_ascii=False, indent=2)[:3000])


if __name__ == "__main__":
    main()
