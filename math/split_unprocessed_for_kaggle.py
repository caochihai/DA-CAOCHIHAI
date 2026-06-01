import argparse
import json
from pathlib import Path


DEFAULT_DATASET = r"D:\math\full_dpo_backup_resume_20260526_004532\dapo_math_cleaned.json"
DEFAULT_STATE = r"D:\math\full_dpo_backup_resume_20260526_004532\output\dpo_vllm_async_engine_grpo\state.json"
DEFAULT_OUTPUT_DIR = r"D:\math\kaggle_unprocessed_shards"


def get_sample_id(item, fallback_index):
    if item.get("id_index") is not None:
        return str(item["id_index"])
    extra = item.get("extra_info") or {}
    if isinstance(extra, dict) and extra.get("index") is not None:
        return str(extra["index"])
    return str(fallback_index)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Split unprocessed DPO samples into shards for Kaggle workers."
    )
    parser.add_argument("--dataset", default=DEFAULT_DATASET, help="Path to dapo_math_cleaned.json")
    parser.add_argument("--state", default=DEFAULT_STATE, help="Path to state.json from previous run")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR, help="Directory to write shard JSON files")
    parser.add_argument("--num-shards", type=int, default=5, help="Number of Kaggle shard files")
    return parser.parse_args()


def main():
    args = parse_args()
    dataset_path = Path(args.dataset)
    state_path = Path(args.state)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")
    if not state_path.exists():
        raise FileNotFoundError(f"State not found: {state_path}")

    with dataset_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    with state_path.open("r", encoding="utf-8") as f:
        state = json.load(f)

    done = set((state.get("done") or {}).keys())
    unprocessed = []
    processed_count = 0

    for idx, item in enumerate(data):
        sample_id = get_sample_id(item, idx)
        if sample_id in done:
            processed_count += 1
            continue
        unprocessed.append(item)

    shard_count = args.num_shards
    shard_sizes = [len(unprocessed) // shard_count] * shard_count
    for i in range(len(unprocessed) % shard_count):
        shard_sizes[i] += 1

    manifest = {
        "dataset": str(dataset_path),
        "state": str(state_path),
        "total_samples": len(data),
        "state_done_count": len(done),
        "matched_processed_count": processed_count,
        "unprocessed_count": len(unprocessed),
        "num_shards": shard_count,
        "shards": [],
    }

    start = 0
    for shard_idx, size in enumerate(shard_sizes, start=1):
        shard_rows = unprocessed[start : start + size]
        start += size

        shard_path = output_dir / f"dapo_unprocessed_shard_{shard_idx:02d}_of_{shard_count:02d}.json"
        with shard_path.open("w", encoding="utf-8") as f:
            json.dump(shard_rows, f, ensure_ascii=False, indent=2)

        manifest["shards"].append(
            {
                "shard_index": shard_idx,
                "num_samples": len(shard_rows),
                "file": str(shard_path),
            }
        )

    manifest_path = output_dir / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print("Dataset:", dataset_path)
    print("State:", state_path)
    print("Output dir:", output_dir)
    print("Total samples:", len(data))
    print("Done in state:", len(done))
    print("Matched processed:", processed_count)
    print("Unprocessed:", len(unprocessed))
    print("Manifest:", manifest_path)
    print()
    for shard in manifest["shards"]:
        print(f"Shard {shard['shard_index']:02d}: {shard['num_samples']} samples -> {shard['file']}")


if __name__ == "__main__":
    main()
