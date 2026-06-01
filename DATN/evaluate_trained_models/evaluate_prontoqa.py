import argparse
import json
from pathlib import Path

from common import (
    build_chat_prompt,
    generate_text_batch,
    load_model_and_tokenizer,
    normalize_label,
    read_hf_token,
)


DEFAULT_TEST_DATA_PATH = r"D:\DATN\dataset\data\prontoqa\prontoqa_full_benchmark.json"
DEFAULT_MODEL = "hai1710/Deepseek-Distill-7B-ProofWriter-sft"

SYSTEM_PROMPT = (
    "You are a logical reasoning assistant. Solve ProntoQA/ProofWriter-style tasks. "
    "Use the provided context and rules only. Reason step by step inside <thought> tags, "
    "then give only True, False, or Unknown inside <answer> tags."
)


def build_user_prompt(example: dict) -> str:
    return (
        "Context:\n"
        f"{example['context']}\n\n"
        "Question:\n"
        f"{example['query']}\n\n"
        "Decide whether the query is True, False, or Unknown. "
        "Show concise reasoning, then provide the final label."
    )


def load_prontoqa(path: str) -> list[dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("ProntoQA benchmark must be a JSON list.")
    return data


def main():
    parser = argparse.ArgumentParser(description="Evaluate ProofWriter-trained model on ProntoQA.")
    parser.add_argument("--data", default=DEFAULT_TEST_DATA_PATH, help="ProntoQA test/benchmark JSON file.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Merged HF model repo or local path.")
    parser.add_argument("--adapter", default=None, help="Optional LoRA adapter repo/path if --model is base model.")
    parser.add_argument("--output-dir", default=r"D:\DATN\evaluate_trained_models\outputs\prontoqa_test")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--no-4bit", action="store_true")
    args = parser.parse_args()

    token = read_hf_token()
    model, tokenizer = load_model_and_tokenizer(
        args.model,
        adapter_name=args.adapter,
        load_in_4bit=not args.no_4bit,
        token=token,
    )

    examples = load_prontoqa(args.data)
    if args.limit:
        examples = examples[: args.limit]

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pred_path = output_dir / "predictions.jsonl"
    report_path = output_dir / "report.json"

    total = 0
    correct = 0
    invalid = 0

    with pred_path.open("w", encoding="utf-8") as f:
        for start in range(0, len(examples), args.batch_size):
            batch = examples[start : start + args.batch_size]
            prompts = [
                build_chat_prompt(tokenizer, SYSTEM_PROMPT, build_user_prompt(example))
                for example in batch
            ]
            prediction_texts = generate_text_batch(
                model,
                tokenizer,
                prompts,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
            )

            for offset, (example, prediction_text) in enumerate(zip(batch, prediction_texts)):
                idx = start + offset
                pred_label = normalize_label(prediction_text)
                gold_label = normalize_label(str(example.get("answer", "")))
                is_correct = pred_label == gold_label and pred_label is not None

                total += 1
                correct += int(is_correct)
                invalid += int(pred_label is None)

                record = {
                    "idx": idx,
                    "id": example.get("id"),
                    "category": example.get("category"),
                    "gold": gold_label,
                    "pred": pred_label,
                    "correct": is_correct,
                    "prediction_text": prediction_text,
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

            print(f"[ProntoQA] {min(start + args.batch_size, len(examples))}/{len(examples)} | acc={correct / total:.4f}")

    report = {
        "task": "prontoqa",
        "split": "test_benchmark",
        "data": args.data,
        "model": args.model,
        "adapter": args.adapter,
        "total": total,
        "correct": correct,
        "invalid": invalid,
        "accuracy": correct / total if total else 0.0,
        "prediction_file": str(pred_path),
    }
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
