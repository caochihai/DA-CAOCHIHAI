import argparse
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def extract_prompt_text(prompt):
    if isinstance(prompt, list):
        return "\n".join(
            str(message.get("content", ""))
            for message in prompt
            if isinstance(message, dict)
        )
    if isinstance(prompt, str):
        return prompt
    return ""


def count_words(text):
    return len(re.findall(r"\b\S+\b", str(text)))


def load_dataset(path):
    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)

    rows = []
    for item in data:
        reward_model = item.get("reward_model") or {}
        rows.append(
            {
                "data_source": item.get("data_source"),
                "ability": item.get("ability"),
                "id_index": item.get("id_index"),
                "prompt_text": extract_prompt_text(item.get("prompt")),
                "ground_truth": reward_model.get("ground_truth"),
                "style": reward_model.get("style"),
            }
        )

    df = pd.DataFrame(rows)
    df["prompt_word_count"] = df["prompt_text"].apply(count_words)
    return df


def save_sample_count_plot(df, output_dir):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(["Samples"], [len(df)], color="#2f6f73")
    ax.set_title("Number of Samples")
    ax.set_ylabel("Count")
    ax.bar_label(ax.containers[0], fmt="%d", padding=4)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(output_dir / "sample_count.png", dpi=160)
    plt.close(fig)


def save_prompt_word_histogram(df, output_dir, bins):
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(df["prompt_word_count"], bins=bins, color="#4c78a8", edgecolor="white")
    ax.set_title("Histogram of Prompt Word Counts")
    ax.set_xlabel("Words in prompt")
    ax.set_ylabel("Number of samples")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(output_dir / "prompt_word_count_hist.png", dpi=160)
    plt.close(fig)


def save_top_value_plot(df, column, output_dir, top_n):
    counts = df[column].fillna("Missing").astype(str).value_counts().head(top_n)
    height = max(4, 0.35 * len(counts) + 1.5)

    fig, ax = plt.subplots(figsize=(10, height))
    counts.sort_values().plot(kind="barh", ax=ax, color="#8c564b")
    ax.set_title(f"Top {min(top_n, len(counts))} Values in {column}")
    ax.set_xlabel("Count")
    ax.set_ylabel(column)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(output_dir / f"{column}_top_values.png", dpi=160)
    plt.close(fig)


def save_column_summary(df, output_dir):
    summary = pd.DataFrame(
        {
            "column": df.columns,
            "missing_count": [df[column].isna().sum() for column in df.columns],
            "unique_count": [df[column].nunique(dropna=True) for column in df.columns],
        }
    )
    summary.to_csv(output_dir / "column_summary.csv", index=False, encoding="utf-8")

    ground_truth_counts = (
        df["ground_truth"].fillna("Missing").astype(str).value_counts().reset_index()
    )
    ground_truth_counts.columns = ["ground_truth", "count"]
    ground_truth_counts.to_csv(
        output_dir / "ground_truth_counts.csv", index=False, encoding="utf-8"
    )

    style_counts = df["style"].fillna("Missing").astype(str).value_counts().reset_index()
    style_counts.columns = ["style", "count"]
    style_counts.to_csv(output_dir / "style_counts.csv", index=False, encoding="utf-8")


def print_summary(df, output_dir):
    print(f"Samples: {len(df):,}")
    print("\nPrompt word count:")
    print(df["prompt_word_count"].describe().round(2).to_string())

    print("\nColumn summary:")
    for column in ["ground_truth", "style"]:
        print(
            f"- {column}: "
            f"{df[column].nunique(dropna=True):,} unique, "
            f"{df[column].isna().sum():,} missing"
        )

    print("\nTop styles:")
    print(df["style"].fillna("Missing").astype(str).value_counts().head(10).to_string())

    print("\nTop ground_truth values:")
    print(
        df["ground_truth"].fillna("Missing").astype(str).value_counts().head(20).to_string()
    )

    print(f"\nSaved charts and CSV files to: {output_dir.resolve()}")


def main():
    parser = argparse.ArgumentParser(
        description="Visualize and summarize dapo_math_cleaned.json"
    )
    parser.add_argument(
        "--input",
        default="dapo_math_cleaned.json",
        help="Path to the JSON file.",
    )
    parser.add_argument(
        "--output-dir",
        default="dapo_math_visualizations",
        help="Directory for charts and summary CSV files.",
    )
    parser.add_argument("--bins", type=int, default=40, help="Histogram bin count.")
    parser.add_argument(
        "--top-n",
        type=int,
        default=25,
        help="Number of top values to show for ground_truth and style.",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_dataset(input_path)
    save_sample_count_plot(df, output_dir)
    save_prompt_word_histogram(df, output_dir, args.bins)
    save_top_value_plot(df, "ground_truth", output_dir, args.top_n)
    save_top_value_plot(df, "style", output_dir, args.top_n)
    save_column_summary(df, output_dir)
    print_summary(df, output_dir)


if __name__ == "__main__":
    main()
