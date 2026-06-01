# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.16.0
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Visualize DAPO Math Dataset
#
# Notebook này đọc file `dapo_math_cleaned.json`, sau đó trực quan hóa:
#
# - Số sample
# - Histogram số từ trong `prompt`
# - Phân tích cột `ground_truth`
# - Phân tích cột `style`
#
# Các biểu đồ và file CSV tóm tắt sẽ được lưu vào thư mục `dapo_math_visualizations`.

# %%
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

# %%
INPUT_PATH = Path("dapo_math_cleaned.json")
OUTPUT_DIR = Path("dapo_math_visualizations")
BINS = 40
TOP_N = 25

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# %%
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

# %% [markdown]
# ## Load Data

# %%
df = load_dataset(INPUT_PATH)
df.head()

# %%
sample_count = len(df)
sample_count

# %%
df.info()

# %% [markdown]
# ## Thống Kê Số Từ Trong Prompt

# %%
df["prompt_word_count"].describe().round(2)

# %%
fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(["Samples"], [sample_count], color="#2f6f73")
ax.set_title("Number of Samples")
ax.set_ylabel("Count")
ax.bar_label(ax.containers[0], fmt="%d", padding=4)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "sample_count.png", dpi=160)
plt.show()

# %%
fig, ax = plt.subplots(figsize=(10, 5))
ax.hist(df["prompt_word_count"], bins=BINS, color="#4c78a8", edgecolor="white")
ax.set_title("Histogram of Prompt Word Counts")
ax.set_xlabel("Words in prompt")
ax.set_ylabel("Number of samples")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "prompt_word_count_hist.png", dpi=160)
plt.show()

# %% [markdown]
# ## Phân Tích Ground Truth

# %%
ground_truth_counts = (
    df["ground_truth"].fillna("Missing").astype(str).value_counts().reset_index()
)
ground_truth_counts.columns = ["ground_truth", "count"]
ground_truth_counts.head(20)

# %%
counts = df["ground_truth"].fillna("Missing").astype(str).value_counts().head(TOP_N)
height = max(4, 0.35 * len(counts) + 1.5)

fig, ax = plt.subplots(figsize=(10, height))
counts.sort_values().plot(kind="barh", ax=ax, color="#8c564b")
ax.set_title(f"Top {min(TOP_N, len(counts))} Values in ground_truth")
ax.set_xlabel("Count")
ax.set_ylabel("ground_truth")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "ground_truth_top_values.png", dpi=160)
plt.show()

# %% [markdown]
# ## Phân Tích Style

# %%
style_counts = df["style"].fillna("Missing").astype(str).value_counts().reset_index()
style_counts.columns = ["style", "count"]
style_counts

# %%
counts = df["style"].fillna("Missing").astype(str).value_counts().head(TOP_N)
height = max(4, 0.35 * len(counts) + 1.5)

fig, ax = plt.subplots(figsize=(10, height))
counts.sort_values().plot(kind="barh", ax=ax, color="#8c564b")
ax.set_title(f"Top {min(TOP_N, len(counts))} Values in style")
ax.set_xlabel("Count")
ax.set_ylabel("style")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "style_top_values.png", dpi=160)
plt.show()

# %% [markdown]
# ## Tóm Tắt Các Cột

# %%
column_summary = pd.DataFrame(
    {
        "column": df.columns,
        "missing_count": [df[column].isna().sum() for column in df.columns],
        "unique_count": [df[column].nunique(dropna=True) for column in df.columns],
    }
)
column_summary

# %%
column_summary.to_csv(OUTPUT_DIR / "column_summary.csv", index=False, encoding="utf-8")
ground_truth_counts.to_csv(
    OUTPUT_DIR / "ground_truth_counts.csv", index=False, encoding="utf-8"
)
style_counts.to_csv(OUTPUT_DIR / "style_counts.csv", index=False, encoding="utf-8")

print(f"Saved charts and CSV files to: {OUTPUT_DIR.resolve()}")
