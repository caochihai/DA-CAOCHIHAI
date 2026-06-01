# %% [markdown]
# # Phan tich bo du lieu ProntoQA
#
# Notebook nay phan tich file benchmark hop nhat:
#
# `D:\DATN\dataset\data\prontoqa\prontoqa_full_benchmark.json`
#
# Muc tieu:
#
# - Mo ta schema va kich thuoc bo du lieu
# - Phan tich phan bo category va label
# - Do do dai context/query/chain-of-thought
# - Uoc luong do kho theo so hop trong `id`
# - Kiem tra duplicate va tinh day du cua cac truong
# - Xuat bang thong ke, bieu do va report Markdown

# %%
import json
import re
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

try:
    from IPython.display import display
except Exception:
    def display(value):
        print(value)


ROOT = Path(r"D:\DATN")
DATA_PATH = ROOT / "dataset" / "data" / "prontoqa" / "prontoqa_full_benchmark.json"
OUT_DIR = ROOT / "analysis" / "prontoqa_dataset_analysis"

OUT_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (10, 5)
plt.rcParams["font.size"] = 11

print("Data:", DATA_PATH)
print("Output:", OUT_DIR)

# %% [markdown]
# ## 1. Load du lieu

# %%
def load_json(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("Expected a JSON list of examples.")
    return data


raw_data = load_json(DATA_PATH)
print(f"Total examples: {len(raw_data):,}")
raw_data[0]

# %% [markdown]
# ## 2. Trich xuat dac trung

# %%
def normalize_answer(value) -> str:
    text = str(value or "").strip().lower()
    if text in {"true", "yes", "entailed"}:
        return "True"
    if text in {"false", "no", "contradiction"}:
        return "False"
    if text in {"unknown", "uncertain", "undetermined"}:
        return "Unknown"
    return str(value or "Missing").strip() or "Missing"


def split_sentences(text: str) -> list[str]:
    text = str(text or "").strip()
    if not text:
        return []
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [p.strip() for p in parts if p.strip()]


def split_cot_steps(text: str) -> list[str]:
    text = str(text or "").strip()
    if not text:
        return []
    if "\n" in text:
        return [line.strip() for line in text.splitlines() if line.strip()]
    return split_sentences(text)


def extract_hop_info(example_id: str) -> dict:
    example_id = str(example_id or "")
    hop_match = re.search(r"(\d+)hop", example_id)
    testhop_match = re.search(r"(\d+)testhops?", example_id)
    return {
        "hop": int(hop_match.group(1)) if hop_match else None,
        "test_hops": int(testhop_match.group(1)) if testhop_match else None,
        "is_noadj": "noadj" in example_id.lower(),
        "is_random": "random" in example_id.lower(),
    }


def count_rule_like_sentences(sentences: list[str]) -> int:
    rule_patterns = [
        r"\bevery\b",
        r"\beach\b",
        r"\ball\b",
        r"\bare\b",
        r"\bis a\b",
        r"\bis an\b",
    ]
    count = 0
    for sent in sentences:
        low = sent.lower()
        if any(re.search(pattern, low) for pattern in rule_patterns):
            count += 1
    return count


def word_count(text: str) -> int:
    return len(re.findall(r"\b\w+\b", str(text or "")))


rows = []
for i, item in enumerate(raw_data):
    context = item.get("context", "")
    query = item.get("query", "")
    cot = item.get("chain_of_thought", "")
    answer = normalize_answer(item.get("answer"))
    context_sentences = split_sentences(context)
    cot_steps = split_cot_steps(cot)
    hop_info = extract_hop_info(item.get("id"))

    row = {
        "idx": i,
        "id": item.get("id"),
        "category": item.get("category", "missing"),
        "answer": answer,
        "context": context,
        "query": query,
        "chain_of_thought": cot,
        "context_chars": len(str(context)),
        "query_chars": len(str(query)),
        "cot_chars": len(str(cot)),
        "context_words": word_count(context),
        "query_words": word_count(query),
        "cot_words": word_count(cot),
        "context_sentences": len(context_sentences),
        "cot_steps": len(cot_steps),
        "rule_like_sentences": count_rule_like_sentences(context_sentences),
        "has_context": bool(str(context).strip()),
        "has_query": bool(str(query).strip()),
        "has_cot": bool(str(cot).strip()),
        "has_answer": answer != "Missing",
        **hop_info,
    }
    rows.append(row)


df = pd.DataFrame(rows)
df.head()

# %% [markdown]
# ## 3. Thong ke tong quan

# %%
def describe_numeric(columns: list[str]) -> pd.DataFrame:
    existing = [col for col in columns if col in df.columns]
    return df[existing].describe().T.round(2)


basic_summary = {
    "total_examples": int(len(df)),
    "unique_ids": int(df["id"].nunique()),
    "duplicate_ids": int(df["id"].duplicated().sum()),
    "unique_contexts": int(df["context"].nunique()),
    "unique_queries": int(df["query"].nunique()),
    "missing_context": int((~df["has_context"]).sum()),
    "missing_query": int((~df["has_query"]).sum()),
    "missing_cot": int((~df["has_cot"]).sum()),
    "missing_answer": int((~df["has_answer"]).sum()),
}

print(json.dumps(basic_summary, indent=2, ensure_ascii=False))

numeric_summary = describe_numeric(
    [
        "context_chars",
        "query_chars",
        "cot_chars",
        "context_words",
        "query_words",
        "cot_words",
        "context_sentences",
        "cot_steps",
        "rule_like_sentences",
        "hop",
        "test_hops",
    ]
)
numeric_summary

# %% [markdown]
# ## 4. Phan bo category va label

# %%
category_counts = df["category"].value_counts().rename_axis("category").reset_index(name="count")
category_counts["percent"] = (category_counts["count"] / len(df) * 100).round(2)

answer_counts = df["answer"].value_counts().rename_axis("answer").reset_index(name="count")
answer_counts["percent"] = (answer_counts["count"] / len(df) * 100).round(2)

display(category_counts)
display(answer_counts)

# %%
plt.figure(figsize=(9, 5))
ax = sns.countplot(data=df, x="category", order=category_counts["category"])
plt.title("ProntoQA - phan bo category")
plt.xlabel("Category")
plt.ylabel("So mau")
for patch in ax.patches:
    ax.annotate(
        str(int(patch.get_height())),
        (patch.get_x() + patch.get_width() / 2, patch.get_height()),
        ha="center",
        va="bottom",
    )
plt.tight_layout()
plt.savefig(OUT_DIR / "category_distribution.png", dpi=220)
plt.show()

# %%
plt.figure(figsize=(8, 5))
ax = sns.countplot(data=df, x="answer", order=answer_counts["answer"])
plt.title("ProntoQA - phan bo nhan")
plt.xlabel("Answer")
plt.ylabel("So mau")
for patch in ax.patches:
    ax.annotate(
        str(int(patch.get_height())),
        (patch.get_x() + patch.get_width() / 2, patch.get_height()),
        ha="center",
        va="bottom",
    )
plt.tight_layout()
plt.savefig(OUT_DIR / "answer_distribution.png", dpi=220)
plt.show()

# %%
plt.figure(figsize=(10, 5))
sns.countplot(data=df, x="category", hue="answer")
plt.title("ProntoQA - label theo category")
plt.xlabel("Category")
plt.ylabel("So mau")
plt.tight_layout()
plt.savefig(OUT_DIR / "answer_by_category.png", dpi=220)
plt.show()

# %% [markdown]
# ## 5. Phan tich do dai va do phuc tap suy luan

# %%
length_cols = ["context_words", "query_words", "cot_words", "context_sentences", "cot_steps", "rule_like_sentences"]
describe_numeric(length_cols)

# %%
for col, title in [
    ("context_words", "Phan bo do dai context"),
    ("cot_words", "Phan bo do dai chain-of-thought"),
    ("context_sentences", "So cau trong context"),
    ("cot_steps", "So buoc suy luan tham chieu"),
    ("rule_like_sentences", "So cau co dang rule/fact"),
]:
    plt.figure(figsize=(10, 5))
    sns.histplot(data=df, x=col, bins=30, kde=True)
    plt.title(title)
    plt.xlabel(col)
    plt.ylabel("Tan suat")
    plt.tight_layout()
    plt.savefig(OUT_DIR / f"{col}_hist.png", dpi=220)
    plt.show()

# %%
plt.figure(figsize=(10, 5))
sns.boxplot(data=df, x="answer", y="cot_steps")
plt.title("So buoc suy luan tham chieu theo label")
plt.xlabel("Answer")
plt.ylabel("CoT steps")
plt.tight_layout()
plt.savefig(OUT_DIR / "cot_steps_by_answer.png", dpi=220)
plt.show()

# %% [markdown]
# ## 6. Phan tich hop trong id
#
# Cac id cua ProntoQA thuong co dang `1hop_..._2testhops_...`. Ta trich xuat thong tin nay de uoc luong do kho.

# %%
hop_counts = df["hop"].fillna(-1).astype(int).value_counts().sort_index().rename_axis("hop").reset_index(name="count")
test_hop_counts = df["test_hops"].fillna(-1).astype(int).value_counts().sort_index().rename_axis("test_hops").reset_index(name="count")

display(hop_counts)
display(test_hop_counts)

# %%
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="hop")
plt.title("Phan bo so hop trong id")
plt.xlabel("Hop")
plt.ylabel("So mau")
plt.tight_layout()
plt.savefig(OUT_DIR / "hop_distribution.png", dpi=220)
plt.show()

# %%
hop_answer = pd.crosstab(df["hop"], df["answer"])
display(hop_answer)

plt.figure(figsize=(8, 5))
sns.heatmap(hop_answer, annot=True, fmt="d", cmap="Blues")
plt.title("Heatmap hop vs answer")
plt.xlabel("Answer")
plt.ylabel("Hop")
plt.tight_layout()
plt.savefig(OUT_DIR / "hop_answer_heatmap.png", dpi=220)
plt.show()

# %% [markdown]
# ## 7. Duplicate va chat luong truong du lieu

# %%
quality_table = pd.DataFrame(
    [
        {"field": "id", "missing": int(df["id"].isna().sum()), "unique": int(df["id"].nunique())},
        {"field": "category", "missing": int(df["category"].isna().sum()), "unique": int(df["category"].nunique())},
        {"field": "context", "missing": int((~df["has_context"]).sum()), "unique": int(df["context"].nunique())},
        {"field": "query", "missing": int((~df["has_query"]).sum()), "unique": int(df["query"].nunique())},
        {"field": "chain_of_thought", "missing": int((~df["has_cot"]).sum()), "unique": int(df["chain_of_thought"].nunique())},
        {"field": "answer", "missing": int((~df["has_answer"]).sum()), "unique": int(df["answer"].nunique())},
    ]
)
quality_table

# %%
duplicate_examples = df[df["id"].duplicated(keep=False)].sort_values("id")
print(f"Duplicate id rows: {len(duplicate_examples)}")
duplicate_examples[["id", "category", "answer", "query"]].head(10)

# %% [markdown]
# ## 8. Tu vung va thuc the xuat hien

# %%
def top_words(texts, n=30):
    stop = {
        "a",
        "an",
        "and",
        "are",
        "is",
        "the",
        "every",
        "each",
        "prove",
        "to",
        "of",
        "in",
        "that",
        "this",
        "if",
    }
    counter = Counter()
    for text in texts:
        for word in re.findall(r"\b[a-zA-Z]+\b", str(text).lower()):
            if word not in stop and len(word) > 2:
                counter[word] += 1
    return pd.DataFrame(counter.most_common(n), columns=["word", "count"])


top_context_words = top_words(df["context"], 30)
top_query_words = top_words(df["query"], 30)

display(top_context_words.head(15))
display(top_query_words.head(15))

# %%
plt.figure(figsize=(10, 6))
sns.barplot(data=top_context_words.head(20), y="word", x="count")
plt.title("Top words trong context")
plt.xlabel("Tan suat")
plt.ylabel("Word")
plt.tight_layout()
plt.savefig(OUT_DIR / "top_context_words.png", dpi=220)
plt.show()

# %% [markdown]
# ## 9. Xuat file phan tich

# %%
def markdown_table(table: pd.DataFrame) -> str:
    if table.empty:
        return "_No data._"
    cols = list(table.columns)
    lines = []
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("| " + " | ".join("---" for _ in cols) + " |")
    for _, row in table.iterrows():
        values = []
        for col in cols:
            value = row[col]
            if isinstance(value, float):
                value = round(value, 4)
            values.append(str(value).replace("\n", " "))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


df.to_csv(OUT_DIR / "prontoqa_analysis_features.csv", index=False, encoding="utf-8-sig")
category_counts.to_csv(OUT_DIR / "category_distribution.csv", index=False, encoding="utf-8-sig")
answer_counts.to_csv(OUT_DIR / "answer_distribution.csv", index=False, encoding="utf-8-sig")
quality_table.to_csv(OUT_DIR / "field_quality.csv", index=False, encoding="utf-8-sig")
top_context_words.to_csv(OUT_DIR / "top_context_words.csv", index=False, encoding="utf-8-sig")
top_query_words.to_csv(OUT_DIR / "top_query_words.csv", index=False, encoding="utf-8-sig")

report = {
    "data_path": str(DATA_PATH),
    "total_examples": int(len(df)),
    "basic_summary": basic_summary,
    "category_distribution": category_counts.to_dict(orient="records"),
    "answer_distribution": answer_counts.to_dict(orient="records"),
    "numeric_summary": numeric_summary.reset_index(names="metric").to_dict(orient="records"),
}

(OUT_DIR / "prontoqa_dataset_report.json").write_text(
    json.dumps(report, indent=2, ensure_ascii=False),
    encoding="utf-8",
)

report_md = f"""# ProntoQA Dataset Analysis

## 1. Tong quan

Bo du lieu duoc phan tich tu file:

`{DATA_PATH}`

Tong so mau: **{len(df):,}**.

Moi mau gom cac truong chinh: `id`, `category`, `context`, `query`, `chain_of_thought`, `answer`.

## 2. Chat luong truong du lieu

{markdown_table(quality_table)}

## 3. Phan bo category

{markdown_table(category_counts)}

## 4. Phan bo nhan

{markdown_table(answer_counts)}

## 5. Thong ke do dai va do phuc tap

{markdown_table(numeric_summary.reset_index(names="metric"))}

## 6. Nhan xet

ProntoQA la bo du lieu suy luan logic co context ngan hon nhieu so voi cac bai doc hieu dai, nhung yeu cau mo hinh phai ap dung chinh xac cac luat dang `Every A is B`, `Each A is B`, hoac cac cau mo ta fact ve mot thuc the cu the. Truong `chain_of_thought` cho biet loi giai tham chieu, con truong `answer` la nhan dung de danh gia ket qua model.

Voi bai toan danh gia, prompt nen chi dua `context` va `query` cho model; `chain_of_thought` va `answer` chi dung de phan tich hoac cham diem. Neu dua `chain_of_thought` vao prompt khi evaluation, ket qua se bi ro ri dap an.

## 7. Output

Toan bo bang thong ke, bieu do va file feature da duoc luu tai:

`{OUT_DIR}`
"""

(OUT_DIR / "prontoqa_dataset_report.md").write_text(report_md, encoding="utf-8")

print("Saved analysis outputs to:", OUT_DIR)

# %% [markdown]
# ## 10. Ket luan ngan
#
# Phan tich nay giup mo ta ro ProntoQA theo 4 nhom thong tin:
#
# 1. Quy mo va schema du lieu.
# 2. Phan bo category va label.
# 3. Do dai context, query va chain-of-thought.
# 4. Do kho suy luan thong qua hop, so cau rule/fact va so buoc CoT tham chieu.
