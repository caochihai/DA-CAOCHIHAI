import ast
import json
import math
import re
from collections import Counter
from pathlib import Path
from statistics import mean, median

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


ROOT = Path(r"D:\DATN")
DATA_DIR = ROOT / "traning_data" / "game24"
OUT_DIR = ROOT / "analysis" / "game24_rl_dataset_analysis"

TRAIN_PATH = DATA_DIR / "stage2_train_3k.jsonl"
DEV_PATH = DATA_DIR / "stage2_dev_300.jsonl"
TEST_PATH = DATA_DIR / "stage2_test_300.jsonl"
STAGE2_REPORT_PATH = DATA_DIR / "stage2_report.json"

TARGET = 24
EPS = 1e-6


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    if not path.exists():
        print(f"[WARN] Missing file: {path}")
        return rows

    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
                item["_file"] = path.name
                item["_line_no"] = line_no
                rows.append(item)
            except json.JSONDecodeError as exc:
                rows.append(
                    {
                        "_file": path.name,
                        "_line_no": line_no,
                        "_json_error": str(exc),
                    }
                )
    return rows


def extract_answer_expr(text: str) -> str | None:
    if not text:
        return None

    answer_match = re.search(r"<answer>\s*(.*?)\s*</answer>", text, flags=re.I | re.S)
    if answer_match:
        text = answer_match.group(1)

    text = text.strip()
    if "=" in text:
        text = text.split("=")[0]
    text = text.strip()
    return text or None


class SafeEval(ast.NodeVisitor):
    allowed_binops = (ast.Add, ast.Sub, ast.Mult, ast.Div)
    allowed_unary = (ast.UAdd, ast.USub)

    def visit_Expression(self, node):
        return self.visit(node.body)

    def visit_BinOp(self, node):
        if not isinstance(node.op, self.allowed_binops):
            raise ValueError("operator_not_allowed")
        left = self.visit(node.left)
        right = self.visit(node.right)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if abs(right) < EPS:
            raise ValueError("division_by_zero")
        return left / right

    def visit_UnaryOp(self, node):
        if not isinstance(node.op, self.allowed_unary):
            raise ValueError("unary_not_allowed")
        value = self.visit(node.operand)
        return value if isinstance(node.op, ast.UAdd) else -value

    def visit_Constant(self, node):
        if isinstance(node.value, (int, float)):
            return float(node.value)
        raise ValueError("constant_not_allowed")

    def visit_Num(self, node):
        return float(node.n)

    def generic_visit(self, node):
        raise ValueError(f"node_not_allowed:{type(node).__name__}")


def safe_eval_expr(expr: str) -> float:
    tree = ast.parse(expr, mode="eval")
    return SafeEval().visit(tree)


def numbers_from_expr(expr: str) -> list[int]:
    return [int(x) for x in re.findall(r"(?<![\d.])-?\d+(?![\d.])", expr)]


def normalized_puzzle_key(numbers) -> str:
    try:
        return " ".join(map(str, sorted(int(x) for x in numbers)))
    except Exception:
        return ""


def validate_row(row: dict) -> dict:
    numbers = row.get("numbers")
    if numbers is None:
        key = row.get("puzzle_key", "")
        numbers = [int(x) for x in re.findall(r"-?\d+", str(key))]

    reference_expr = row.get("reference_expr")
    if not reference_expr:
        reference_expr = extract_answer_expr(row.get("reference_answer", ""))
    if not reference_expr:
        reference_expr = extract_answer_expr(row.get("reference_output", ""))
    if not reference_expr:
        reference_expr = extract_answer_expr(row.get("output", ""))

    result = {
        "has_expr": bool(reference_expr),
        "expr_value": None,
        "expr_equals_24": False,
        "uses_right_numbers": False,
        "expr_valid": False,
        "expr_error": None,
    }

    if not reference_expr:
        result["expr_error"] = "missing_expression"
        return result

    try:
        value = safe_eval_expr(reference_expr)
        result["expr_value"] = value
        result["expr_equals_24"] = abs(value - TARGET) < EPS

        expr_numbers = sorted(numbers_from_expr(reference_expr))
        gold_numbers = sorted(int(x) for x in numbers)
        result["uses_right_numbers"] = expr_numbers == gold_numbers
        result["expr_valid"] = result["expr_equals_24"] and result["uses_right_numbers"]
    except Exception as exc:
        result["expr_error"] = str(exc)

    return result


def text_len(value) -> int:
    return len(str(value or ""))


def build_dataframe(rows: list[dict], split_name: str) -> pd.DataFrame:
    enriched = []
    for row in rows:
        item = dict(row)
        item["split_eval"] = split_name
        item["puzzle_key_norm"] = normalized_puzzle_key(item.get("numbers", []))
        item["prompt_chars"] = text_len(item.get("prompt") or item.get("instruction"))
        item["reference_chars"] = text_len(item.get("reference_output") or item.get("output"))
        item["thought_steps"] = len(re.findall(r"\bStep\s+\d+\s*:", str(item.get("reference_output") or item.get("output") or ""), flags=re.I))
        item.update(validate_row(item))
        enriched.append(item)
    return pd.DataFrame(enriched)


def pct(value: float) -> str:
    return f"{value * 100:.2f}%"


def series_stats(series: pd.Series) -> dict:
    nums = pd.to_numeric(series, errors="coerce").dropna()
    if nums.empty:
        return {"count": 0}
    return {
        "count": int(nums.count()),
        "min": float(nums.min()),
        "max": float(nums.max()),
        "mean": float(nums.mean()),
        "median": float(nums.median()),
    }


def count_table(df: pd.DataFrame, col: str) -> pd.DataFrame:
    if col not in df.columns:
        return pd.DataFrame(columns=[col, "count", "percent"])
    counts = df[col].fillna("missing").value_counts().rename_axis(col).reset_index(name="count")
    counts["percent"] = counts["count"] / len(df) * 100 if len(df) else 0
    return counts


def plot_bar(table: pd.DataFrame, x: str, y: str, title: str, out_path: Path):
    if table.empty:
        return
    plt.figure(figsize=(9, 5))
    sns.barplot(data=table, x=x, y=y)
    plt.title(title)
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def plot_hist(df: pd.DataFrame, col: str, title: str, out_path: Path, bins: int = 30):
    if col not in df.columns:
        return
    values = pd.to_numeric(df[col], errors="coerce").dropna()
    if values.empty:
        return
    plt.figure(figsize=(9, 5))
    sns.histplot(values, bins=bins, kde=True)
    plt.title(title)
    plt.xlabel(col)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def analyze_leakage(train_df: pd.DataFrame, other_df: pd.DataFrame, other_name: str) -> dict:
    train_puzzles = set(train_df.get("puzzle_key_norm", pd.Series(dtype=str)).dropna())
    other_puzzles = set(other_df.get("puzzle_key_norm", pd.Series(dtype=str)).dropna())

    train_exprs = set(train_df.get("canonical_expr", pd.Series(dtype=str)).dropna())
    other_exprs = set(other_df.get("canonical_expr", pd.Series(dtype=str)).dropna())

    return {
        "split": other_name,
        "puzzle_overlap": len(train_puzzles & other_puzzles),
        "canonical_expr_overlap": len(train_exprs & other_exprs),
    }


def markdown_table(df: pd.DataFrame, max_rows: int | None = None) -> str:
    if df.empty:
        return "_No data._"
    table = df.copy()
    if max_rows is not None:
        table = table.head(max_rows)
    cols = list(table.columns)
    rows = []
    rows.append("| " + " | ".join(str(col) for col in cols) + " |")
    rows.append("| " + " | ".join("---" for _ in cols) + " |")
    for _, row in table.iterrows():
        values = []
        for col in cols:
            value = row[col]
            if isinstance(value, float):
                value = round(value, 4)
            values.append(str(value).replace("\n", " "))
        rows.append("| " + " | ".join(values) + " |")
    return "\n".join(rows)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    train_rows = read_jsonl(TRAIN_PATH)
    dev_rows = read_jsonl(DEV_PATH)
    test_rows = read_jsonl(TEST_PATH)

    train_df = build_dataframe(train_rows, "train")
    dev_df = build_dataframe(dev_rows, "dev")
    test_df = build_dataframe(test_rows, "test")
    all_df = pd.concat([train_df, dev_df, test_df], ignore_index=True)

    all_csv = OUT_DIR / "game24_rl_dataset_analysis.csv"
    report_json = OUT_DIR / "game24_rl_dataset_report.json"
    report_md = OUT_DIR / "game24_rl_dataset_report.md"
    all_df.to_csv(all_csv, index=False, encoding="utf-8-sig")

    difficulty_table = count_table(all_df, "difficulty")
    source_table = count_table(all_df, "source_type")
    split_table = count_table(all_df, "split_eval")
    curriculum_table = count_table(all_df, "curriculum_order")

    required_cols = [
        "prompt",
        "numbers",
        "reference_output",
        "reference_expr",
        "canonical_expr",
        "puzzle_key",
        "difficulty",
        "difficulty_score",
        "solution_count",
        "failed_trace_count",
        "reward_spec",
    ]
    schema_missing = {}
    for col in required_cols:
        schema_missing[col] = int(all_df[col].isna().sum()) if col in all_df.columns else len(all_df)

    number_counter = Counter()
    operator_counter = Counter()
    for _, row in all_df.iterrows():
        numbers = row.get("numbers")
        if isinstance(numbers, list):
            number_counter.update(int(x) for x in numbers)
        expr = str(row.get("reference_expr") or "")
        operator_counter.update(ch for ch in expr if ch in "+-*/")

    number_table = pd.DataFrame(
        [{"number": k, "count": v} for k, v in sorted(number_counter.items())]
    )
    operator_table = pd.DataFrame(
        [{"operator": k, "count": v} for k, v in sorted(operator_counter.items())]
    )

    duplicates = {
        "duplicate_puzzle_rows": int(all_df.duplicated("puzzle_key_norm").sum()),
        "duplicate_canonical_expr_rows": int(all_df.duplicated("canonical_expr").sum()) if "canonical_expr" in all_df.columns else 0,
        "unique_puzzles": int(all_df["puzzle_key_norm"].nunique()) if "puzzle_key_norm" in all_df.columns else 0,
        "unique_canonical_expr": int(all_df["canonical_expr"].nunique()) if "canonical_expr" in all_df.columns else 0,
    }

    leakage = []
    if not train_df.empty and not dev_df.empty:
        leakage.append(analyze_leakage(train_df, dev_df, "dev"))
    if not train_df.empty and not test_df.empty:
        leakage.append(analyze_leakage(train_df, test_df, "test"))

    validation = {
        "total": int(len(all_df)),
        "has_expr_rate": float(all_df["has_expr"].mean()) if len(all_df) else 0,
        "expr_equals_24_rate": float(all_df["expr_equals_24"].mean()) if len(all_df) else 0,
        "uses_right_numbers_rate": float(all_df["uses_right_numbers"].mean()) if len(all_df) else 0,
        "expr_valid_rate": float(all_df["expr_valid"].mean()) if len(all_df) else 0,
        "invalid_count": int((~all_df["expr_valid"]).sum()) if len(all_df) else 0,
    }

    stats = {
        "difficulty_score": series_stats(all_df.get("difficulty_score", pd.Series(dtype=float))),
        "solution_count": series_stats(all_df.get("solution_count", pd.Series(dtype=float))),
        "failed_trace_count": series_stats(all_df.get("failed_trace_count", pd.Series(dtype=float))),
        "prompt_chars": series_stats(all_df.get("prompt_chars", pd.Series(dtype=float))),
        "reference_chars": series_stats(all_df.get("reference_chars", pd.Series(dtype=float))),
        "thought_steps": series_stats(all_df.get("thought_steps", pd.Series(dtype=float))),
    }

    stage2_report = {}
    if STAGE2_REPORT_PATH.exists():
        stage2_report = json.loads(STAGE2_REPORT_PATH.read_text(encoding="utf-8"))

    summary = {
        "paths": {
            "train": str(TRAIN_PATH),
            "dev": str(DEV_PATH),
            "test": str(TEST_PATH),
            "output_dir": str(OUT_DIR),
        },
        "counts": {
            "train": int(len(train_df)),
            "dev": int(len(dev_df)),
            "test": int(len(test_df)),
            "total": int(len(all_df)),
        },
        "schema_missing": schema_missing,
        "validation": validation,
        "duplicates": duplicates,
        "leakage": leakage,
        "stats": stats,
        "stage2_generation_report": stage2_report,
    }

    report_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    difficulty_table.to_csv(OUT_DIR / "difficulty_distribution.csv", index=False, encoding="utf-8-sig")
    source_table.to_csv(OUT_DIR / "source_distribution.csv", index=False, encoding="utf-8-sig")
    number_table.to_csv(OUT_DIR / "number_frequency.csv", index=False, encoding="utf-8-sig")
    operator_table.to_csv(OUT_DIR / "operator_frequency.csv", index=False, encoding="utf-8-sig")

    plot_bar(difficulty_table, "difficulty", "count", "Game24 RL difficulty distribution", OUT_DIR / "difficulty_distribution.png")
    plot_bar(source_table, "source_type", "count", "Game24 RL source distribution", OUT_DIR / "source_distribution.png")
    plot_bar(number_table, "number", "count", "Number frequency in Game24 RL data", OUT_DIR / "number_frequency.png")
    plot_bar(operator_table, "operator", "count", "Operator frequency in reference expressions", OUT_DIR / "operator_frequency.png")
    plot_hist(all_df, "difficulty_score", "Difficulty score distribution", OUT_DIR / "difficulty_score_hist.png")
    plot_hist(all_df, "solution_count", "Solution count distribution", OUT_DIR / "solution_count_hist.png")
    plot_hist(all_df, "failed_trace_count", "Failed trace count distribution", OUT_DIR / "failed_trace_count_hist.png")
    plot_hist(all_df, "reference_chars", "Reference output length distribution", OUT_DIR / "reference_length_hist.png")

    leakage_df = pd.DataFrame(leakage)
    leakage_text = markdown_table(leakage_df) if not leakage_df.empty else "_No dev/test file found._"

    md = f"""# Game24 RL Dataset Analysis

## 1. Mục tiêu phân tích

Script này phân tích bộ dữ liệu Game24 dùng cho giai đoạn học tăng cường, đặc biệt là GRPO/RL sau SFT. Trọng tâm là kiểm tra chất lượng prompt, độ đa dạng puzzle, phân bố độ khó, nguồn sinh trace, khả năng rò rỉ giữa train/dev/test và tính hợp lệ của lời giải tham chiếu.

## 2. File dữ liệu

| Split | Path | Samples |
|---|---|---:|
| Train | `{TRAIN_PATH}` | {len(train_df)} |
| Dev | `{DEV_PATH}` | {len(dev_df)} |
| Test | `{TEST_PATH}` | {len(test_df)} |
| Total |  | {len(all_df)} |

## 3. Chiến lược tạo dữ liệu

Báo cáo sinh dữ liệu stage 2 cho thấy dữ liệu được tạo theo hướng ưu tiên chất lượng: chỉ giữ correct traces hợp lệ, loại trùng lặp exact trace, loại trùng theo canonical expression, sau đó lấy mẫu theo curriculum/difficulty để tạo tập train/dev. Đây là chiến lược phù hợp với RL cho reasoning vì prompt cần đa dạng, lời giải tham chiếu cần sạch, và các mức độ khó phải đủ cân bằng để reward không bị lệch về bài quá dễ.

Các chỉ số từ `stage2_report.json`:

```json
{json.dumps(stage2_report, indent=2, ensure_ascii=False)}
```

## 4. Phân bố split

{markdown_table(split_table)}

## 5. Phân bố độ khó

{markdown_table(difficulty_table)}

Nhận xét: tập RL nên có nhiều bài medium/hard để mô hình học search và reasoning, nhưng vẫn cần một phần easy để giữ ổn định reward trong giai đoạn đầu. Nếu very_hard quá nhiều, policy dễ nhận reward âm liên tục và học kém ổn định.

## 6. Nguồn sinh trace

{markdown_table(source_table)}

Nhận xét: dữ liệu có nhiều nguồn như BFS, CoT và MCTS. BFS giúp đảm bảo tính đúng và cấu trúc bước rõ ràng; CoT giúp trace tự nhiên hơn; MCTS nếu có sẽ tăng diversity cho các đường giải khó.

## 7. Kiểm tra tính hợp lệ lời giải

| Chỉ số | Giá trị |
|---|---:|
| Có expression | {pct(validation["has_expr_rate"])} |
| Expression tính ra 24 | {pct(validation["expr_equals_24_rate"])} |
| Dùng đúng 4 số | {pct(validation["uses_right_numbers_rate"])} |
| Hợp lệ hoàn toàn | {pct(validation["expr_valid_rate"])} |
| Số mẫu lỗi | {validation["invalid_count"]} |

## 8. Độ đa dạng và trùng lặp

| Chỉ số | Giá trị |
|---|---:|
| Unique puzzles | {duplicates["unique_puzzles"]} |
| Unique canonical expressions | {duplicates["unique_canonical_expr"]} |
| Duplicate puzzle rows | {duplicates["duplicate_puzzle_rows"]} |
| Duplicate canonical expression rows | {duplicates["duplicate_canonical_expr_rows"]} |

## 9. Kiểm tra leakage train/dev/test

{leakage_text}

Nếu `puzzle_overlap` lớn, kết quả dev/test có thể cao hơn thực tế vì model đã thấy cùng puzzle trong train. Với đánh giá RL nghiêm túc, nên ưu tiên tách theo `puzzle_key`, không chỉ tách theo dòng.

## 10. Thống kê độ dài và độ khó

```json
{json.dumps(stats, indent=2, ensure_ascii=False)}
```

## 11. Tần suất số

{markdown_table(number_table)}

## 12. Tần suất phép toán trong lời giải tham chiếu

{markdown_table(operator_table)}

## 13. Kết luận dùng cho báo cáo

Bộ dữ liệu Game24 stage 2 được thiết kế cho học tăng cường bằng cách giữ lại các prompt sạch, có lời giải đúng, có phân bố độ khó theo curriculum và có thông tin reward rõ ràng. Các trường như `solution_count`, `failed_trace_count`, `difficulty_score`, `partial_states` và `reward_spec` giúp phân tích độ khó, khả năng sinh reward và chất lượng rollout. Đây là dạng dữ liệu phù hợp để dùng làm prompt set cho GRPO: mô hình sinh nhiều lời giải cho cùng một puzzle, reward function kiểm tra biểu thức có bằng 24 hay không, có dùng đúng 4 số hay không, và có đúng định dạng hay không.

Các biểu đồ và bảng chi tiết được lưu trong:

`{OUT_DIR}`
"""

    report_md.write_text(md, encoding="utf-8")

    print("=" * 80)
    print("Game24 RL dataset analysis finished")
    print("=" * 80)
    print(f"Samples: train={len(train_df)}, dev={len(dev_df)}, test={len(test_df)}, total={len(all_df)}")
    print(f"Valid expression rate: {pct(validation['expr_valid_rate'])}")
    print(f"Unique puzzles: {duplicates['unique_puzzles']}")
    print(f"Report: {report_md}")
    print(f"CSV: {all_csv}")


if __name__ == "__main__":
    main()
