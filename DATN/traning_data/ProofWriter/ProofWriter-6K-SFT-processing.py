"""
ProofWriter-6K-SFT — Data Preprocessing Pipeline
Spec version: 2.0
Pipeline: LOAD → VALIDATE → DEDUP → GROUP → PRIORITY → BALANCE → PARSE → FORMAT → WRITE → VALIDATE
"""

# ──────────────────────────────────────────────────────────────
# IMPORTS
# ──────────────────────────────────────────────────────────────
import re
import json
import hashlib
import logging
import os
from pathlib import Path

import pandas as pd

# ──────────────────────────────────────────────────────────────
# LOGGING
# ──────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="[%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("preprocessing.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger(__name__)


def clear_broken_local_proxy() -> None:
    """Bỏ proxy local hỏng khiến Hugging Face báo WinError 10061."""
    proxy_vars = ["HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"]
    broken_values = ("127.0.0.1:9", "localhost:9")

    for name in proxy_vars:
        value = os.environ.get(name, "")
        if any(broken in value for broken in broken_values):
            os.environ.pop(name, None)
            logger.info(f"[ENV] Đã bỏ proxy hỏng: {name}={value}")

# ──────────────────────────────────────────────────────────────
# CONSTANTS  (§4.1, §5.3, §6)
# ──────────────────────────────────────────────────────────────
RAW_DATA_DIR = Path(__file__).resolve().parent / "raw_data"
DATA_FILES = {
    "train": RAW_DATA_DIR / "data-train.jsonl",
    "dev": RAW_DATA_DIR / "data-dev.jsonl",
}
VALID_LABELS  = {"True", "False", "Unknown"}
RANDOM_SEED   = 42

# Depth groups & quotas  (§4.1)
DEPTH_GROUPS = {
    "shallow": {"depths": [0, 1], "weight": 0.15},
    "mid":     {"depths": [2, 3], "weight": 0.45},
    "deep":    {"depths": [4, 5], "weight": 0.40},
}
TRAIN_TARGET = 4_500
DEV_TARGET = 500
TOTAL_TARGET = TRAIN_TARGET + DEV_TARGET

# Templates cho proof đặc biệt  (§5.3)
UNKNOWN_TEMPLATE = (
    "Không có đủ thông tin trong ngữ cảnh để xác nhận hoặc bác bỏ câu hỏi này. "
    "Dựa trên nguyên tắc Open World Assumption, ta không thể kết luận chắc chắn."
)
DIRECT_TEMPLATE = (
    "Kết luận này có thể suy ra trực tiếp từ các dữ kiện đã cho trong ngữ cảnh."
)

LABEL_MAP = {
    "True":    "Đúng",
    "False":   "Sai",
    "Unknown": "Không xác định",
}

OUTPUT_DIR = Path(__file__).resolve().parent / "data"
TRAIN_PATH = OUTPUT_DIR / "train.jsonl"
DEV_PATH = OUTPUT_DIR / "dev.jsonl"


# ══════════════════════════════════════════════════════════════
# STEP 1 — DATA LOADING  (§3)
# ══════════════════════════════════════════════════════════════

def _extract_proofwriter_fields(text: str) -> dict:
    fields = {}
    pattern = re.compile(
        r"\$(answer|proof|question|context)\$\s*=?\s*(.*?)"
        r"(?=\s*;\s*\$(?:answer|proof|question|context)\$|\s*$)",
        re.IGNORECASE | re.DOTALL,
    )
    for match in pattern.finditer(text):
        key = match.group(1).lower()
        fields[key] = match.group(2).strip().rstrip(";").strip()
    return fields


def _extract_translation_fields(record: dict) -> dict:
    """
    Repo D3xter1922/proofwriter-dataset lưu một mẫu trong translation:
    - en thường chứa question/context
    - ro thường chứa answer/proof
    Vì vậy cần merge field không rỗng từ tất cả value trong translation.
    """
    translation = record.get("translation", record)
    values = translation.values() if isinstance(translation, dict) else [translation]

    merged: dict[str, str] = {}
    for value in values:
        for key, parsed_value in _extract_proofwriter_fields(str(value)).items():
            if parsed_value:
                merged[key] = parsed_value
    return merged


def _normalize_label(label: str) -> str:
    label = label.strip().strip(".").lower()
    if label == "true":
        return "True"
    if label == "false":
        return "False"
    if label in {"unknown", "uncertain"}:
        return "Unknown"
    return label


def _infer_depth(proof: str) -> int:
    if not proof or proof.strip() in ("NAF", ""):
        return 0
    proof_body = proof.split("with int", 1)[0]
    steps = [s for s in proof_body.replace("#", ";").split(";") if s.strip()]
    return min(len(steps), 5)


def load_all_depths() -> pd.DataFrame:
    """
    Doc du lieu tu cac file JSONL local trong raw_data.
    Moi mau duoc luu trong translation voi cac tag:
    $answer$, $proof$, $question$, $context$.
    """
    all_records: list[dict] = []
    for split, path in DATA_FILES.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing local raw file for split '{split}': {path}")

        split_count = 0
        logger.info(f"[LOAD] Reading {split} from {path}")
        with path.open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue

                raw_record = json.loads(line)
                fields = _extract_translation_fields(raw_record)
                record = {
                    "id": raw_record.get("id", f"{split}-{idx}"),
                    "theory": fields.get("context", ""),
                    "question": fields.get("question", ""),
                    "answer": _normalize_label(fields.get("answer", "")),
                    "proof": fields.get("proof", ""),
                    "_depth": _infer_depth(fields.get("proof", "")),
                    "_split": split,
                }
                all_records.append(record)
                split_count += 1

        logger.info(f"  {split}: {split_count:,} raw records")

    df = pd.DataFrame(all_records)
    logger.info(f"\n[LOAD] Tổng raw records: {len(df):,}")
    return df


# ══════════════════════════════════════════════════════════════
# STEP 2 — VALIDATION  (§9)
# ══════════════════════════════════════════════════════════════

def validate_records(df: pd.DataFrame) -> pd.DataFrame:
    """
    Bỏ records có field bắt buộc bị thiếu hoặc nhãn không hợp lệ.
    Log từng record bị loại kèm lý do.
    """
    before = len(df)
    drop_mask = pd.Series(False, index=df.index)

    # Kiểm tra field bắt buộc
    required_fields = ["id", "theory", "question", "answer"]
    for field in required_fields:
        if field not in df.columns:
            logger.error(f"Thiếu hoàn toàn cột '{field}' trong dataset!")
            raise ValueError(f"Missing required column: {field}")

        null_mask = df[field].isna() | (df[field].astype(str).str.strip() == "")
        if null_mask.any():
            for rid in df.loc[null_mask, "id"].tolist():
                logger.warning(f"  [DROP] id={rid} — field '{field}' rỗng/null")
        drop_mask |= null_mask

    # Kiểm tra nhãn hợp lệ
    invalid_label_mask = ~df["answer"].isin(VALID_LABELS)
    if invalid_label_mask.any():
        for rid, lbl in df.loc[invalid_label_mask, ["id", "answer"]].values:
            logger.warning(f"  [DROP] id={rid} — nhãn không hợp lệ: '{lbl}'")
    drop_mask |= invalid_label_mask

    df_clean = df[~drop_mask].copy()
    dropped = before - len(df_clean)
    logger.info(f"[VALIDATE] Loại {dropped:,} records lỗi → còn {len(df_clean):,}")
    return df_clean.reset_index(drop=True)


# ══════════════════════════════════════════════════════════════
# STEP 3 — DEDUPLICATION  (§4.3 Bước 1)
# ══════════════════════════════════════════════════════════════

def theory_hash(theory: str, question: str = "") -> str:
    text = f"{theory.strip().lower()}\n{question.strip().lower()}"
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    before = len(df)
    df = df.copy()
    df["theory_hash"] = df.apply(lambda row: theory_hash(row["theory"], row["question"]), axis=1)
    df = df.drop_duplicates(subset="theory_hash", keep="first")
    logger.info(f"[DEDUP] Loại {before - len(df):,} duplicates → còn {len(df):,}")
    return df.reset_index(drop=True)


# ══════════════════════════════════════════════════════════════
# STEP 4 — PROOF STEP COUNTER  (§4.3 Bước 2)
# ══════════════════════════════════════════════════════════════

def count_proof_steps(proof: str) -> int:
    """Đếm số bước suy luận trong chuỗi proof symbolic."""
    if not proof or proof.strip() in ("NAF", ""):
        return 0
    proof_body = proof.split("with int", 1)[0]
    # Mỗi bước phân cách bằng ";" hoặc "#" trong format ProofWriter
    steps = [s for s in proof_body.replace("#", ";").split(";") if s.strip()]
    return len(steps)


# ══════════════════════════════════════════════════════════════
# STEP 5 — PRIORITY SAMPLE  (§4.3 Bước 2)
# ══════════════════════════════════════════════════════════════

def priority_sample(df: pd.DataFrame, n: int, group_name: str) -> pd.DataFrame:
    """
    Ưu tiên mẫu có proof_steps > 2.
    Fallback sang mẫu ≤ 2 bước nếu pool ưu tiên không đủ.
    """
    priority_pool = df[df["proof_steps"] > 2]
    fallback_pool  = df[df["proof_steps"] <= 2]

    if len(priority_pool) >= n:
        result = priority_pool.sample(n=n, random_state=RANDOM_SEED)
        logger.info(f"  [{group_name}] priority_sample: {n} mẫu từ pool ưu tiên ({len(priority_pool)} mẫu sẵn có)")
    else:
        selected  = priority_pool.copy()
        remaining = n - len(selected)
        take      = min(remaining, len(fallback_pool))
        filler    = fallback_pool.sample(n=take, random_state=RANDOM_SEED)
        logger.info(
            f"  [{group_name}] Pool ưu tiên ({len(priority_pool)}) < quota ({n}). "
            f"Bổ sung {take} mẫu proof ≤2 bước."
        )
        result = pd.concat([selected, filler])

    return result.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)


# ══════════════════════════════════════════════════════════════
# STEP 6 — BALANCED SAMPLE  (§4.2)
# ══════════════════════════════════════════════════════════════

def balanced_sample(df: pd.DataFrame, n: int, group_name: str) -> pd.DataFrame:
    """
    Lấy n mẫu với label balancing True:False:Unknown ≈ 1:1:1.
    Fallback tự động nếu một nhãn thiếu mẫu.
    """
    labels         = ["True", "False", "Unknown"]
    quota_per_label = n // 3
    remainder       = n % 3
    samples         = []

    for i, label in enumerate(labels):
        label_df = df[df["answer"] == label]
        q = quota_per_label + (1 if i < remainder else 0)

        if len(label_df) >= q:
            samples.append(label_df.sample(n=q, random_state=RANDOM_SEED))
        else:
            logger.warning(
                f"  [{group_name}] Label '{label}': chỉ có {len(label_df)} mẫu, cần {q}. "
                f"Lấy hết {len(label_df)}."
            )
            samples.append(label_df)

    result    = pd.concat(samples)
    shortfall = n - len(result)

    if shortfall > 0:
        used_ids = set(result["id"])
        pool     = df[~df["id"].isin(used_ids)]
        take     = min(shortfall, len(pool))
        filler   = pool.sample(n=take, random_state=RANDOM_SEED)
        logger.warning(
            f"  [{group_name}] Bù thêm {take} mẫu không phân biệt nhãn "
            f"(shortfall={shortfall})."
        )
        result = pd.concat([result, filler])

    return result.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)


def _depth_group_quotas(target: int) -> dict[str, int]:
    quotas: dict[str, int] = {}
    assigned = 0
    group_items = list(DEPTH_GROUPS.items())

    for idx, (group_name, config) in enumerate(group_items):
        if idx == len(group_items) - 1:
            quota = target - assigned
        else:
            quota = round(target * config["weight"])
            assigned += quota
        quotas[group_name] = quota

    return quotas


def smart_sample_split(df: pd.DataFrame, target: int, split_name: str) -> pd.DataFrame:
    """
    Chon mau thong minh cho tung split rieng biet:
    - giu ty le depth shallow/mid/deep theo weight
    - uu tien proof dai hon 2 buoc
    - can bang nhan True/False/Unknown trong moi nhom depth
    - neu nhom depth thieu mau thi bu tu pool con lai cua split do
    """
    if len(df) < target:
        raise ValueError(f"Split '{split_name}' only has {len(df):,} records, need {target:,}.")

    logger.info(f"\n[SAMPLING:{split_name}] target={target:,}, available={len(df):,}")
    selected_groups: list[pd.DataFrame] = []
    quotas = _depth_group_quotas(target)

    for group_name, config in DEPTH_GROUPS.items():
        quota = quotas[group_name]
        depths = config["depths"]
        group_label = f"{split_name}/{group_name}"
        group_df = df[df["_depth"].isin(depths)].copy()
        logger.info(f"  [{group_label}] depths={depths}, quota={quota}, available={len(group_df):,}")

        if group_df.empty:
            logger.warning(f"  [{group_label}] empty depth group, will fill later.")
            continue

        take = min(quota, len(group_df))
        group_df = priority_sample(group_df, take, group_label)
        group_df = balanced_sample(group_df, take, group_label)
        selected_groups.append(group_df)

    if selected_groups:
        sampled = pd.concat(selected_groups).drop_duplicates(subset="theory_hash", keep="first")
    else:
        sampled = pd.DataFrame(columns=df.columns)

    shortfall = target - len(sampled)
    if shortfall > 0:
        used_hashes = set(sampled["theory_hash"]) if not sampled.empty else set()
        filler_pool = df[~df["theory_hash"].isin(used_hashes)].copy()
        if len(filler_pool) < shortfall:
            raise ValueError(
                f"Split '{split_name}' cannot reach {target:,} unique samples after smart sampling; "
                f"shortfall={shortfall:,}, filler_pool={len(filler_pool):,}."
            )

        logger.warning(f"  [{split_name}] Filling {shortfall:,} samples from remaining pool.")
        filler = priority_sample(filler_pool, shortfall, f"{split_name}/filler")
        sampled = pd.concat([sampled, filler])

    sampled = sampled.sample(frac=1, random_state=RANDOM_SEED).head(target).reset_index(drop=True)
    logger.info(f"[SAMPLING:{split_name}] selected={len(sampled):,}")
    return sampled


# ══════════════════════════════════════════════════════════════
# STEP 7 — PROOF PARSER  (§5)
# ══════════════════════════════════════════════════════════════

def _build_sentence_map(theory: str) -> dict:
    """
    Parse chuỗi theory thành dict {sentN / ruleN / tripleN / factN : text}.
    Hỗ trợ cả dạng 'sentN: text.' và dạng plain sentences không có key.
    """
    sent_map = {}
    pattern  = re.compile(
        r"(sent|rule|triple|fact)(\d+):\s*(.+?)(?=\s*(?:sent|rule|triple|fact)\d+:|$)",
        re.IGNORECASE | re.DOTALL,
    )
    for match in pattern.finditer(theory):
        key = f"{match.group(1).lower()}{match.group(2)}"
        sent_map[key] = match.group(3).strip().rstrip(".")
    return sent_map


def _resolve_ref(ref: str, sent_map: dict, int_map: dict) -> str | None:
    """Tra cứu text của một reference (sentN, ruleN, intN). Trả về None nếu không tìm thấy."""
    ref = ref.strip().strip(".,;:()[]{}")
    if ref in sent_map:
        return sent_map[ref]
    if ref in int_map:
        return int_map[ref]
    # Thử case-insensitive
    ref_lower = ref.lower()
    for k, v in sent_map.items():
        if k.lower() == ref_lower:
            return v
    return None


def _extract_symbolic_refs(step: str) -> list[str]:
    return [m.group(0).lower() for m in re.finditer(r"\b(?:sent|rule|triple|fact|int)\d+\b", step, re.IGNORECASE)]


def _clean_question_text(question: str) -> str:
    return question.strip().rstrip("?.").strip()


def _render_symbolic_step(
    step: str,
    sent_map: dict,
    int_map: dict,
    question: str,
    is_last_step: bool,
) -> str | None:
    refs = _extract_symbolic_refs(step)
    if not refs:
        return None

    if len(refs) == 1:
        ref_text = _resolve_ref(refs[0], sent_map, int_map)
        if not ref_text:
            return None
        return f"Dựa trên dữ kiện «{ref_text}», ta có cơ sở để kết luận về mệnh đề: {_clean_question_text(question)}."

    rule_text = _resolve_ref(refs[0], sent_map, int_map)
    premise_refs = [ref for ref in refs[1:] if not ref.startswith("int")]
    premise_texts = [_resolve_ref(ref, sent_map, int_map) for ref in premise_refs]
    premise_texts = [text for text in premise_texts if text]

    if not rule_text and not premise_texts:
        return None

    conclusion = (
        f"suy ra mệnh đề cần kiểm tra: {_clean_question_text(question)}."
        if is_last_step
        else "suy ra một kết luận trung gian phục vụ chuỗi chứng minh."
    )

    if rule_text and premise_texts:
        joined = "» và «".join(premise_texts)
        return f"Áp dụng quy tắc «{rule_text}» với «{joined}», {conclusion}"
    if rule_text:
        return f"Áp dụng quy tắc «{rule_text}», {conclusion}"

    joined = "» và «".join(premise_texts)
    return f"Từ «{joined}», {conclusion}"


def _render_step(step: str, sent_map: dict, int_map: dict, question: str, is_last_step: bool = False) -> str | None:
    """
    Render một bước suy luận dạng 'A & B -> C' thành câu tiếng Việt tự nhiên.
    Trả về None nếu không parse được (step bị skip, không raise exception).
    """
    arrow_match = re.match(r"(.+?)\s*->\s*(.+)", step)
    if not arrow_match:
        return _render_symbolic_step(step, sent_map, int_map, question, is_last_step)

    premises_raw   = arrow_match.group(1).strip()
    conclusion_raw = arrow_match.group(2).strip()

    # Giải mã premises
    premise_parts = [p.strip() for p in re.split(r"[&,]", premises_raw)]
    premise_texts = [_resolve_ref(p, sent_map, int_map) for p in premise_parts]
    premise_texts = [t for t in premise_texts if t]  # loại None

    # Giải mã conclusion
    if conclusion_raw.lower() in ("hypothesis", "goal"):
        conclusion_text = _clean_question_text(question)
    elif conclusion_raw.startswith("int"):
        conclusion_text = int_map.get(conclusion_raw, conclusion_raw)
    else:
        conclusion_text = _resolve_ref(conclusion_raw, sent_map, int_map) or conclusion_raw

    # Tạo câu tự nhiên
    if len(premise_texts) == 1:
        return f"Từ «{premise_texts[0]}», suy ra: {conclusion_text}."
    elif len(premise_texts) > 1:
        joined = "» và «".join(premise_texts)
        return f"Kết hợp «{joined}», suy ra: {conclusion_text}."
    else:
        return f"Suy ra: {conclusion_text}."


def parse_proof_to_natural(
    proof: str,
    theory: str,
    question: str,
    record_id: str = "",
) -> tuple[str, bool]:
    """
    Chuyển chuỗi proof symbolic sang ngôn ngữ tự nhiên tiếng Việt.

    Returns:
        (proof_text, parser_fallback)
        parser_fallback=True nghĩa là đã dùng template thay vì parse thực sự.
    """
    # ── Trường hợp đặc biệt NAF / rỗng  (§5.3) ──
    if not proof or proof.strip() in ("NAF", ""):
        return UNKNOWN_TEMPLATE, True

    # ── Bước 1: Build lookup table từ theory ──
    sent_map = _build_sentence_map(theory)

    # ── Bước 2: Tách phần int definitions (nếu có "with intX: ...") ──
    int_map    = {}
    proof_body = proof

    if "with int" in proof:
        parts = proof.split("with int", 1)
        proof_body   = parts[0]
        int_section  = "with int" + parts[1]
        for m in re.finditer(r"int(\d+):\s*([^;]+)", int_section):
            int_map[f"int{m.group(1)}"] = m.group(2).strip().rstrip(".")

    # ── Bước 3: Tách từng bước theo ";" hoặc "#" ──
    raw_steps = [s.strip() for s in re.split(r"[;#]", proof_body) if s.strip()]

    # ── Bước 4: Render từng bước ──
    result_steps: list[str] = []
    for i, step in enumerate(raw_steps, 1):
        rendered = _render_step(step, sent_map, int_map, question, is_last_step=(i == len(raw_steps)))
        if rendered:
            result_steps.append(f"Bước {i}: {rendered}")
        else:
            logger.debug(f"  [PARSER] id={record_id} — bỏ qua step không parse được: '{step}'")

    # ── Fallback nếu tất cả step đều fail ──
    if not result_steps:
        logger.warning(f"  [PARSER-FALLBACK] id={record_id} — không parse được bất kỳ step nào.")
        return DIRECT_TEMPLATE, True

    return "\n".join(result_steps), False


# ══════════════════════════════════════════════════════════════
# STEP 8 — PROMPT FORMATTING  (§6)
# ══════════════════════════════════════════════════════════════

INSTRUCTION_TEMPLATE = (
    "Bối cảnh: {theory}\n"
    "Câu hỏi: {question}\n"
    "Yêu cầu: Hãy phân tích từng bước dựa trên các quy tắc đã cho "
    "và đưa ra kết luận cuối cùng (Đúng, Sai hoặc Không xác định)."
)

OUTPUT_TEMPLATE = (
    "<thought>\n"
    "{proof_text}\n"
    "</thought>\n"
    "Do đó, đáp án cuối cùng là: {label_vi}"
)


def format_record(row: pd.Series) -> dict:
    """
    Chuyển một row DataFrame thành dict SFT với đầy đủ instruction, output, metadata.
    """
    proof_text, parser_fallback = parse_proof_to_natural(
        proof     = str(row.get("proof", "") or ""),
        theory    = row["theory"],
        question  = row["question"],
        record_id = row["id"],
    )

    instruction = INSTRUCTION_TEMPLATE.format(
        theory   = row["theory"],
        question = row["question"],
    )
    output = OUTPUT_TEMPLATE.format(
        proof_text = proof_text,
        label_vi   = LABEL_MAP[row["answer"]],
    )

    return {
        "instruction": instruction,
        "output":      output,
        "metadata": {
            "id":              row["id"],
            "depth":           int(row["_depth"]),
            "label":           row["answer"],
            "proof_steps":     int(row["proof_steps"]),
            "source_split":    row["_split"],
            "theory_hash":     row["theory_hash"],
            "parser_fallback": parser_fallback,
        },
    }


# ══════════════════════════════════════════════════════════════
# STEP 9 — WRITE OUTPUT  (§7)
# ══════════════════════════════════════════════════════════════

def write_jsonl(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    logger.info(f"[WRITE] Đã ghi {len(records):,} records → {path}")


def format_dataframe(df: pd.DataFrame, split_name: str) -> list[dict]:
    logger.info(f"\n[FORMAT:{split_name}] Formatting {len(df):,} records...")
    formatted_records: list[dict] = []
    skipped = 0

    for _, row in df.iterrows():
        try:
            rec = format_record(row)
            formatted_records.append(rec)
        except Exception as exc:
            logger.warning(f"  [FORMAT-ERROR] id={row.get('id', '?')}: {exc}")
            skipped += 1

    if skipped:
        logger.warning(f"[FORMAT:{split_name}] Skipped {skipped} records due to format errors.")
    logger.info(f"[FORMAT:{split_name}] Done {len(formatted_records):,} records.")
    return formatted_records


# ══════════════════════════════════════════════════════════════
# STEP 10 — SANITY VALIDATION  (§8)
# ══════════════════════════════════════════════════════════════

def run_sanity_checks(paths: list[Path]) -> None:
    logger.info("\n" + "═" * 55)
    logger.info("SANITY CHECKS")
    logger.info("═" * 55)

    records = []
    for path in paths:
        split_records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        logger.info(f"✓ {path.name}: {len(split_records):,} records")
        if path.name == TRAIN_PATH.name:
            assert len(split_records) == TRAIN_TARGET, \
                f"FAIL: {path.name} has {len(split_records)} records, need {TRAIN_TARGET}!"
        if path.name == DEV_PATH.name:
            assert len(split_records) == DEV_TARGET, \
                f"FAIL: {path.name} has {len(split_records)} records, need {DEV_TARGET}!"
        records.extend(split_records)

    meta_df = pd.DataFrame([r["metadata"] for r in records])

    # ── Hard assertions ──
    assert len(records) == TOTAL_TARGET, \
        f"FAIL: Có {len(records)} records, cần đúng {TOTAL_TARGET}!"
    logger.info(f"✓ Tổng số records: {len(records):,}")

    assert meta_df["theory_hash"].nunique() == len(meta_df), \
        "FAIL: Vẫn còn duplicate theory_hash!"
    logger.info("✓ Không có duplicate theory")

    for r in records:
        assert r["instruction"].strip(), \
            f"FAIL: instruction rỗng tại id={r['metadata']['id']}"
        assert r["output"].strip(), \
            f"FAIL: output rỗng tại id={r['metadata']['id']}"
    logger.info("✓ Tất cả instruction/output đều có nội dung")

    # ── Phân phối label ──
    label_dist = meta_df["label"].value_counts(normalize=True)
    logger.info(f"\n=== Phân phối label:\n{meta_df['label'].value_counts().to_string()}")
    for label, ratio in label_dist.items():
        if ratio > 0.40:
            logger.warning(f"  ⚠ Label '{label}' chiếm {ratio:.1%} > 40%")
        elif ratio < 0.25:
            logger.warning(f"  ⚠ Label '{label}' chiếm {ratio:.1%} < 25%")

    # ── Phân phối depth ──
    logger.info(f"\n=== Phân phối depth:\n{meta_df['depth'].value_counts().sort_index().to_string()}")

    # ── Kiểm tra quota nhóm deep ──
    deep_count = meta_df[meta_df["depth"].isin([4, 5])].shape[0]
    if deep_count < 2_200:
        logger.warning(f"  ⚠ Nhóm deep (D4+D5) chỉ có {deep_count} mẫu < ngưỡng 2,200")

    # ── Phân phối độ dài output ──
    lengths = meta_df.assign(out_len=[len(r["output"]) for r in records])["out_len"]
    logger.info(f"\n=== Độ dài output (chars):\n{lengths.describe().round(1).to_string()}")

    short_outputs = sum(1 for r in records if len(r["output"]) < 30)
    if short_outputs:
        logger.warning(f"  ⚠ {short_outputs} records có output ngắn < 30 ký tự (kiểm tra parser)")

    # ── Parser fallback rate ──
    fallback_rate = meta_df["parser_fallback"].mean()
    logger.info(f"\n=== Parser fallback rate: {fallback_rate:.1%}")
    if fallback_rate > 0.30:
        logger.warning("  ⚠ Fallback rate > 30% — kiểm tra lại proof parser")

    logger.info("\n✅ Tất cả sanity checks PASS.")


# ══════════════════════════════════════════════════════════════
# MAIN PIPELINE
# ══════════════════════════════════════════════════════════════

def main():
    logger.info("=" * 55)
    clear_broken_local_proxy()
    logger.info("ProofWriter-6K-SFT Preprocessing Pipeline  v2.0")
    logger.info("=" * 55)

    # ── 1. LOAD ──────────────────────────────────────────────
    df = load_all_depths()

    # ── 2. VALIDATE ──────────────────────────────────────────
    df = validate_records(df)

    # ── 3. DEDUP ─────────────────────────────────────────────
    df = deduplicate(df)

    # ── 4. PROOF STEPS (cần trước priority sampling) ─────────
    df["proof_steps"] = df["proof"].apply(
        lambda x: count_proof_steps(str(x) if x is not None else "")
    )

    train_df = smart_sample_split(df[df["_split"] == "train"].copy(), TRAIN_TARGET, "train")
    dev_df = smart_sample_split(df[df["_split"] == "dev"].copy(), DEV_TARGET, "dev")

    train_records = format_dataframe(train_df, "train")
    dev_records = format_dataframe(dev_df, "dev")
    write_jsonl(train_records, TRAIN_PATH)
    write_jsonl(dev_records, DEV_PATH)

    run_sanity_checks([TRAIN_PATH, DEV_PATH])

    logger.info("\nPipeline complete!")
    logger.info(f"   Train:  {TRAIN_PATH.resolve()}")
    logger.info(f"   Dev:    {DEV_PATH.resolve()}")
    logger.info(f"   Log:    preprocessing.log")


if __name__ == "__main__":
    main()
