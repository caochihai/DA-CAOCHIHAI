# %%
# DPO full fine-tune for Qwen3 1.7B on H100.
# Input data format: one JSONL row with prompt, chosen, rejected.

# %%
# Cloud notebook setup.
# Run this cell once, then restart the kernel/runtime before running training.

INSTALL_DEPS = False

if INSTALL_DEPS:
    import subprocess
    import sys

    python = sys.executable
    subprocess.call([python, "-m", "pip", "uninstall", "-y", "transformers", "tokenizers", "torchvision", "flash-attn"])

    base_packages = [
        "transformers==4.53.2",
        "tokenizers>=0.21.0,<0.22.0",
        "datasets",
        "accelerate",
        "safetensors",
        "tqdm",
        "huggingface_hub",
    ]

    subprocess.check_call(
        [python, "-m", "pip", "install", "--no-cache-dir", "-U", *base_packages]
    )

    try:
        subprocess.check_call(
            [python, "-m", "pip", "install", "--no-cache-dir", "-U", "flash-attn", "--no-build-isolation"]
        )
    except subprocess.CalledProcessError as exc:
        print("flash-attn install failed; training can still run with fallback attention:", exc)

    print("Install done. Restart kernel/runtime now, then set INSTALL_DEPS = False and run training.")

# %%
# Dependency sanity check.
# Run this after restarting the kernel. It prints the real import error if Qwen3
# support is still broken in the active notebook environment.

CHECK_DEPS = True

if CHECK_DEPS:
    import importlib.util
    import sys
    import traceback

    print("Python executable:", sys.executable)

    try:
        import torch

        print("torch:", torch.__version__, torch.__file__)
        print("cuda available:", torch.cuda.is_available())
        if torch.cuda.is_available():
            print("gpu:", torch.cuda.get_device_name(0))
    except Exception:
        traceback.print_exc()

    try:
        import transformers

        print("transformers:", transformers.__version__, transformers.__file__)
        print("qwen3 module spec:", importlib.util.find_spec("transformers.models.qwen3"))
        from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM

        print("Qwen3ForCausalLM import OK:", Qwen3ForCausalLM)
    except Exception:
        print("Qwen3ForCausalLM import FAILED. Full root traceback:")
        traceback.print_exc()
        raise

import json
import math
import os
import random
import re
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset
from torch.nn.utils.rnn import pad_sequence
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


# %%
# =========================
# Config
# =========================

MODEL_ID = "Makrrr/Qwen3-1.7B-GSM8K-GRPO-verl"

DPO_DATA_FILE = os.getenv("DPO_DATA_FILE", "/root/dpo_pairs_clean.jsonl")
if not Path(DPO_DATA_FILE).exists():
    DPO_DATA_FILE = r"D:\math\full_dpo_backup_resume_20260526_004532\output\dpo_pairs_clean.jsonl"

OUTPUT_DIR = os.getenv("DPO_OUTPUT_DIR", "/root/qwen3-1.7b-gsm8k-dpo")
if os.name == "nt":
    OUTPUT_DIR = r"D:\math\output\qwen3-1.7b-gsm8k-dpo"

HF_TOKEN = (
    os.getenv("HF_TOKEN")
    or os.getenv("HUGGINGFACE_TOKEN")
    or os.getenv("HUGGING_FACE_HUB_TOKEN")
    or ""
)
PUSH_TO_HUB = False
HUB_MODEL_ID = "hai1710/Qwen3-1.7B-DPO"

SEED = 42
NUM_EPOCHS = 1
MAX_TRAIN_SAMPLES = None

MAX_PROMPT_TOKENS = 1024
MAX_LENGTH = 6144

PER_DEVICE_BATCH_SIZE = 1
GRADIENT_ACCUMULATION_STEPS = 8
LEARNING_RATE = 5e-7
WEIGHT_DECAY = 0.0
WARMUP_RATIO = 0.03
MAX_GRAD_NORM = 1.0
BETA = 0.1

LOG_EVERY_STEPS = 10
SAVE_EVERY_STEPS = 100
SAVE_TOTAL_LIMIT = 3

DTYPE = torch.bfloat16
ATTN_IMPL = "eager"  # use "flash_attention_2" only after Qwen3 imports cleanly
GRADIENT_CHECKPOINTING = True

RUN_DEV_EVAL = True
EVAL_BEFORE_TRAIN = False
EVAL_AFTER_EACH_EPOCH = True
DEV_MAX_SAMPLES_PER_SET = None
DEV_BATCH_SIZE = 4
DEV_MAX_NEW_TOKENS = 1536
DEV_TEMPERATURE = 0.0

AIME_DEV_DATASETS = {
    "aime24": [
        "math-ai/aime24",
        "Maxwell-Jia/AIME_2024",
        "HuggingFaceH4/aime_2024",
        "AI-MO/aimo-validation-aime",
    ],
    "aime25": [
        "math-ai/aime25",
        "MathArena/aime_2025",
        "test-time-compute/aime_2025",
    ],
}

random.seed(SEED)
torch.manual_seed(SEED)

print("DPO_DATA_FILE:", DPO_DATA_FILE)
print("OUTPUT_DIR:", OUTPUT_DIR)
print("NUM_EPOCHS:", NUM_EPOCHS)
print("BETA:", BETA)
print("RUN_DEV_EVAL:", RUN_DEV_EVAL)


# %%
# Load tokenizer and dataset.

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token

rows = []
with open(DPO_DATA_FILE, "r", encoding="utf-8") as f:
    for line in f:
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("prompt") and row.get("chosen") and row.get("rejected"):
            rows.append(row)

if MAX_TRAIN_SAMPLES is not None:
    rows = rows[:MAX_TRAIN_SAMPLES]

random.shuffle(rows)
print("Loaded DPO pairs:", len(rows))
print("First keys:", sorted(rows[0].keys()) if rows else None)


# %%
# AIME dev-set helpers.

def extract_boxed(text):
    matches = re.findall(r"\\boxed\s*\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", text or "")
    return matches[-1] if matches else None


def extract_answer(text):
    if not text:
        return ""
    matches = re.findall(r"(?i)(?:^|\n)\s*answer\s*:\s*(.+?)(?:\n|$)", str(text).strip(), flags=re.DOTALL)
    if matches:
        return matches[-1].strip()
    boxed = extract_boxed(str(text))
    if boxed is not None:
        return boxed.strip()
    numbers = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", str(text))
    return numbers[-1].strip() if numbers else ""


def latex_frac_to_plain(value):
    pattern = re.compile(r"\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}")
    while True:
        new_value = pattern.sub(r"(\1)/(\2)", value)
        if new_value == value:
            return value
        value = new_value


def normalize_answer(value):
    text = str(value or "").strip()
    text = extract_answer(text) if "Answer:" in text or "\\boxed" in text else text
    text = latex_frac_to_plain(text.strip().strip("$").strip())
    replacements = {
        "\\left": "",
        "\\right": "",
        "\\,": "",
        "\\!": "",
        "\\cdot": "*",
        "\\times": "*",
        "\\div": "/",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    text = text.replace(",", "")
    text = re.sub(r"\s+", "", text)
    return text.strip(".;:").lower()


def to_number(value):
    if not value:
        return None
    try:
        from fractions import Fraction

        return float(Fraction(value))
    except Exception:
        pass
    try:
        return float(value)
    except Exception:
        return None


def answers_match(prediction, ground_truth):
    pred = normalize_answer(extract_answer(prediction))
    gold = normalize_answer(ground_truth)
    if not pred or not gold:
        return False
    if pred == gold:
        return True
    pred_num = to_number(pred)
    gold_num = to_number(gold)
    if pred_num is not None and gold_num is not None:
        return math.isclose(pred_num, gold_num, rel_tol=1e-6, abs_tol=1e-6)
    return pred.replace("$", "") == gold.replace("$", "")


def pick_split(dataset_dict):
    for split_name in ("test", "validation", "eval", "train"):
        if split_name in dataset_dict:
            return dataset_dict[split_name], split_name
    first_name = next(iter(dataset_dict.keys()))
    return dataset_dict[first_name], first_name


def get_first_string(row, keys):
    for key in keys:
        value = row.get(key)
        if value is not None and str(value).strip():
            return str(value)
    return ""


def normalize_aime_row(row, idx, source_name):
    problem = get_first_string(row, ("question", "problem", "Problem", "Question", "prompt", "input"))
    answer = get_first_string(
        row,
        ("answer", "Answer", "ground_truth", "final_answer", "target", "solution", "Solution"),
    )
    if not problem or not answer:
        return None
    metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    problem_idx = metadata.get("problem_idx", row.get("problem_idx", row.get("id", row.get("ID", idx))))
    return {
        "id": f"{source_name}-{problem_idx}",
        "source": source_name,
        "problem_idx": problem_idx,
        "problem": problem,
        "answer": answer,
    }


def load_aime_dev_sets():
    dev_sets = {}
    if not RUN_DEV_EVAL:
        return dev_sets

    for label, candidates in AIME_DEV_DATASETS.items():
        loaded = None
        for dataset_name in candidates:
            try:
                dataset_dict = load_dataset(dataset_name)
                split, split_name = pick_split(dataset_dict)
                examples = []
                for idx, row in enumerate(split):
                    example = normalize_aime_row(dict(row), idx, dataset_name)
                    if example is not None:
                        examples.append(example)
                if DEV_MAX_SAMPLES_PER_SET is not None:
                    examples = examples[:DEV_MAX_SAMPLES_PER_SET]
                if examples:
                    loaded = examples
                    print(f"Loaded dev set {label}: {dataset_name}/{split_name}, samples={len(examples)}")
                    break
            except Exception as exc:
                print(f"Skip dev dataset {dataset_name}: {repr(exc)}")
        if loaded:
            dev_sets[label] = loaded
        else:
            print(f"WARNING: no usable dev set found for {label}")
    return dev_sets


def render_aime_prompt(problem):
    messages = [
        {
            "role": "user",
            "content": (
                "Solve the following AIME problem. "
                "Give the final answer as an integer from 000 to 999. "
                "Put the final answer on its own line after 'Answer:'.\n\n"
                f"{problem}"
            ),
        }
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


dev_sets = load_aime_dev_sets()


# %%
# Tokenization helpers.

def render_prompt(prompt_messages):
    text = tokenizer.apply_chat_template(
        prompt_messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) <= MAX_PROMPT_TOKENS:
        return text

    # Keep the tail of the user prompt when a prompt is too long.
    user_messages = [m for m in prompt_messages if m.get("role") == "user"]
    if not user_messages:
        kept = ids[-MAX_PROMPT_TOKENS:]
        return tokenizer.decode(kept, skip_special_tokens=True)

    last_user = dict(user_messages[-1])
    content_ids = tokenizer.encode(str(last_user.get("content", "")), add_special_tokens=False)
    last_user["content"] = tokenizer.decode(content_ids[-MAX_PROMPT_TOKENS:], skip_special_tokens=True)
    return tokenizer.apply_chat_template([last_user], tokenize=False, add_generation_prompt=True)


def encode_pair(row):
    prompt_text = render_prompt(row["prompt"])
    eos = tokenizer.eos_token or ""

    chosen_text = str(row["chosen"]) + eos
    rejected_text = str(row["rejected"]) + eos

    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    chosen_ids = tokenizer.encode(prompt_text + chosen_text, add_special_tokens=False)[:MAX_LENGTH]
    rejected_ids = tokenizer.encode(prompt_text + rejected_text, add_special_tokens=False)[:MAX_LENGTH]

    chosen_mask = [0] * len(chosen_ids)
    rejected_mask = [0] * len(rejected_ids)
    prompt_len_chosen = min(len(prompt_ids), len(chosen_ids))
    prompt_len_rejected = min(len(prompt_ids), len(rejected_ids))

    for i in range(prompt_len_chosen, len(chosen_ids)):
        chosen_mask[i] = 1
    for i in range(prompt_len_rejected, len(rejected_ids)):
        rejected_mask[i] = 1

    return {
        "id": row.get("id"),
        "chosen_input_ids": torch.tensor(chosen_ids, dtype=torch.long),
        "chosen_loss_mask": torch.tensor(chosen_mask, dtype=torch.bool),
        "rejected_input_ids": torch.tensor(rejected_ids, dtype=torch.long),
        "rejected_loss_mask": torch.tensor(rejected_mask, dtype=torch.bool),
    }


encoded = [encode_pair(row) for row in tqdm(rows, desc="Tokenizing")]
encoded = [
    item
    for item in encoded
    if item["chosen_loss_mask"].any() and item["rejected_loss_mask"].any()
]
print("Usable encoded pairs:", len(encoded))


# %%
# Collator.

def make_attention_mask(input_ids):
    return input_ids.ne(tokenizer.pad_token_id).long()


def collate_fn(items):
    chosen_ids = [x["chosen_input_ids"] for x in items]
    rejected_ids = [x["rejected_input_ids"] for x in items]
    chosen_masks = [x["chosen_loss_mask"] for x in items]
    rejected_masks = [x["rejected_loss_mask"] for x in items]

    all_ids = chosen_ids + rejected_ids
    all_masks = chosen_masks + rejected_masks

    input_ids = pad_sequence(all_ids, batch_first=True, padding_value=tokenizer.pad_token_id)
    loss_mask = pad_sequence(all_masks, batch_first=True, padding_value=0)
    attention_mask = make_attention_mask(input_ids)

    bsz = len(items)
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "loss_mask": loss_mask,
        "bsz": bsz,
    }


def batches(data, batch_size):
    for start in range(0, len(data), batch_size):
        yield data[start : start + batch_size]


# %%
# Load policy and reference model.

def load_model():
    try:
        return AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            torch_dtype=DTYPE,
            attn_implementation=ATTN_IMPL,
            trust_remote_code=True,
        )
    except Exception as exc:
        print("Flash attention unavailable, falling back to default attention:", repr(exc))
        return AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            torch_dtype=DTYPE,
            trust_remote_code=True,
        )


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

policy = load_model().to(device)
reference = load_model().to(device)
reference.eval()
for p in reference.parameters():
    p.requires_grad_(False)

if GRADIENT_CHECKPOINTING:
    policy.gradient_checkpointing_enable()
    policy.config.use_cache = False

policy.train()

trainable = sum(p.numel() for p in policy.parameters() if p.requires_grad)
total = sum(p.numel() for p in policy.parameters())
print(f"Trainable params: {trainable:,} / {total:,}")


# %%
# DPO loss helpers.

def sequence_logps(model, input_ids, attention_mask, loss_mask):
    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = outputs.logits[:, :-1, :]
    labels = input_ids[:, 1:]
    mask = loss_mask[:, 1:].float()

    log_probs = torch.log_softmax(logits, dim=-1)
    token_logps = torch.gather(log_probs, dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)
    return (token_logps * mask).sum(dim=-1)


def dpo_loss(policy_chosen, policy_rejected, ref_chosen, ref_rejected):
    pi_logratios = policy_chosen - policy_rejected
    ref_logratios = ref_chosen - ref_rejected
    logits = pi_logratios - ref_logratios
    losses = -F.logsigmoid(BETA * logits)
    chosen_rewards = BETA * (policy_chosen - ref_chosen).detach()
    rejected_rewards = BETA * (policy_rejected - ref_rejected).detach()
    return losses.mean(), chosen_rewards, rejected_rewards, logits.detach()


# %%
# Optimizer and scheduler.

steps_per_epoch = math.ceil(len(encoded) / PER_DEVICE_BATCH_SIZE / GRADIENT_ACCUMULATION_STEPS)
total_steps = max(1, steps_per_epoch * NUM_EPOCHS)
warmup_steps = int(total_steps * WARMUP_RATIO)

optimizer = torch.optim.AdamW(
    policy.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY,
    fused=torch.cuda.is_available(),
)

def lr_for_step(step):
    if step < warmup_steps and warmup_steps > 0:
        return LEARNING_RATE * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return LEARNING_RATE * 0.5 * (1.0 + math.cos(math.pi * progress))

print("Total optimizer steps:", total_steps)
print("Warmup steps:", warmup_steps)


# %%
# Save helpers.

output_dir = Path(OUTPUT_DIR)
output_dir.mkdir(parents=True, exist_ok=True)
metrics_path = output_dir / "dpo_metrics.jsonl"

def append_metrics(row):
    with metrics_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def save_checkpoint(step, final=False):
    name = "final" if final else f"step_{step}"
    ckpt_dir = output_dir / name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    policy.save_pretrained(ckpt_dir, safe_serialization=True, max_shard_size="4GB")
    tokenizer.save_pretrained(ckpt_dir)
    print("Saved:", ckpt_dir)

    if PUSH_TO_HUB:
        policy.push_to_hub(HUB_MODEL_ID, token=HF_TOKEN, commit_message=f"DPO {name}")
        tokenizer.push_to_hub(HUB_MODEL_ID, token=HF_TOKEN, commit_message=f"DPO {name}")


dev_metrics_path = output_dir / "dev_metrics.jsonl"


def safe_name(value):
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(value)).strip("_")


def append_dev_metrics(row):
    with dev_metrics_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


@torch.no_grad()
def evaluate_aime_dev(model, step, tag):
    if not RUN_DEV_EVAL or not dev_sets:
        return {}

    was_training = model.training
    old_use_cache = getattr(model.config, "use_cache", None)
    model.eval()
    if old_use_cache is not None:
        model.config.use_cache = True
    model.generation_config.do_sample = False
    model.generation_config.temperature = 1.0
    model.generation_config.top_p = 1.0
    model.generation_config.top_k = 50

    all_metrics = {}
    for label, examples in dev_sets.items():
        predictions_path = output_dir / f"dev_predictions_{safe_name(tag)}_{safe_name(label)}.jsonl"
        correct = 0
        total = 0

        with predictions_path.open("w", encoding="utf-8") as f:
            original_padding_side = tokenizer.padding_side
            tokenizer.padding_side = "left"
            try:
                for start in tqdm(range(0, len(examples), DEV_BATCH_SIZE), desc=f"Eval {label}"):
                    batch_examples = examples[start : start + DEV_BATCH_SIZE]
                    prompt_texts = [render_aime_prompt(example["problem"]) for example in batch_examples]
                    inputs = tokenizer(
                        prompt_texts,
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=MAX_PROMPT_TOKENS,
                    )
                    inputs = {k: v.to(device) for k, v in inputs.items()}

                    do_sample = DEV_TEMPERATURE > 0
                    generation_kwargs = {
                        "max_new_tokens": DEV_MAX_NEW_TOKENS,
                        "do_sample": do_sample,
                        "pad_token_id": tokenizer.pad_token_id,
                        "eos_token_id": tokenizer.eos_token_id,
                    }
                    if do_sample:
                        generation_kwargs["temperature"] = DEV_TEMPERATURE

                    generated = model.generate(**inputs, **generation_kwargs)
                    prompt_len = inputs["input_ids"].shape[1]

                    for example, output_ids in zip(batch_examples, generated):
                        completion = tokenizer.decode(output_ids[prompt_len:], skip_special_tokens=True)
                        prediction = extract_answer(completion)
                        is_correct = answers_match(prediction, example["answer"]) or answers_match(
                            completion,
                            example["answer"],
                        )

                        correct += int(is_correct)
                        total += 1
                        f.write(
                            json.dumps(
                                {
                                    **example,
                                    "step": step,
                                    "tag": tag,
                                    "prediction": prediction,
                                    "correct": bool(is_correct),
                                    "completion": completion,
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
            finally:
                tokenizer.padding_side = original_padding_side

        accuracy = correct / max(1, total)
        metrics = {
            "step": step,
            "tag": tag,
            "dev_set": label,
            "correct": correct,
            "total": total,
            "accuracy": accuracy,
            "predictions_file": str(predictions_path),
            "created_at": time.time(),
        }
        append_dev_metrics(metrics)
        all_metrics[label] = metrics
        print(f"Dev {label}: {correct}/{total} = {accuracy:.4f}")

    if old_use_cache is not None:
        model.config.use_cache = old_use_cache
    if was_training:
        model.train()
    torch.cuda.empty_cache()
    return all_metrics


# %%
# Preflight one batch.

sample_batch = collate_fn(encoded[:PER_DEVICE_BATCH_SIZE])
sample_batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in sample_batch.items()}
with torch.no_grad():
    logps = sequence_logps(policy, sample_batch["input_ids"], sample_batch["attention_mask"], sample_batch["loss_mask"])
print("Preflight logps shape:", tuple(logps.shape))
torch.cuda.empty_cache()

if EVAL_BEFORE_TRAIN:
    evaluate_aime_dev(policy, step=0, tag="before_train")


# %%
# Train.

global_step = 0
micro_step = 0
start_time = time.time()
rolling = []

for epoch in range(NUM_EPOCHS):
    random.shuffle(encoded)
    pbar = tqdm(list(batches(encoded, PER_DEVICE_BATCH_SIZE)), desc=f"Epoch {epoch + 1}/{NUM_EPOCHS}")

    optimizer.zero_grad(set_to_none=True)
    for batch_items in pbar:
        batch = collate_fn(batch_items)
        batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
        bsz = batch["bsz"]

        with torch.no_grad():
            ref_logps = sequence_logps(
                reference,
                batch["input_ids"],
                batch["attention_mask"],
                batch["loss_mask"],
            )

        policy_logps = sequence_logps(
            policy,
            batch["input_ids"],
            batch["attention_mask"],
            batch["loss_mask"],
        )

        policy_chosen = policy_logps[:bsz]
        policy_rejected = policy_logps[bsz:]
        ref_chosen = ref_logps[:bsz]
        ref_rejected = ref_logps[bsz:]

        loss, chosen_rewards, rejected_rewards, margin = dpo_loss(
            policy_chosen,
            policy_rejected,
            ref_chosen,
            ref_rejected,
        )
        (loss / GRADIENT_ACCUMULATION_STEPS).backward()
        micro_step += 1

        rolling.append(
            {
                "loss": float(loss.detach().cpu()),
                "reward_chosen": float(chosen_rewards.mean().cpu()),
                "reward_rejected": float(rejected_rewards.mean().cpu()),
                "reward_margin": float((chosen_rewards - rejected_rewards).mean().cpu()),
                "logit_margin": float(margin.mean().cpu()),
                "accuracy": float((margin > 0).float().mean().cpu()),
            }
        )

        if micro_step % GRADIENT_ACCUMULATION_STEPS == 0:
            lr = lr_for_step(global_step)
            for group in optimizer.param_groups:
                group["lr"] = lr

            torch.nn.utils.clip_grad_norm_(policy.parameters(), MAX_GRAD_NORM)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1

            if global_step % LOG_EVERY_STEPS == 0:
                avg = {k: sum(x[k] for x in rolling) / len(rolling) for k in rolling[0]}
                elapsed = max(1e-9, time.time() - start_time)
                row = {
                    "step": global_step,
                    "epoch": epoch + 1,
                    "lr": lr,
                    "pairs_seen": micro_step * PER_DEVICE_BATCH_SIZE,
                    "pairs_per_hour": micro_step * PER_DEVICE_BATCH_SIZE / elapsed * 3600,
                    **avg,
                }
                append_metrics(row)
                pbar.set_postfix(
                    {
                        "loss": round(row["loss"], 4),
                        "acc": round(row["accuracy"], 3),
                        "margin": round(row["reward_margin"], 4),
                        "lr": f"{lr:.1e}",
                    }
                )
                rolling.clear()

            if global_step % SAVE_EVERY_STEPS == 0:
                save_checkpoint(global_step, final=False)

    if EVAL_AFTER_EACH_EPOCH:
        evaluate_aime_dev(policy, step=global_step, tag=f"epoch_{epoch + 1}")

save_checkpoint(global_step, final=True)
print("Training complete. Final step:", global_step)
