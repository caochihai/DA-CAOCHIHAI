# ================================================================
# NOTEBOOK HUAN LUYEN GAME24 - STAGE 2 GRPO
# ================================================================
# Cach dung:
# 1. Mo file nay nhu notebook hoac copy tung block %% vao notebook.
# 2. Chay theo thu tu CELL 1 -> CELL 12.
# 3. Dataset mac dinh:
#      hai1710/game24_GRPO_Qwen2.5_7B
#
# Muc tieu:
# - Khoi dau tu checkpoint SFT / LoRA stage 1.
# - Generate nhieu completion moi prompt.
# - Cham reward Game24: dung 24, dung 4 so, format hop le, close-to-24.
# - Toi uu bang GRPO voi KL nhe.
# ================================================================


%%
# ----------------------------------------------------------------
# CELL 1: CAI THU VIEN
# Chay 1 lan, restart kernel, roi chay tiep tu CELL 2.
# ----------------------------------------------------------------
!pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git" -q
!pip install --no-deps trl peft accelerate bitsandbytes -q
!pip install datasets huggingface_hub matplotlib -q
print("Cai xong. Hay restart kernel roi chay tiep tu CELL 2.")


%%
# ----------------------------------------------------------------
# CELL 2: CAU HINH TRUNG TAM
# ----------------------------------------------------------------
import os

# Model
# Train stage 2 GRPO directly from the base model, without a stage-1 SFT checkpoint.
BASE_MODEL = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
USE_STAGE1_MODEL = False

MAX_SEQ_LENGTH = 768
LOAD_IN_4BIT = True

# LoRA / QLoRA
LORA_R = 32
LORA_ALPHA = 32
LORA_DROPOUT = 0

# Dataset stage 2
HF_DATASET_ID = "hai1710/game24_GRPO_Qwen2.5_7B"
TRAIN_SPLIT = "train"
DEV_SPLIT = "dev"

# Local fallback paths, useful if you want to debug without HuggingFace.
TRAIN_JSONL = r"D:\DATN\traning_data\game24\stage2_train_3k.jsonl"
DEV_JSONL = r"D:\DATN\traning_data\game24\stage2_dev_300.jsonl"
USE_LOCAL_DATASET = False

# GRPO
OUTPUT_DIR = "./game24_grpo_checkpoints"
BACKUP_DIR = "./game24_grpo_backup"
LOSS_LOG_PATH = "./game24_grpo_log.csv"

NUM_EPOCHS = 2
MAX_STEPS = -1             # Dat -1 neu muon train het epoch.
PER_DEVICE_BATCH = 8
GRAD_ACCUM = 4
NUM_GENERATIONS = 8        # Group size. Dung 8 de tan dung VRAM va hoc RL on dinh hon.
MAX_PROMPT_LENGTH = 256
MAX_COMPLETION_LENGTH = 256
LR = 5e-6
WARMUP_RATIO = 0.05
BETA = 0.03                 # KL penalty nhe.
SAVE_STEPS = 50
LOGGING_STEPS = 10
EVAL_STEPS = 20

# Generation for GRPO rollout
TEMPERATURE = 0.9
TOP_P = 0.95

# HuggingFace output
PUSH_TO_HUB = True
HF_REPO_NAME = "hai1710/Deepseek-Distill-7B-Game24-GRPO"

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(BACKUP_DIR, exist_ok=True)

print("Config loaded")
print(f"  model source       : {BASE_MODEL}")
print(f"  dataset repo       : {HF_DATASET_ID}" if not USE_LOCAL_DATASET else "  dataset source     : local JSONL")
print(f"  train split/path   : {TRAIN_SPLIT if not USE_LOCAL_DATASET else TRAIN_JSONL}")
print(f"  dev split/path     : {DEV_SPLIT if not USE_LOCAL_DATASET else DEV_JSONL}")
print(f"  group size         : {NUM_GENERATIONS}")
print(f"  effective batch    : {PER_DEVICE_BATCH * GRAD_ACCUM}")
print(f"  output dir         : {OUTPUT_DIR}")


%%
# ----------------------------------------------------------------
# CELL 3: LOGIN HUGGINGFACE
# Neu khong push/load private repo, co the de hf_token = None.
# ----------------------------------------------------------------
import getpass
from huggingface_hub import login

USE_HF_LOGIN = True

hf_token = None
if USE_HF_LOGIN:
    hf_token = getpass.getpass("Nhap HuggingFace token: ")
    login(token=hf_token)
    print("Da login HuggingFace.")
else:
    print("Bo qua HuggingFace login.")


%%
# ----------------------------------------------------------------
# CELL 4: PREFLIGHT CHECK
# ----------------------------------------------------------------
import json
import shutil
import torch
from datasets import load_dataset

print("=" * 70)
print("PREFLIGHT CHECK")
print("=" * 70)

all_ok = True

if torch.cuda.is_available():
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"GPU : {gpu_name}")
    print(f"VRAM: {vram_gb:.1f} GB")
    if vram_gb < 24:
        print("WARN: VRAM < 24GB, nen giam PER_DEVICE_BATCH hoac NUM_GENERATIONS.")
else:
    print("ERROR: Khong thay GPU CUDA.")
    all_ok = False

if USE_LOCAL_DATASET:
    for path in [TRAIN_JSONL, DEV_JSONL]:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                n = sum(1 for line in f if line.strip())
            print(f"Dataset OK: {path} | {n:,} lines")
        else:
            print(f"ERROR: Khong thay dataset: {path}")
            all_ok = False
else:
    try:
        ds_train = load_dataset(HF_DATASET_ID, split=TRAIN_SPLIT, token=hf_token)
        print(f"Dataset train OK: {HF_DATASET_ID}/{TRAIN_SPLIT} | {len(ds_train):,} rows")
        try:
            ds_dev = load_dataset(HF_DATASET_ID, split=DEV_SPLIT, token=hf_token)
        except Exception:
            DEV_SPLIT = "validation"
            ds_dev = load_dataset(HF_DATASET_ID, split=DEV_SPLIT, token=hf_token)
        print(f"Dataset dev OK  : {HF_DATASET_ID}/{DEV_SPLIT} | {len(ds_dev):,} rows")
        for col in ["prompt", "numbers", "target", "difficulty", "reference_expr"]:
            if col not in ds_train.column_names:
                print(f"ERROR: Thieu cot '{col}' trong train split.")
                all_ok = False
    except Exception as e:
        print(f"ERROR: Khong load duoc dataset HF: {e}")
        all_ok = False

free_gb = shutil.disk_usage(".").free / 1e9
print(f"Disk free: {free_gb:.1f} GB")
if free_gb < 30:
    print("WARN: Disk con it hon 30GB.")

if not all_ok:
    raise RuntimeError("Preflight failed. Sua loi truoc khi train.")

print("Tat ca dieu kien co ban da OK.")


%%
# ----------------------------------------------------------------
# CELL 5: LOAD DATASET VA FORMAT PROMPT
# ----------------------------------------------------------------
from datasets import load_dataset

if USE_LOCAL_DATASET:
    raw_ds = load_dataset(
        "json",
        data_files={
            "train": TRAIN_JSONL,
            "dev": DEV_JSONL,
        },
    )
    train_dataset = raw_ds["train"]
    dev_dataset = raw_ds["dev"]
else:
    train_dataset = load_dataset(HF_DATASET_ID, split=TRAIN_SPLIT, token=hf_token)
    try:
        dev_dataset = load_dataset(HF_DATASET_ID, split=DEV_SPLIT, token=hf_token)
    except Exception:
        DEV_SPLIT = "validation"
        dev_dataset = load_dataset(HF_DATASET_ID, split=DEV_SPLIT, token=hf_token)

SYSTEM_PROMPT = (
    "You are a mathematical reasoning assistant. "
    "Solve Game 24 puzzles. Use each given number exactly once. "
    "Think briefly inside <thought> tags, then put only the final expression inside <answer> tags."
)

def build_grpo_prompt(example):
    return {
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": example["prompt"]},
        ],
        "numbers": example["numbers"],
        "target": example["target"],
        "difficulty": example["difficulty"],
        "reference_expr": example["reference_expr"],
    }

train_dataset = train_dataset.map(build_grpo_prompt, remove_columns=train_dataset.column_names)
dev_dataset = dev_dataset.map(build_grpo_prompt, remove_columns=dev_dataset.column_names)

print(train_dataset)
print(dev_dataset)
print("\nPreview prompt:")
print(train_dataset[0]["prompt"])


%%
# ----------------------------------------------------------------
# CELL 6: LOAD MODEL + LORA
# ----------------------------------------------------------------
import torch
from unsloth import FastLanguageModel, PatchFastRL

PatchFastRL("GRPO", FastLanguageModel)

model_name = BASE_MODEL

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=model_name,
    max_seq_length=MAX_SEQ_LENGTH,
    load_in_4bit=LOAD_IN_4BIT,
    dtype=torch.bfloat16,
    token=hf_token,
)

if hasattr(model, "peft_config") and len(getattr(model, "peft_config", {})) > 0:
    print("Detected existing PEFT/LoRA adapter. Continue training this adapter.")
else:
    model = FastLanguageModel.get_peft_model(
        model,
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42,
        use_rslora=True,
    )

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())
print(f"Loaded model: {model_name}")
print(f"Trainable params: {trainable/1e6:.1f}M / {total/1e6:.1f}M")
print(f"VRAM allocated: {torch.cuda.memory_allocated()/1e9:.1f} GB")


%%
# ----------------------------------------------------------------
# CELL 7: REWARD FUNCTIONS GAME24
# ----------------------------------------------------------------
import ast
import math
import operator
import re
from collections import Counter
from fractions import Fraction

ALLOWED_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}

def safe_fraction_eval(expr: str) -> Fraction:
    tree = ast.parse(expr, mode="eval")

    def visit(node):
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return Fraction(str(node.value))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -visit(node.operand)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
            return visit(node.operand)
        if isinstance(node, ast.BinOp) and type(node.op) in ALLOWED_BINOPS:
            left = visit(node.left)
            right = visit(node.right)
            if isinstance(node.op, ast.Div) and right == 0:
                raise ZeroDivisionError("division by zero")
            return ALLOWED_BINOPS[type(node.op)](left, right)
        raise ValueError(f"unsupported node: {ast.dump(node)}")

    return visit(tree)

def extract_numbers_from_expr(expr: str) -> list[int]:
    tree = ast.parse(expr, mode="eval")
    nums = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            value = Fraction(str(node.value))
            if value.denominator != 1:
                raise ValueError("non-integer literal")
            nums.append(int(value))
    return nums

def completion_to_text(completion) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list):
        # Chat format: [{"role": "assistant", "content": "..."}]
        return "".join(str(x.get("content", "")) if isinstance(x, dict) else str(x) for x in completion)
    if isinstance(completion, dict):
        return str(completion.get("content", ""))
    return str(completion)

def extract_answer_expr(text: str) -> str | None:
    match = re.search(r"<answer>\s*(.*?)\s*</answer>", text, flags=re.IGNORECASE | re.DOTALL)
    if match:
        answer = match.group(1).strip()
    else:
        # Fallback: lay dong cuoi co dau =
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        answer = next((line for line in reversed(lines) if "=" in line), lines[-1] if lines else "")

    if not answer:
        return None
    expr = answer.split("=", 1)[0].strip() if "=" in answer else answer.strip()
    expr = expr.replace("^", "**")
    expr = re.sub(r"[^0-9\+\-\*/\(\)\.\s]", "", expr).strip()
    return expr or None

def game24_single_reward(text: str, numbers: list[int], target: int = 24) -> float:
    reward = 0.0

    has_thought = bool(re.search(r"<thought>.*?</thought>", text, flags=re.IGNORECASE | re.DOTALL))
    has_answer = bool(re.search(r"<answer>.*?</answer>", text, flags=re.IGNORECASE | re.DOTALL))
    if has_answer:
        reward += 0.05
    if has_thought:
        reward += 0.02

    expr = extract_answer_expr(text)
    if expr is None:
        return -1.0

    try:
        used = extract_numbers_from_expr(expr)
        if Counter(used) != Counter(numbers):
            return -0.7

        value = safe_fraction_eval(expr)
        diff = abs(float(value) - float(target))

        if value == Fraction(target, 1):
            reward += 1.0
        else:
            # Smooth shaping: cang gan 24 cang tot, nhung khong lan at exact reward.
            reward += max(0.0, 0.25 * (1.0 - diff / 24.0))
            reward -= min(0.5, diff / 24.0)

        # Khuyen khich cau tra loi gon, tranh rambling.
        if len(text) <= 700:
            reward += 0.03
        elif len(text) > 1200:
            reward -= 0.10

        return float(max(-1.0, min(1.2, reward)))
    except Exception:
        return -1.0

def game24_reward_func(completions, numbers=None, target=None, **kwargs):
    rewards = []
    for i, completion in enumerate(completions):
        text = completion_to_text(completion)
        nums = numbers[i] if numbers is not None else []
        tgt = target[i] if target is not None else 24
        rewards.append(game24_single_reward(text, nums, tgt))
    return rewards

def format_reward_func(completions, **kwargs):
    rewards = []
    for completion in completions:
        text = completion_to_text(completion)
        ok = bool(re.search(r"<thought>.*?</thought>.*<answer>.*?</answer>", text, re.I | re.S))
        rewards.append(0.1 if ok else -0.1)
    return rewards

print("Reward functions ready.")
sample_text = "<thought>8 * 3 = 24</thought><answer>8 * 3 * (4 - 3) = 24</answer>"
print("Sample reward:", game24_single_reward(sample_text, [3, 3, 4, 8], 24))


%%
# ----------------------------------------------------------------
# CELL 8: LOG CALLBACK
# ----------------------------------------------------------------
import csv
from transformers import TrainerCallback

class CSVLoggerCallback(TrainerCallback):
    def __init__(self, path):
        self.path = path
        with open(self.path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                "step",
                "epoch",
                "loss",
                "reward",
                "reward_std",
                "kl",
                "learning_rate",
            ])

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                state.global_step,
                round(state.epoch, 4) if state.epoch is not None else "",
                logs.get("loss", ""),
                logs.get("reward", logs.get("rewards/mean", "")),
                logs.get("reward_std", logs.get("rewards/std", "")),
                logs.get("kl", logs.get("kl_mean", "")),
                logs.get("learning_rate", ""),
            ])
            f.flush()

csv_logger = CSVLoggerCallback(LOSS_LOG_PATH)
print(f"Log file: {LOSS_LOG_PATH}")


%%
# ----------------------------------------------------------------
# CELL 9: KHOI TAO GRPO TRAINER
# ----------------------------------------------------------------
from trl import GRPOConfig, GRPOTrainer

training_args = GRPOConfig(
    output_dir=OUTPUT_DIR,
    num_train_epochs=NUM_EPOCHS,
    max_steps=MAX_STEPS,
    learning_rate=LR,
    warmup_ratio=WARMUP_RATIO,
    lr_scheduler_type="cosine",
    optim="adamw_8bit",
    bf16=True,
    fp16=False,
    per_device_train_batch_size=PER_DEVICE_BATCH,
    per_device_eval_batch_size=PER_DEVICE_BATCH,
    gradient_accumulation_steps=GRAD_ACCUM,
    num_generations=NUM_GENERATIONS,
    max_prompt_length=MAX_PROMPT_LENGTH,
    max_completion_length=MAX_COMPLETION_LENGTH,
    temperature=TEMPERATURE,
    top_p=TOP_P,
    beta=BETA,
    logging_steps=LOGGING_STEPS,
    save_steps=SAVE_STEPS,
    save_strategy="steps",
    save_total_limit=4,
    eval_strategy="steps",
    eval_steps=EVAL_STEPS,
    report_to="none",
    remove_unused_columns=False,
    push_to_hub=PUSH_TO_HUB,
    hub_model_id=HF_REPO_NAME if PUSH_TO_HUB else None,
    hub_token=hf_token if PUSH_TO_HUB else None,
    seed=42,
)

trainer = GRPOTrainer(
    model=model,
    processing_class=tokenizer,
    reward_funcs=[game24_reward_func, format_reward_func],
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=dev_dataset,
    callbacks=[csv_logger],
)

print("GRPOTrainer ready.")
print(f"Train samples: {len(train_dataset):,}")
print(f"Dev samples  : {len(dev_dataset):,}")
print(f"Max steps    : {MAX_STEPS}")


%%
# ----------------------------------------------------------------
# CELL 10: TRAIN GRPO
# ----------------------------------------------------------------
print("=" * 70)
print("START GRPO TRAINING")
print("=" * 70)
print(f"VRAM before train: {torch.cuda.memory_allocated()/1e9:.1f} GB")

trainer_stats = trainer.train()

print("\nGRPO training done.")
print(f"Train runtime: {trainer_stats.metrics.get('train_runtime', 0)/60:.1f} minutes")
print(f"Final train loss: {trainer_stats.metrics.get('train_loss', 'n/a')}")
print(f"VRAM peak: {torch.cuda.max_memory_allocated()/1e9:.1f} GB")


%%
# ----------------------------------------------------------------
# CELL 11: QUICK EVAL GENERATION
# ----------------------------------------------------------------
from unsloth import FastLanguageModel

FastLanguageModel.for_inference(model)

def generate_one(example, max_new_tokens=256):
    messages = example["prompt"]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([text], return_tensors="pt").to("cuda")
    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        temperature=0.7,
        top_p=0.9,
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id,
    )
    decoded = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return decoded

for idx in range(min(5, len(dev_dataset))):
    ex = dev_dataset[idx]
    pred = generate_one(ex)
    reward = game24_single_reward(pred, ex["numbers"], ex["target"])
    print("=" * 60)
    print(ex["prompt"][-1]["content"])
    print("PRED:")
    print(pred)
    print("REWARD:", reward)


%%
# ----------------------------------------------------------------
# CELL 12: SAVE / BACKUP / PUSH
# ----------------------------------------------------------------
import shutil

lora_backup = os.path.join(BACKUP_DIR, "grpo_lora_adapter")
model.save_pretrained(lora_backup)
tokenizer.save_pretrained(lora_backup)

if os.path.exists(LOSS_LOG_PATH):
    shutil.copy(LOSS_LOG_PATH, os.path.join(BACKUP_DIR, "game24_grpo_log.csv"))

print(f"Saved LoRA adapter: {lora_backup}")
print(f"Saved log backup  : {BACKUP_DIR}")

if PUSH_TO_HUB:
    model.push_to_hub(HF_REPO_NAME + "-lora", token=hf_token)
    tokenizer.push_to_hub(HF_REPO_NAME + "-lora", token=hf_token)
    print(f"Pushed LoRA: https://huggingface.co/{HF_REPO_NAME}-lora")
else:
    print("PUSH_TO_HUB=False, skip hub upload.")

print("GRPO pipeline complete.")
