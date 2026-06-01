# ================================================================
# NOTEBOOK HUAN LUYEN PROOFWRITER - SFT
# ================================================================
# Cach dung:
# 1. Mo file nay nhu notebook hoac copy tung block %% vao notebook.
# 2. Chay theo thu tu CELL 1 -> CELL 12.
# 3. Dataset local mac dinh:
#      hai1710/Proofwrite-3k
#
# Model:
# - Base: deepseek-ai/DeepSeek-R1-Distill-Qwen-7B
# - Output HF: hai1710/Deepseek-Distill-7B-ProofWriter-sft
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
BASE_MODEL = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
MAX_SEQ_LENGTH = 1024
MAX_COMPLETION_LENGTH = 768
LOAD_IN_4BIT = True

# LoRA / QLoRA
LORA_R = 32
LORA_ALPHA = 16
LORA_DROPOUT = 0

# Dataset ProofWriter
HF_DATASET_ID = "hai1710/Proofwrite-3k"
TRAIN_SPLIT = "train"
DEV_SPLIT = "dev"

# Local fallback paths, useful if you want to debug without HuggingFace.
TRAIN_JSONL = r"D:\DATN\traning_data\ProofWriter\data\train.jsonl"
DEV_JSONL = r"D:\DATN\traning_data\ProofWriter\data\dev.jsonl"
USE_LOCAL_DATASET = False

# Training
OUTPUT_DIR = "./proofwriter_sft_checkpoints"
BACKUP_DIR = "./proofwriter_sft_backup"
LOSS_LOG_PATH = "./proofwriter_sft_log.csv"

NUM_EPOCHS = 2
BATCH_SIZE = 16
GRAD_ACCUM = 2
LR = 2e-4
WARMUP_RATIO = 0.05
PACKING = True
EVAL_STEPS = 25
SAVE_STEPS = 25
LOGGING_STEPS = 10

# HuggingFace output
PUSH_TO_HUB = True
HF_REPO_NAME = "hai1710/Deepseek-Distill-7B-ProofWriter-sft"

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(BACKUP_DIR, exist_ok=True)

print("Config loaded")
print(f"  base model       : {BASE_MODEL}")
print(f"  dataset repo     : {HF_DATASET_ID}" if not USE_LOCAL_DATASET else "  dataset source   : local JSONL")
print(f"  train split/path : {TRAIN_SPLIT if not USE_LOCAL_DATASET else TRAIN_JSONL}")
print(f"  dev split/path   : {DEV_SPLIT if not USE_LOCAL_DATASET else DEV_JSONL}")
print(f"  max seq length   : {MAX_SEQ_LENGTH:,}")
print(f"  max output length: {MAX_COMPLETION_LENGTH:,}")
print(f"  effective batch  : {BATCH_SIZE * GRAD_ACCUM}")
print(f"  epochs           : {NUM_EPOCHS}")
print(f"  output repo      : {HF_REPO_NAME}")


%%
# ----------------------------------------------------------------
# CELL 3: LOGIN HUGGINGFACE
# Uu tien doc token tu env: HF_TOKEN hoac HUGGINGFACE_TOKEN.
# Neu khong co, notebook se hoi token bang getpass.
# ----------------------------------------------------------------
import getpass
from huggingface_hub import login

def load_env_file(path=".env"):
    if not os.path.exists(path):
        return
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))

load_env_file()

hf_token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
if not hf_token:
    hf_token = getpass.getpass("Nhap HuggingFace token: ")

login(token=hf_token)
print("Da login HuggingFace.")


%%
# ----------------------------------------------------------------
# CELL 4: PREFLIGHT CHECK
# ----------------------------------------------------------------
import json
import shutil
import torch
from datasets import load_dataset
from huggingface_hub import HfApi, hf_hub_download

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
        print("WARN: VRAM < 24GB, can giam BATCH_SIZE hoac MAX_SEQ_LENGTH.")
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
        for col in ["instruction", "output"]:
            if col not in ds_train.column_names:
                print(f"ERROR: Thieu cot '{col}' trong train split.")
                all_ok = False
    except Exception as e:
        print(f"ERROR: Khong load duoc dataset HF: {e}")
        all_ok = False

try:
    hf_hub_download(repo_id=BASE_MODEL, filename="config.json", token=hf_token)
    print(f"Base model OK: {BASE_MODEL}")
except Exception as e:
    print(f"ERROR: Khong truy cap duoc base model: {e}")
    all_ok = False

try:
    api = HfApi()
    api.repo_info(repo_id=HF_REPO_NAME, token=hf_token)
    print(f"Output repo da ton tai: {HF_REPO_NAME}")
except Exception:
    print(f"Output repo chua co hoac private chua truy cap duoc. Trainer se tao khi push: {HF_REPO_NAME}")

free_gb = shutil.disk_usage(".").free / 1e9
print(f"Disk free: {free_gb:.1f} GB")
if free_gb < 40:
    print("WARN: Disk con it hon 40GB.")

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
    "You are a logical reasoning assistant. Solve ProofWriter-style tasks. "
    "Use the provided context and rules only. Reason step by step inside <thought> tags, "
    "then give the final label inside <answer> tags."
)

def format_prompt(example):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": example["instruction"]},
        {"role": "assistant", "content": example["output"]},
    ]
    return {"text": tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)}

print(train_dataset)
print(dev_dataset)
print("Columns:", train_dataset.column_names)
print("Raw preview:")
print(train_dataset[0]["instruction"][:500])


%%
# ----------------------------------------------------------------
# CELL 6: LOAD MODEL + TOKENIZER
# ----------------------------------------------------------------
import torch
from unsloth import FastLanguageModel

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=BASE_MODEL,
    max_seq_length=MAX_SEQ_LENGTH,
    load_in_4bit=LOAD_IN_4BIT,
    dtype=torch.bfloat16,
    token=hf_token,
)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

print(f"Loaded: {BASE_MODEL}")
print(f"VRAM allocated: {torch.cuda.memory_allocated()/1e9:.1f} GB")


%%
# ----------------------------------------------------------------
# CELL 7: GAN LORA ADAPTER
# ----------------------------------------------------------------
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

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())
print(f"LoRA ready: trainable {trainable/1e6:.1f}M / {total/1e6:.1f}M")
print(f"VRAM allocated: {torch.cuda.memory_allocated()/1e9:.1f} GB")


%%
# ----------------------------------------------------------------
# CELL 8: FORMAT DATASET SAU KHI CO TOKENIZER
# ----------------------------------------------------------------
train_dataset = train_dataset.map(format_prompt, batched=False)
dev_dataset = dev_dataset.map(format_prompt, batched=False)

print("Dataset formatted.")
print(f"Train: {len(train_dataset):,} | Dev: {len(dev_dataset):,}")
print("Text preview:")
print(train_dataset[0]["text"][:800])


%%
# ----------------------------------------------------------------
# CELL 9: LOSS CALLBACK + TRAINER
# ----------------------------------------------------------------
import csv
from trl import SFTTrainer, SFTConfig
from transformers import TrainerCallback

class LossLoggerCallback(TrainerCallback):
    def __init__(self, path):
        self.path = path
        with open(path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["step", "epoch", "train_loss", "eval_loss", "learning_rate"])

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        train_loss = logs.get("loss", "")
        eval_loss = logs.get("eval_loss", "")
        learning_rate = logs.get("learning_rate", "")
        if train_loss == "" and eval_loss == "" and learning_rate == "":
            return
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                state.global_step,
                round(state.epoch, 4) if state.epoch is not None else "",
                train_loss,
                eval_loss,
                learning_rate,
            ])
            f.flush()

loss_callback = LossLoggerCallback(LOSS_LOG_PATH)

training_args = SFTConfig(
    output_dir=OUTPUT_DIR,
    num_train_epochs=NUM_EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRAD_ACCUM,
    learning_rate=LR,
    lr_scheduler_type="cosine",
    warmup_ratio=WARMUP_RATIO,
    optim="adamw_8bit",
    fp16=False,
    bf16=True,
    max_seq_length=MAX_SEQ_LENGTH,
    dataset_text_field="text",
    packing=PACKING,
    eval_strategy="steps",
    eval_steps=EVAL_STEPS,
    save_strategy="steps",
    save_steps=SAVE_STEPS,
    save_total_limit=5,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,
    logging_steps=LOGGING_STEPS,
    report_to="none",
    push_to_hub=PUSH_TO_HUB,
    hub_model_id=HF_REPO_NAME + "-lora",
    hub_strategy="checkpoint",
    hub_token=hf_token,
    seed=42,
)

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=train_dataset,
    eval_dataset=dev_dataset,
    args=training_args,
    callbacks=[loss_callback],
)

steps_per_epoch_raw = len(train_dataset) // (BATCH_SIZE * GRAD_ACCUM)
print("Trainer ready.")
print(f"Effective batch: {BATCH_SIZE * GRAD_ACCUM}")
print(f"Raw steps/epoch: ~{steps_per_epoch_raw}")
print(f"Log/eval/save  : {LOGGING_STEPS}/{EVAL_STEPS}/{SAVE_STEPS}")


%%
# ----------------------------------------------------------------
# CELL 10: TRAIN
# ----------------------------------------------------------------
print("=" * 70)
print("START PROOFWRITER SFT")
print("=" * 70)
print(f"VRAM before train: {torch.cuda.memory_allocated()/1e9:.1f} GB")

trainer_stats = trainer.train()

print("Training done.")
print(f"Training loss: {trainer_stats.training_loss:.4f}")
print(f"Runtime      : {trainer_stats.metrics.get('train_runtime', 0)/60:.1f} minutes")
print(f"VRAM peak    : {torch.cuda.max_memory_allocated()/1e9:.1f} GB")


%%
# ----------------------------------------------------------------
# CELL 11: BACKUP LOCAL
# ----------------------------------------------------------------
import os
import shutil

lora_backup = os.path.join(BACKUP_DIR, "proofwriter_lora_adapter")
merged_path = os.path.join(BACKUP_DIR, "proofwriter_merged_16bit")

model.save_pretrained(lora_backup)
tokenizer.save_pretrained(lora_backup)

if os.path.exists(LOSS_LOG_PATH):
    shutil.copy(LOSS_LOG_PATH, os.path.join(BACKUP_DIR, "proofwriter_sft_log.csv"))

print(f"Saved LoRA backup: {lora_backup}")
print(f"Backup dir       : {BACKUP_DIR}")


%%
# ----------------------------------------------------------------
# CELL 12: PUSH LORA VA MERGED MODEL LEN HUGGINGFACE
# ----------------------------------------------------------------
from huggingface_hub import upload_folder

if PUSH_TO_HUB:
    print("Pushing LoRA adapter...")
    model.push_to_hub(HF_REPO_NAME + "-lora", token=hf_token)
    tokenizer.push_to_hub(HF_REPO_NAME + "-lora", token=hf_token)
    print(f"LoRA: https://huggingface.co/{HF_REPO_NAME}-lora")

    print("Saving and pushing merged 16-bit model...")
    try:
        model.push_to_hub_merged(HF_REPO_NAME, tokenizer, save_method="merged_16bit", token=hf_token)
        print(f"Merged: https://huggingface.co/{HF_REPO_NAME}")
    except Exception as e:
        print(f"push_to_hub_merged failed: {e}")
        print("Fallback: save merged locally, then upload folder.")
        model.save_pretrained_merged(merged_path, tokenizer, save_method="merged_16bit")
        upload_folder(folder_path=merged_path, repo_id=HF_REPO_NAME, token=hf_token)
        print(f"Merged fallback: https://huggingface.co/{HF_REPO_NAME}")
else:
    print("PUSH_TO_HUB=False, skip hub upload.")

print("=" * 70)
print("DONE")
print(f"Base model : {BASE_MODEL}")
print(f"HF LoRA    : https://huggingface.co/{HF_REPO_NAME}-lora")
print(f"HF Merged  : https://huggingface.co/{HF_REPO_NAME}")
print("=" * 70)
