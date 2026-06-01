import os
import re
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def read_hf_token(env_path: str = ".env") -> str | None:
    for key in ("HF_TOKEN", "HUGGINGFACE_TOKEN", "hf_token", "HF_API_TOKEN"):
        value = os.environ.get(key)
        if value:
            return value.strip().strip('"').strip("'")

    path = Path(env_path)
    if not path.exists():
        return None

    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" in line:
            key, value = line.split("=", 1)
            if key.strip() in {"HF_TOKEN", "HUGGINGFACE_TOKEN", "hf_token", "HF_API_TOKEN"}:
                return value.strip().strip('"').strip("'")
        elif line.startswith("hf_"):
            return line
    return None


def load_model_and_tokenizer(
    model_name: str,
    adapter_name: str | None = None,
    load_in_4bit: bool = True,
    token: str | None = None,
):
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, token=token, trust_remote_code=True)
    except Exception:
        tokenizer_source = adapter_name or model_name
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, token=token, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    quantization_config = None
    model_kwargs = {
        "device_map": "auto",
        "trust_remote_code": True,
        "token": token,
    }

    if load_in_4bit:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        model_kwargs["quantization_config"] = quantization_config
    else:
        model_kwargs["torch_dtype"] = torch.bfloat16

    model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)

    if adapter_name:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_name, token=token)

    model.eval()
    return model, tokenizer


def build_chat_prompt(tokenizer, system_prompt: str, user_prompt: str) -> str:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return f"System: {system_prompt}\nUser: {user_prompt}\nAssistant:"


@torch.inference_mode()
def generate_text(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 512,
    temperature: float = 0.0,
    top_p: float = 0.95,
):
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True).to(model.device)
    do_sample = temperature > 0
    output_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        temperature=temperature if do_sample else None,
        top_p=top_p if do_sample else None,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    new_tokens = output_ids[0, inputs["input_ids"].shape[-1] :]
    return tokenizer.decode(
        new_tokens,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=True,
    ).strip()


@torch.inference_mode()
def generate_text_batch(
    model,
    tokenizer,
    prompts: list[str],
    max_new_tokens: int = 512,
    temperature: float = 0.0,
    top_p: float = 0.95,
) -> list[str]:
    inputs = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
    ).to(model.device)
    do_sample = temperature > 0
    output_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        temperature=temperature if do_sample else None,
        top_p=top_p if do_sample else None,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

    input_width = inputs["input_ids"].shape[1]
    texts = []
    for row_ids in output_ids:
        new_tokens = row_ids[input_width:]
        texts.append(
            tokenizer.decode(
                new_tokens,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True,
            ).strip()
        )
    return texts


def normalize_label(text: str) -> str | None:
    value = text.strip().lower()
    answer_match = re.search(r"<answer>\s*(.*?)\s*</answer>", value, flags=re.DOTALL)
    if answer_match:
        value = answer_match.group(1).strip().lower()

    if re.search(r"\b(true|yes|entailed|correct|đúng|dung)\b", value):
        return "true"
    if re.search(r"\b(false|no|contradiction|incorrect|sai)\b", value):
        return "false"
    if re.search(r"\b(unknown|uncertain|undetermined|not enough|không xác định|khong xac dinh)\b", value):
        return "unknown"
    return None
