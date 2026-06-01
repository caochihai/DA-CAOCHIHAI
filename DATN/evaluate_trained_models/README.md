# Evaluate Trained Reasoning Models

This folder contains scripts for loading fine-tuned LoRA or merged reasoning models and evaluating them on external benchmarks. It is designed as a clean verification layer after training, so model quality can be checked with reproducible reports instead of manual inspection only.

## 1. ProntoQA With The ProofWriter Model

The default script uses the merged model:

```text
hai1710/Deepseek-Distill-7B-ProofWriter-sft
```

Run a quick 20-sample smoke test:

```powershell
python evaluate_trained_models/evaluate_prontoqa.py --limit 20 --batch-size 16
```

Run the full benchmark:

```powershell
python evaluate_trained_models/evaluate_prontoqa.py --batch-size 16
```

Results are saved to:

```text
D:\DATN\evaluate_trained_models\outputs\prontoqa_test\predictions.jsonl
D:\DATN\evaluate_trained_models\outputs\prontoqa_test\report.json
```

To evaluate a base model with a LoRA adapter instead of a merged model:

```powershell
python evaluate_trained_models/evaluate_prontoqa.py `
  --model deepseek-ai/DeepSeek-R1-Distill-Qwen-7B `
  --adapter hai1710/Deepseek-Distill-7B-ProofWriter-sft-lora
```

## 2. Game24 With The GRPO Model

The default script uses:

```text
base model : deepseek-ai/DeepSeek-R1-Distill-Qwen-7B
adapter    : hai1710/Deepseek-Distill-7B-Game24-GRPO-lora
```

Run a quick 20-sample smoke test:

```powershell
python evaluate_trained_models/evaluate_game24.py --limit 20 --batch-size 32
```

Run the full benchmark:

```powershell
python evaluate_trained_models/evaluate_game24.py --batch-size 32
```

Results are saved to:

```text
D:\DATN\evaluate_trained_models\outputs\game24\predictions.jsonl
D:\DATN\evaluate_trained_models\outputs\game24\report.json
```

## 3. Useful Options

Use a custom benchmark file:

```powershell
python evaluate_trained_models/evaluate_prontoqa.py --data D:\path\to\prontoqa.json
python evaluate_trained_models/evaluate_game24.py --data D:\path\to\game24.csv
```

Use a custom output directory:

```powershell
python evaluate_trained_models/evaluate_game24.py --output-dir D:\DATN\evaluate_trained_models\outputs\game24_custom
```

Load BF16/full precision instead of the default 4-bit mode:

```powershell
python evaluate_trained_models/evaluate_game24.py --no-4bit
```

## 4. Notes

- Scripts read the Hugging Face token from environment variables or from `.env`.
- The default loading mode uses 4-bit quantization to reduce VRAM usage.
- Game24 answers are checked with a safe AST-based verifier:
  - the expression must parse successfully,
  - it must use the four given numbers exactly once,
  - it must evaluate exactly to 24.
- ProntoQA extracts the final label from `<answer>...</answer>` or from the generated text, then compares it against `True`, `False`, or `Unknown`.

This folder is small but important: it gives the trained models a fair, repeatable final exam.
