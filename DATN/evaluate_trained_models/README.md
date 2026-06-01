# Evaluate trained reasoning models

Folder này dùng để load các model đã huấn luyện LoRA/merged và đánh giá trên benchmark ngoài.

## 1. ProntoQA với model ProofWriter

Mặc định script dùng model merged:

```text
hai1710/Deepseek-Distill-7B-ProofWriter-sft
```

Chạy thử 20 mẫu:

```powershell
python evaluate_trained_models/evaluate_prontoqa.py --limit 20 --batch-size 16
```

Chạy toàn bộ benchmark:

```powershell
python evaluate_trained_models/evaluate_prontoqa.py --batch-size 16
```

Kết quả được lưu tại:

```text
D:\DATN\evaluate_trained_models\outputs\prontoqa\predictions.jsonl
D:\DATN\evaluate_trained_models\outputs\prontoqa\report.json
```

Nếu muốn dùng base model + LoRA adapter thay vì model merged:

```powershell
python evaluate_trained_models/evaluate_prontoqa.py `
  --model deepseek-ai/DeepSeek-R1-Distill-Qwen-7B `
  --adapter hai1710/Deepseek-Distill-7B-ProofWriter-sft-lora
```

## 2. Game24 với model GRPO

Mặc định script dùng:

```text
base model : deepseek-ai/DeepSeek-R1-Distill-Qwen-7B
adapter    : hai1710/Deepseek-Distill-7B-Game24-GRPO-lora
```

Chạy thử 20 mẫu:

```powershell
python evaluate_trained_models/evaluate_game24.py --limit 20 --batch-size 32
```

Chạy toàn bộ benchmark:

```powershell
python evaluate_trained_models/evaluate_game24.py --batch-size 32
```

Kết quả được lưu tại:

```text
D:\DATN\evaluate_trained_models\outputs\game24\predictions.jsonl
D:\DATN\evaluate_trained_models\outputs\game24\report.json
```

## 3. Ghi chú

- Script tự đọc Hugging Face token từ biến môi trường hoặc file `.env`.
- Mặc định load 4-bit để tiết kiệm VRAM.
- Nếu muốn load BF16 không quantize:

```powershell
python evaluate_trained_models/evaluate_game24.py --no-4bit
```

- Với Game24, script tự kiểm tra biểu thức bằng AST an toàn:
  - biểu thức parse được,
  - dùng đúng 4 số,
  - giá trị bằng 24.

- Với ProntoQA, script lấy nhãn cuối từ `<answer>...</answer>` hoặc từ văn bản sinh ra, rồi so sánh với nhãn `True/False/Unknown`.
