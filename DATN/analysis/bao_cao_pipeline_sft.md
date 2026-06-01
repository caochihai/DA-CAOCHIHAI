# Báo cáo pipeline huấn luyện SFT

## 1. Mục tiêu

Pipeline SFT được xây dựng để fine-tune mô hình nền theo kiểu supervised learning trên các lời giải chuẩn. Mục tiêu của giai đoạn này là giúp mô hình học:

- Định dạng input/output của từng bài toán.
- Cách trình bày reasoning theo cấu trúc mong muốn.
- Cách sinh đáp án cuối trong tag rõ ràng.
- Khả năng bắt chước lời giải đúng trước khi chuyển sang đánh giá hoặc học tăng cường.

Trong đồ án hiện tại có hai file SFT chính:

```text
D:\DATN\train_model\Proofwite-deepseek-distill-Qwen7b-sft.py
D:\DATN\train_model\math-lv5-deepseek-r1-qwen3-8b-SFT.py
```

Trong đó, pipeline ProofWriter là phần đã có kết quả đánh giá rõ ràng trên ProntoQA/ProofWriter.

## 2. Pipeline SFT cho ProofWriter

File huấn luyện:

```text
D:\DATN\train_model\Proofwite-deepseek-distill-Qwen7b-sft.py
```

### 2.1. Cấu hình chính

| Thành phần | Giá trị |
|---|---|
| Base model | `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` |
| Dataset | `hai1710/Proofwrite-3k` |
| Train split | `train` |
| Dev split | `dev` |
| Output model | `hai1710/Deepseek-Distill-7B-ProofWriter-sft` |
| Output LoRA | `hai1710/Deepseek-Distill-7B-ProofWriter-sft-lora` |
| Max sequence length | 1024 |
| Load 4-bit | Có |
| Precision | bf16 |
| Epochs | 2 |
| Batch size | 16 |
| Gradient accumulation | 2 |
| Effective batch size | 32 |
| Learning rate | 2e-4 |
| LR scheduler | cosine |
| Warmup ratio | 0.05 |
| Optimizer | adamw_8bit |
| Packing | Có |
| Eval steps | 25 |
| Save steps | 25 |

### 2.2. Kỹ thuật fine-tune

Pipeline sử dụng QLoRA thông qua Unsloth:

```text
load_in_4bit = True
LoRA r = 32
LoRA alpha = 16
LoRA dropout = 0
use_rslora = True
gradient checkpointing = unsloth
```

Các module được gắn LoRA:

```text
q_proj, k_proj, v_proj, o_proj,
gate_proj, up_proj, down_proj
```

Việc dùng QLoRA giúp giảm VRAM khi fine-tune model 7B. Chỉ các tham số adapter LoRA được cập nhật, còn phần lớn trọng số base model được giữ nguyên ở dạng lượng tử 4-bit.

### 2.3. Định dạng dữ liệu

Dataset ProofWriter dùng hai trường chính:

```text
instruction
output
```

Mỗi mẫu được đưa về chat format:

```text
system: You are a logical reasoning assistant...
user: instruction
assistant: output
```

System prompt yêu cầu mô hình:

```text
Reason step by step inside <thought> tags,
then give the final label inside <answer> tags.
```

Như vậy, SFT không chỉ học nhãn cuối mà còn học cả cấu trúc lời giải:

```text
<thought>
...
</thought>
<answer>True / False / Unknown</answer>
```

### 2.4. Các bước trong pipeline

Pipeline huấn luyện gồm 12 cell:

| Cell | Chức năng |
|---|---|
| Cell 1 | Cài thư viện `unsloth`, `trl`, `peft`, `accelerate`, `bitsandbytes`, `datasets` |
| Cell 2 | Khai báo cấu hình model, dataset, LoRA, training |
| Cell 3 | Login HuggingFace |
| Cell 4 | Preflight check: GPU, dataset, base model, repo output, dung lượng ổ đĩa |
| Cell 5 | Load dataset và chuẩn bị prompt |
| Cell 6 | Load model/tokenizer bằng Unsloth |
| Cell 7 | Gắn LoRA adapter |
| Cell 8 | Format dataset thành trường `text` |
| Cell 9 | Khởi tạo `SFTTrainer` và callback log loss |
| Cell 10 | Train model |
| Cell 11 | Lưu LoRA adapter backup |
| Cell 12 | Push LoRA và merged 16-bit model lên HuggingFace |

### 2.5. Output sau huấn luyện

Pipeline lưu hai dạng model:

| Output | Ý nghĩa |
|---|---|
| LoRA adapter | Chỉ chứa adapter fine-tune, nhẹ hơn |
| Merged 16-bit model | Model đã merge LoRA vào base, dùng thuận tiện khi deploy |

Repo đẩy lên HuggingFace:

```text
LoRA adapter:
https://huggingface.co/hai1710/Deepseek-Distill-7B-ProofWriter-sft-lora

Merged model:
https://huggingface.co/hai1710/Deepseek-Distill-7B-ProofWriter-sft
```

## 3. Kết quả đánh giá sau SFT ProofWriter

Model SFT được deploy qua server và đánh giá bằng file:

```text
D:\DATN\evaluate_trained_models\evaluate_prontoqa_notebook.py
```

Dataset đánh giá:

```text
D:\DATN\dataset\data\prontoqa\prontoqa_full_benchmark.json
```

Kết quả:

| Chỉ số | Giá trị |
|---|---:|
| Model | `hai1710/Deepseek-Distill-7B-ProofWriter-sft` |
| Tổng số mẫu | 2,800 |
| Đúng | 2,354 |
| Sai | 446 |
| Invalid | 152 |
| Accuracy | 84.07% |
| Runtime | 133.02 giây |
| Batch size | 512 |
| Concurrent requests | 128 |

Kết quả theo category:

| Category | Số mẫu | Đúng | Accuracy | Invalid |
|---|---:|---:|---:|---:|
| baseline | 1,000 | 884 | 88.40% | 40 |
| deep_logic | 300 | 244 | 81.33% | 14 |
| robustness | 1,500 | 1,226 | 81.73% | 98 |

Phân bố lỗi:

| Nhóm lỗi | Số lượng | Tỷ lệ toàn tập |
|---|---:|---:|
| Dự đoán `unknown` thay vì `true` | 160 | 5.71% |
| Không parse được đáp án | 152 | 5.43% |
| Dự đoán `false` thay vì `true` | 134 | 4.79% |

Nhận xét:

- Model SFT đạt **84.07%** trên 2,800 mẫu ProntoQA.
- Nhóm `baseline` đạt tốt nhất với **88.40%**.
- Hai nhóm khó hơn là `deep_logic` và `robustness` đều quanh **81%**.
- Lỗi invalid còn cao, cho thấy output format chưa ổn định tuyệt đối.
- Nếu ép chặt format `<answer>True</answer>` trong inference hoặc thêm reward format ở giai đoạn RL, kết quả có thể cải thiện.

## 4. Pipeline SFT cho Math Level 5

File huấn luyện:

```text
D:\DATN\train_model\math-lv5-deepseek-r1-qwen3-8b-SFT.py
```

### 4.1. Cấu hình chính

| Thành phần | Giá trị |
|---|---|
| Base model | `deepseek-ai/DeepSeek-R1-0528-Qwen3-8B` |
| Dataset | `hai1710/math_lv` |
| Train split | `train` |
| Dev split | `dev` |
| Output model | `hai1710/Deepseek-Qwen3-math-SFT` |
| Output LoRA | `hai1710/Deepseek-Qwen3-math-SFT-lora` |
| Max sequence length | 4096 |
| Load 4-bit | Có |
| Precision | bf16 |
| Epochs | 2 |
| Batch size | 16 |
| Gradient accumulation | 2 |
| Effective batch size | 32 |
| Learning rate | 2e-4 |
| Scheduler | cosine |
| Packing | Không |

### 4.2. Định dạng dữ liệu

Dataset Math Level 5 dùng hai trường:

```text
problem
solution
```

Mỗi mẫu được format thành chat template gồm:

```text
system: mathematical reasoning assistant
user: problem
assistant: solution
```

Khác với ProofWriter, pipeline này tắt packing (`PACKING = False`) vì các lời giải toán có thể dài, cần giữ nguyên ranh giới từng mẫu để tránh trộn reasoning giữa các bài.

### 4.3. Output

Pipeline cũng lưu hai dạng:

```text
LoRA:
https://huggingface.co/hai1710/Deepseek-Qwen3-math-SFT-lora

Merged model:
https://huggingface.co/hai1710/Deepseek-Qwen3-math-SFT
```

Trong workspace hiện tại chưa thấy file log loss hoặc report đánh giá riêng cho model Math SFT, nên phần này mới dừng ở mức mô tả pipeline huấn luyện và output model.

## 5. Cách trình bày kết quả pipeline SFT trong đồ án

Có thể trình bày pipeline SFT theo sơ đồ:

```text
Dataset instruction-output
        ↓
Format chat template
        ↓
Load base model 4-bit
        ↓
Attach LoRA adapter
        ↓
SFTTrainer
        ↓
Save LoRA adapter
        ↓
Merge 16-bit model
        ↓
Push HuggingFace
        ↓
Evaluate on benchmark
```

Với ProofWriter, kết quả pipeline có thể ghi ngắn gọn:

```text
Sau khi fine-tune DeepSeek-R1-Distill-Qwen-7B bằng QLoRA trên bộ ProofWriter-3k, model được merge và deploy dưới tên hai1710/Deepseek-Distill-7B-ProofWriter-sft. Khi đánh giá trên 2,800 mẫu ProntoQA, model đạt 84.07% accuracy. Kết quả tốt nhất thuộc nhóm baseline với 88.40%, trong khi deep_logic và robustness đạt lần lượt 81.33% và 81.73%. Lỗi chính gồm dự đoán Unknown, output invalid và dự đoán False.
```

## 6. Nhận xét

Pipeline SFT trong đồ án được thiết kế hợp lý cho điều kiện tài nguyên hạn chế:

- Dùng QLoRA để fine-tune model 7B/8B mà không cần full fine-tuning.
- Dùng Unsloth để giảm VRAM và tăng tốc train.
- Có preflight check trước khi train.
- Có callback ghi loss ra CSV.
- Có checkpoint/eval theo step.
- Có lưu cả LoRA adapter và merged model.
- Có đẩy model lên HuggingFace để deploy bằng vLLM.

Điểm cần bổ sung nếu muốn báo cáo chặt hơn:

- Lưu lại `proofwriter_sft_log.csv` sau mỗi lần train.
- Vẽ biểu đồ train loss/eval loss.
- Ghi rõ best checkpoint và best eval loss.
- So sánh trước/sau SFT trên cùng benchmark.
- Chuẩn hóa format output để giảm invalid rate.
