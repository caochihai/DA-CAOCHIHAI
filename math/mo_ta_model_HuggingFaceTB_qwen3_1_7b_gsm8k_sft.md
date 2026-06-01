# Mô tả model `HuggingFaceTB/qwen3-1.7b-gsm8k-sft`

## 1. Thông tin tổng quan

`HuggingFaceTB/qwen3-1.7b-gsm8k-sft` là một mô hình ngôn ngữ thuộc nhóm **Qwen3-1.7B**, được fine-tune để cải thiện khả năng **suy luận toán học dạng GSM8K-style**.

Model này được phát hành trên Hugging Face bởi tổ chức **HuggingFaceTB**. Đây là một checkpoint đã qua **Supervised Fine-Tuning (SFT)** từ model nền `Qwen/Qwen3-1.7B`.

Thông tin chính:

| Thuộc tính | Giá trị |
|---|---|
| Tên model | `HuggingFaceTB/qwen3-1.7b-gsm8k-sft` |
| Base model | `Qwen/Qwen3-1.7B` |
| Tổ chức phát hành | HuggingFaceTB |
| Loại model | Causal Language Model / Text Generation |
| Mục tiêu fine-tune | Toán học, GSM8K-style reasoning |
| Phương pháp huấn luyện | Supervised Fine-Tuning, SFT |
| Định dạng reasoning | Chain-of-Thought với thẻ `<think>...</think>` |
| License | Apache 2.0 |

---

## 2. Mục tiêu của model

Model được tối ưu cho các bài toán toán học dạng **GSM8K-style**, tức là các bài toán đố bằng ngôn ngữ tự nhiên, thường ở mức tiểu học đến trung học cơ sở, yêu cầu vài bước suy luận để ra đáp án.

Ví dụ dạng bài phù hợp:

```text
Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May.
How many clips did Natalia sell altogether in April and May?
```

Dạng bài này thường có đặc điểm:

- Đề bài ngắn.
- Có lời giải từng bước.
- Chủ yếu dùng cộng, trừ, nhân, chia, tỉ lệ, phần trăm đơn giản.
- Đáp án cuối cùng có thể kiểm chứng rõ ràng.
- Phù hợp với model nhỏ khoảng 1B–2B tham số.

---

## 3. Dữ liệu huấn luyện

Theo model card, model được huấn luyện trên tổng cộng **247,467 examples**.

Nguồn dữ liệu gồm:

| Nguồn dữ liệu | Số lượng |
|---|---:|
| GSM8K train set | 7,473 examples |
| MetaMathQA GSM-related examples | 239,994 examples |
| Tổng cộng | 247,467 examples |

Dữ liệu được chuyển sang dạng hội thoại, có reasoning theo định dạng:

```text
<think>
Các bước suy luận trung gian...
</think>
Đáp án cuối cùng...
```

Việc sử dụng định dạng `<think>...</think>` giúp model học cách tách phần suy luận trung gian khỏi câu trả lời cuối cùng.

---

## 4. Kết quả benchmark

Model card công bố kết quả benchmark như sau:

| Benchmark | Accuracy | Ghi chú |
|---|---:|---|
| GSM8K | 77.2% ± 1.2% | 1,319 bài toán grade-school math |
| MATH-500 | 55.2% | 500 bài toán competition math |
| Baseline GSM8K của Qwen3-1.7B gốc | khoảng 20% | Trước khi SFT |

Điểm đáng chú ý là model cải thiện rất mạnh trên GSM8K so với model gốc.

Tuy nhiên, model card cũng ghi rằng hiệu năng trên MATH-500 của model SFT là **55.2%**, trong khi Qwen3-1.7B base được ghi khoảng **62.0%** trên MATH-500. Điều này cho thấy việc fine-tune mạnh trên GSM8K-style có thể làm model chuyên biệt hơn cho toán đố ngắn, nhưng không nhất thiết tốt hơn trên mọi dạng toán khó.

---

## 5. Breakdown trên MATH-500

### 5.1. Theo độ khó

| Level | Accuracy |
|---|---:|
| Level 1, dễ nhất | 86.0% |
| Level 2 | 68.9% |
| Level 3 | 64.8% |
| Level 4 | 54.7% |
| Level 5, khó nhất | 29.1% |

Nhận xét:

- Model làm tốt ở bài dễ và trung bình.
- Hiệu năng giảm mạnh ở Level 5.
- Điều này phù hợp với kích thước model 1.7B và dữ liệu huấn luyện thiên về GSM8K-style.

### 5.2. Theo chủ đề

| Chủ đề | Accuracy |
|---|---:|
| Algebra | 71.8% |
| Prealgebra | 68.3% |
| Number Theory | 61.3% |
| Counting & Probability | 55.3% |
| Geometry | 43.9% |
| Precalculus | 41.1% |
| Intermediate Algebra | 32.0% |

Nhận xét:

- Model mạnh nhất ở **Algebra** và **Prealgebra**.
- Model yếu hơn ở **Geometry**, **Precalculus** và **Intermediate Algebra**.
- Với bài toán cần suy luận dài hoặc kiến thức nâng cao, model có thể chưa ổn định.

---

## 6. Cấu hình huấn luyện

Theo model card, quá trình SFT gồm 2 giai đoạn:

| Giai đoạn | Epoch | Learning rate | Loss |
|---|---:|---:|---|
| Stage 1 | 2 epochs | 2e-5 | 0.30 → 0.17 |
| Stage 2 | 1 epoch | 5e-6 | 0.17 → 0.167 |

Một số cấu hình quan trọng:

```python
SFTConfig(
    num_train_epochs=2,
    per_device_train_batch_size=8,
    gradient_accumulation_steps=4,
    learning_rate=2e-5,
    lr_scheduler_type="cosine",
    warmup_ratio=0.03,
    weight_decay=0.01,
    max_length=1024,
    packing=True,
    bf16=True,
    gradient_checkpointing=True,
)
```

Thông tin huấn luyện:

| Thuộc tính | Giá trị |
|---|---|
| Batch size mỗi device | 8 |
| Gradient accumulation | 4 |
| Precision | BF16 |
| Max length | 1024 |
| Hardware | NVIDIA H100 80GB |
| Tổng thời gian train | Khoảng 7 giờ |

---

## 7. Điểm mạnh của model

Model này có một số điểm mạnh đáng chú ý:

1. **Đã được SFT sẵn cho toán học**  
   Người dùng không cần tự fine-tune từ model base nếu mục tiêu là toán đố ngắn.

2. **Benchmark rõ ràng**  
   Model card có kết quả trên GSM8K, MATH-500, breakdown theo độ khó và chủ đề.

3. **Phù hợp với model nhỏ**  
   Với kích thước khoảng 1.7B, model phù hợp để thử nghiệm trên GPU hạn chế hơn so với các model 7B hoặc 8B.

4. **Phù hợp làm checkpoint khởi tạo cho DAPO/GRPO**  
   Vì model đã có năng lực giải toán cơ bản, khi đưa vào reinforcement learning, reward sẽ ít bị tình trạng toàn 0 hơn so với model base yếu.

5. **Có script train/eval**  
   Model card cho biết repository có các script như `train_improved.py`, `train_continued.py`, `evaluate.py`, `evaluate_math500.py`, giúp dễ tham khảo pipeline.

---

## 8. Hạn chế của model

Model cũng có một số hạn chế cần lưu ý:

1. **Thiên lệch về GSM8K-style**  
   Vì được fine-tune mạnh trên GSM8K và MetaMathQA GSM-related, model có thể rất tốt ở toán đố ngắn nhưng không chắc mạnh ở toán Olympic, chứng minh, hình học phức tạp hoặc long-CoT.

2. **Không phải model DAPO/RL sẵn**  
   Đây là model SFT, chưa phải model đã được train bằng DAPO, GRPO hoặc RLHF.

3. **MATH-500 không vượt base model theo model card**  
   Model cải thiện mạnh GSM8K, nhưng MATH-500 được báo cáo thấp hơn Qwen3-1.7B base. Do đó nếu mục tiêu là toán khó, cần tiếp tục huấn luyện hoặc đánh giá kỹ.

4. **Model nhỏ nên khả năng suy luận dài còn hạn chế**  
   Với bài toán cần nhiều bước hoặc lời giải dài, model 1.7B có thể bị sai giữa chừng, lặp, hoặc kết luận sai.

---

## 9. Có nên dùng model này để train DAPO không?

Có. Với mục tiêu tiết kiệm compute, đây là một lựa chọn rất hợp lý.

Pipeline đề xuất:

```text
HuggingFaceTB/qwen3-1.7b-gsm8k-sft
→ DAPO / GRPO-style training
→ DAPO-Math-17k-Processed hoặc MATH/NuminaMath filtered
→ Eval trên MATH-500 + GSM8K + tập test tự tạo
```

Lý do nên dùng:

- Model đã biết giải toán cơ bản.
- Không cần tự SFT từ đầu.
- DAPO dễ ổn định hơn so với bắt đầu từ `Qwen3-1.7B-Base`.
- Phù hợp với giới hạn output khoảng 4096 token nếu lọc dữ liệu CoT vừa phải.

Tuy nhiên, khi báo cáo kết quả, cần ghi rõ:

> Mô hình được khởi tạo từ checkpoint đã SFT sẵn trên GSM8K/MetaMathQA, sau đó tiếp tục tối ưu bằng DAPO.

Không nên trình bày như thể DAPO được train trực tiếp từ model base.

---

## 10. Gợi ý cấu hình DAPO cho model này

Với model khoảng 1.7B và output giới hạn khoảng 4028 token, nên dùng cấu hình bảo thủ:

| Thành phần | Gợi ý |
|---|---|
| Base checkpoint | `HuggingFaceTB/qwen3-1.7b-gsm8k-sft` |
| Dataset RL | `DAPO-Math-17k-Processed`, MATH filtered, NuminaMath filtered |
| Max prompt length | 512–1024 token |
| Max response length | 1024–2048 token, tăng lên 4096 nếu đủ VRAM |
| Samples per prompt | 4 hoặc 8 |
| Reward | Exact match, boxed answer, math verifier |
| Eval chính | MATH-500 |
| Eval phụ | GSM8K |
| LoRA/QLoRA | Nên dùng nếu GPU hạn chế |

Không nên bắt đầu bằng bài quá khó như AIME hoặc Olympiad proof dài. Nên đi theo curriculum:

```text
GSM8K-hard / MATH level 1-3
→ MATH level 4
→ một phần MATH level 5 / NuminaMath khó hơn
```

---

## 11. Cách sử dụng model bằng Transformers

Ví dụ inference cơ bản:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

model_name = "HuggingFaceTB/qwen3-1.7b-gsm8k-sft"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.bfloat16,
    device_map="auto"
)

messages = [
    {
        "role": "user",
        "content": "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?"
    }
]

text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)

inputs = tokenizer(text, return_tensors="pt").to(model.device)

outputs = model.generate(
    **inputs,
    max_new_tokens=1024,
    do_sample=False
)

print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

---

## 12. Kết luận

`HuggingFaceTB/qwen3-1.7b-gsm8k-sft` là một checkpoint rất phù hợp nếu mục tiêu là xây dựng hoặc tiếp tục huấn luyện một mô hình toán học nhỏ.

Model này đặc biệt phù hợp trong các trường hợp:

- Muốn tiết kiệm bước SFT.
- Muốn dùng model 1.7B cho bài toán toán học.
- Muốn train tiếp bằng DAPO/GRPO.
- Muốn có benchmark rõ để đưa vào báo cáo.
- Muốn model đã biết giải toán GSM8K-style trước khi RL.

Tuy nhiên, nếu mục tiêu là nghiên cứu pipeline hoàn toàn từ đầu, nên dùng `Qwen/Qwen3-1.7B-Base` rồi tự SFT nhẹ trước khi DAPO. Còn nếu mục tiêu là thực nghiệm hiệu quả với compute hạn chế, `HuggingFaceTB/qwen3-1.7b-gsm8k-sft` là lựa chọn thực dụng hơn.

---

## 13. Nguồn tham khảo

- Hugging Face model card: https://huggingface.co/HuggingFaceTB/qwen3-1.7b-gsm8k-sft
- Base model: https://huggingface.co/Qwen/Qwen3-1.7B
- GSM8K dataset: https://huggingface.co/datasets/openai/gsm8k
- MetaMathQA dataset: https://huggingface.co/datasets/meta-math/MetaMathQA
