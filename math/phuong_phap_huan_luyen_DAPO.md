# Phương pháp huấn luyện DAPO

## 1. Tổng quan phương pháp

Trong thực nghiệm này, mô hình ngôn ngữ được tiếp tục huấn luyện bằng phương pháp **DAPO** (*Decoupled Clip and Dynamic sAmpling Policy Optimization*) nhằm cải thiện khả năng suy luận toán học nhiều bước. DAPO là một phương pháp học tăng cường dành cho mô hình ngôn ngữ lớn, được phát triển dựa trên hướng tối ưu chính sách giống PPO/GRPO nhưng bổ sung một số kỹ thuật giúp quá trình huấn luyện ổn định hơn, đặc biệt trong các bài toán cần sinh lời giải dài như toán học.

Khác với **SFT** (*Supervised Fine-Tuning*), trong đó mô hình học trực tiếp từ lời giải mẫu, DAPO cho mô hình **tự sinh nhiều lời giải khác nhau** cho cùng một bài toán. Sau đó, mỗi lời giải được chấm điểm bằng một hàm reward dựa trên việc đáp án cuối cùng có khớp với đáp án chuẩn hay không. Từ tín hiệu đúng/sai này, thuật toán cập nhật mô hình để tăng xác suất sinh ra các lời giải đúng và giảm xác suất sinh ra các lời giải sai.

Trong bài toán này, mô hình khởi tạo được đề xuất là:

```text
HuggingFaceTB/qwen3-1.7b-gsm8k-sft
```

Bộ dữ liệu sử dụng là:

```text
DAPO-Math-17k
```

Bộ dữ liệu này phù hợp với DAPO vì mỗi mẫu gồm **prompt bài toán** và **ground truth answer**, cho phép xây dựng reward tự động dựa trên việc kiểm tra đáp án cuối cùng.

---

## 2. Dữ liệu huấn luyện

Dữ liệu huấn luyện là bộ **DAPO-Math-17k** đã được làm sạch, còn khoảng **17.000 sample**. Mỗi sample có cấu trúc gồm:

```json
{
  "data_source": "math_dapo",
  "prompt": [
    {
      "content": "Solve the following math problem step by step...",
      "role": "user"
    }
  ],
  "ability": "MATH",
  "reward_model": {
    "ground_truth": "34",
    "style": "rule-lighteval/MATH_v2"
  },
  "extra_info": {
    "index": "..."
  },
  "id_index": "..."
}
```

Trong đó:

| Trường | Ý nghĩa |
|---|---|
| `data_source` | Nguồn hoặc nhóm dữ liệu, ví dụ `math_dapo` |
| `prompt` | Đề bài toán đưa vào mô hình |
| `ability` | Miền năng lực của mẫu, ở đây là `MATH` |
| `reward_model.ground_truth` | Đáp án chuẩn dùng để chấm reward |
| `reward_model.style` | Kiểu rule/verifier dùng để kiểm tra đáp án |
| `extra_info.index` | Mã định danh phụ của mẫu |
| `id_index` | Mã định danh chính của mẫu |

Điểm quan trọng là bộ dữ liệu này **không phải dữ liệu SFT truyền thống**, vì nó không yêu cầu có lời giải mẫu đầy đủ. Thay vào đó, nó cung cấp bài toán và đáp án chuẩn để mô hình tự sinh lời giải rồi được chấm điểm tự động.

---

## 3. Mô hình khởi tạo

Mô hình được khởi tạo từ checkpoint:

```text
HuggingFaceTB/qwen3-1.7b-gsm8k-sft
```

Đây là phiên bản Qwen3-1.7B đã được SFT trên dữ liệu toán kiểu GSM8K/MetaMathQA. Việc sử dụng checkpoint đã SFT sẵn giúp mô hình có khả năng giải toán cơ bản trước khi bước vào giai đoạn học tăng cường.

Lý do không bắt đầu trực tiếp từ base model là vì model 1.7B nếu chưa qua SFT có thể sinh lời giải sai quá nhiều, dẫn đến reward gần như toàn 0. Khi đó, tín hiệu học trong RL rất yếu. Bắt đầu từ checkpoint đã SFT giúp mô hình có khả năng sinh lời giải đúng ở một tỷ lệ nhất định, từ đó DAPO có tín hiệu để tối ưu.

Quy trình tổng quát:

```text
Qwen3-1.7B đã SFT toán
        ↓
Huấn luyện DAPO trên DAPO-Math-17k
        ↓
Mô hình cải thiện khả năng suy luận toán học
```

---

## 4. Quy trình huấn luyện

Quy trình huấn luyện DAPO gồm các bước chính sau:

```text
Bước 1: Lấy một batch prompt từ DAPO-Math-17k
Bước 2: Với mỗi prompt, mô hình sinh nhiều lời giải khác nhau
Bước 3: Trích xuất đáp án cuối cùng từ mỗi lời giải
Bước 4: So sánh đáp án sinh ra với ground truth
Bước 5: Tính reward cho từng response
Bước 6: Chuẩn hóa reward trong cùng một nhóm response
Bước 7: Cập nhật mô hình bằng objective của DAPO
```

Cụ thể, với mỗi bài toán, mô hình không chỉ sinh một câu trả lời mà sinh nhiều câu trả lời khác nhau, ví dụ 4 hoặc 8 responses. Các response này tạo thành một nhóm ứng viên cho cùng một prompt.

Ví dụ:

```text
Prompt: Bài toán hình học
Ground truth: 34

Response 1: Answer: 34  → reward = 1
Response 2: Answer: 32  → reward = 0
Response 3: Answer: 34  → reward = 1
Response 4: Answer: 28  → reward = 0
```

Từ nhóm response này, DAPO cập nhật mô hình để tăng xác suất của các lời giải có reward cao và giảm xác suất của các lời giải có reward thấp.

---

## 5. Cách tính reward

Reward được tính bằng cách kiểm tra đáp án cuối cùng của mô hình.

Mỗi prompt yêu cầu mô hình kết thúc bằng dòng:

```text
Answer: <đáp án>
```

Sau khi mô hình sinh response, hệ thống sẽ:

```text
1. Tìm dòng chứa "Answer:"
2. Trích xuất đáp án sau "Answer:"
3. Chuẩn hóa đáp án
4. So sánh với ground_truth
5. Gán reward
```

Cách gán reward đơn giản:

```text
Nếu đáp án đúng:
    reward = 1

Nếu đáp án sai:
    reward = 0
```

Trong trường hợp mô hình sinh quá dài, không có dòng `Answer:`, hoặc output bị cắt giữa chừng, có thể gán reward thấp hoặc áp dụng phạt độ dài.

Ví dụ:

```text
Ground truth: 34
Model output: Answer: 34
Reward: 1
```

```text
Ground truth: 34
Model output: Answer: 35
Reward: 0
```

---

## 6. Các kỹ thuật chính trong DAPO

DAPO không chỉ là GRPO thông thường. Phương pháp này bổ sung một số kỹ thuật quan trọng để giúp huấn luyện ổn định hơn.

---

### 6.1. Clip-Higher

Trong các phương pháp tối ưu chính sách như PPO hoặc GRPO, phần cập nhật chính sách thường bị giới hạn bằng clipping để tránh mô hình thay đổi quá mạnh sau mỗi bước huấn luyện.

DAPO sử dụng kỹ thuật **Clip-Higher**, tức là tách riêng giới hạn clip thấp và clip cao, trong đó giới hạn clip cao được đặt lớn hơn. Mục tiêu là cho phép mô hình có thêm không gian khám phá, giảm hiện tượng **entropy collapse**.

Entropy collapse là hiện tượng mô hình trở nên quá chắc chắn, sinh output kém đa dạng và mất khả năng khám phá trong quá trình học tăng cường.

Cấu hình minh họa:

```text
clip_ratio_low  = 0.2
clip_ratio_high = 0.28
```

Ý nghĩa:

```text
- clip_ratio_low kiểm soát mức giảm xác suất của token
- clip_ratio_high cho phép tăng xác suất token tốt nhiều hơn một chút
```

Điều này giúp mô hình học mạnh hơn từ các response có reward tốt nhưng vẫn hạn chế việc cập nhật quá mức.

---

### 6.2. Dynamic Sampling

Trong huấn luyện RL, không phải prompt nào cũng tạo ra tín hiệu học tốt.

Nếu một prompt có tất cả response đều sai:

```text
[0, 0, 0, 0]
```

thì mô hình gần như không biết response nào tốt hơn.

Nếu một prompt có tất cả response đều đúng:

```text
[1, 1, 1, 1]
```

thì prompt đó cũng không tạo ra tín hiệu phân biệt rõ ràng.

Vì vậy, DAPO dùng **Dynamic Sampling** để ưu tiên những nhóm response có cả đúng và sai.

Ví dụ group hữu ích:

```text
Prompt A:
Response rewards = [1, 0, 0, 1]
→ giữ lại để train
```

Group ít hữu ích:

```text
Prompt B:
Response rewards = [0, 0, 0, 0]
→ bỏ qua hoặc giảm ưu tiên
```

Cách này giúp thuật toán tập trung vào những bài toán có tín hiệu học rõ ràng nhất.

---

### 6.3. Token-level Policy Gradient Loss

Trong các bài toán toán học, response có thể dài vì mô hình phải giải từng bước. Nếu chỉ tính loss ở mức toàn bộ sequence, tín hiệu học có thể không ổn định, đặc biệt với long-CoT.

DAPO sử dụng **token-level policy gradient loss**, tức là tín hiệu tối ưu được phân bổ theo từng token trong response. Điều này giúp mô hình học ổn định hơn khi lời giải dài.

Ý tưởng đơn giản:

```text
Thay vì chỉ đánh giá cả câu trả lời như một khối lớn,
DAPO phân bổ tín hiệu học xuống từng token trong lời giải.
```

Kỹ thuật này hữu ích với model nhỏ như Qwen3-1.7B, vì model nhỏ dễ bị lỗi format, sinh lan man hoặc mất kiểm soát độ dài khi giải toán.

---

### 6.4. Overlong Reward Shaping

Một vấn đề phổ biến khi huấn luyện reasoning model bằng RL là mô hình có xu hướng sinh lời giải ngày càng dài. Response quá dài có thể gây:

```text
- vượt giới hạn output token
- bị truncate
- mất dòng đáp án cuối
- làm reward bị nhiễu
- tăng chi phí huấn luyện
```

DAPO xử lý vấn đề này bằng **Overlong Reward Shaping**. Nếu response vượt quá vùng độ dài cho phép, mô hình bị phạt dần theo độ dài.

Với model có output khoảng **4028 token**, có thể đặt:

```text
max_response_length = 4096
soft_overlong_start = 3072 hoặc 3584
```

Nghĩa là response dưới ngưỡng này không bị phạt, nhưng nếu mô hình sinh quá dài thì reward sẽ bị giảm dần.

---

## 7. Hàm mục tiêu huấn luyện ở mức trực quan

Mục tiêu của DAPO là cập nhật mô hình sao cho:

```text
- Các response có reward cao được tăng xác suất sinh ra
- Các response có reward thấp bị giảm xác suất sinh ra
- Mô hình không thay đổi quá đột ngột sau mỗi bước update
- Mô hình không sinh lời giải quá dài vượt giới hạn
```

Có thể hiểu đơn giản:

```text
DAPO = sinh nhiều lời giải
     + chấm đúng/sai bằng reward
     + giữ lại tín hiệu hữu ích
     + cập nhật model theo hướng tăng khả năng sinh lời giải đúng
```

---

## 8. Cấu hình huấn luyện đề xuất

Với model **Qwen3-1.7B** và dữ liệu **DAPO-Math-17k**, cấu hình thực tế có thể dùng như sau:

```yaml
model_name_or_path: HuggingFaceTB/qwen3-1.7b-gsm8k-sft

dataset: DAPO-Math-17k
task_type: math_reasoning

max_prompt_length: 1024
max_response_length: 4096

num_generations_per_prompt: 4
temperature: 0.7
top_p: 0.9

reward_type: rule_based
answer_format: "Answer: <answer>"

clip_ratio_low: 0.2
clip_ratio_high: 0.28

learning_rate: 1e-6
optimizer: AdamW

use_dynamic_sampling: true
use_token_level_loss: true
use_overlong_reward_shaping: true
```

Nếu GPU hạn chế, nên bắt đầu với cấu hình nhẹ hơn:

```yaml
num_generations_per_prompt: 4
max_response_length: 2048
learning_rate: 5e-7
```

Sau khi chạy ổn định mới tăng `max_response_length` lên 3072 hoặc 4096.

---

## 9. Lưu ý khi huấn luyện với Qwen3-1.7B

Vì Qwen3-1.7B là model nhỏ, cần chú ý một số điểm sau:

### 9.1. Không để output quá dài ngay từ đầu

Model nhỏ dễ sinh lan man nếu cho output quá dài. Nên bắt đầu với:

```text
max_response_length = 2048
```

Sau đó mới tăng dần nếu cần.

### 9.2. Dùng số rollout vừa phải

DAPO cần sinh nhiều response cho cùng một prompt. Tuy nhiên, càng nhiều rollout thì càng tốn VRAM và thời gian.

Gợi ý:

```text
num_generations_per_prompt = 4
```

Nếu GPU mạnh hơn, có thể tăng lên:

```text
num_generations_per_prompt = 8
```

### 9.3. Kiểm tra reward extractor

Reward phụ thuộc rất nhiều vào việc trích xuất đáp án cuối. Vì vậy cần đảm bảo mô hình luôn được nhắc kết thúc bằng:

```text
Answer: ...
```

Nếu reward extractor quá yếu, mô hình có thể bị chấm sai dù đáp án đúng về mặt toán học.

### 9.4. Không chỉ đánh giá trên GSM8K

Vì checkpoint ban đầu đã được SFT mạnh trên GSM8K-style data, nếu chỉ đánh giá trên GSM8K thì kết quả có thể bị thiên lệch. Nên đánh giá thêm trên:

```text
MATH-500
AIME-style subset
NuminaMath held-out
```

---

## 10. Đánh giá mô hình sau huấn luyện

Sau khi huấn luyện, mô hình cần được đánh giá trên các benchmark toán học tách biệt với tập train.

Nên dùng:

| Benchmark | Vai trò |
|---|---|
| GSM8K | Kiểm tra toán word problem ngắn |
| MATH-500 | Kiểm tra reasoning khó và đa dạng hơn |
| AIME-style subset | Kiểm tra bài toán olympiad khó |
| Held-out DAPO-Math | Kiểm tra khả năng tổng quát trên cùng miền |

Do checkpoint ban đầu đã mạnh trên GSM8K, benchmark chính nên là:

```text
MATH-500
```

Lý do là MATH-500 có độ khó và dạng bài đa dạng hơn, giúp kiểm tra xem DAPO có thật sự cải thiện khả năng reasoning tổng quát hay chỉ làm tốt hơn trên bài toán kiểu GSM8K.

---

## 11. Ưu điểm của phương pháp DAPO

DAPO có một số ưu điểm nổi bật:

- Không cần lời giải mẫu đầy đủ như SFT.
- Có thể tận dụng dữ liệu chỉ gồm prompt và đáp án chuẩn.
- Phù hợp với toán học vì đáp án cuối có thể kiểm chứng tự động.
- Giúp mô hình học từ việc tự sinh nhiều lời giải khác nhau.
- Có cơ chế lọc prompt hữu ích bằng Dynamic Sampling.
- Có cơ chế hạn chế sinh quá dài bằng Overlong Reward Shaping.
- Phù hợp với các bài toán reasoning nhiều bước.

---

## 12. Hạn chế của phương pháp DAPO

DAPO cũng có một số hạn chế:

- Tốn compute hơn SFT vì phải sinh nhiều response cho mỗi prompt.
- Reward chỉ dựa trên đáp án cuối nên không đảm bảo toàn bộ reasoning đều đúng.
- Nếu reward extractor không tốt, mô hình có thể bị chấm sai.
- Model nhỏ có thể khó học nếu bài toán quá khó.
- Dễ bị overfit nếu dữ liệu ít hoặc benchmark trùng với train set.
- Cần điều chỉnh kỹ các tham số như learning rate, response length, temperature và số rollout.

---

## 13. Quy trình thực nghiệm đề xuất

Một quy trình thực nghiệm phù hợp có thể là:

```text
Bước 1: Chuẩn bị model qwen3-1.7b-gsm8k-sft
Bước 2: Chuẩn bị dữ liệu DAPO-Math-17k đã làm sạch
Bước 3: Chuẩn hóa prompt và ground truth
Bước 4: Xây dựng reward function kiểm tra dòng Answer
Bước 5: Chạy DAPO với num_generations_per_prompt = 4
Bước 6: Theo dõi reward trung bình, độ dài response và tỷ lệ đúng
Bước 7: Đánh giá trên GSM8K và MATH-500
Bước 8: So sánh kết quả trước và sau DAPO
```

---

## 14. Đoạn mô tả ngắn đưa vào báo cáo

Trong giai đoạn huấn luyện tăng cường, mô hình được tối ưu bằng phương pháp **DAPO** nhằm cải thiện khả năng suy luận toán học nhiều bước. Mô hình khởi tạo từ checkpoint `HuggingFaceTB/qwen3-1.7b-gsm8k-sft`, sau đó được huấn luyện trên bộ dữ liệu **DAPO-Math-17k** đã làm sạch với khoảng 17.000 mẫu. Mỗi mẫu bao gồm một prompt bài toán và đáp án chuẩn trong trường `reward_model.ground_truth`.

Với mỗi prompt, mô hình sinh nhiều lời giải khác nhau. Các lời giải này được chấm điểm bằng rule-based reward thông qua việc trích xuất dòng đáp án cuối cùng và so sánh với ground truth. Nếu đáp án khớp, response nhận reward cao; nếu sai định dạng hoặc đáp án không đúng, response nhận reward thấp. Sau đó, thuật toán DAPO cập nhật chính sách sinh của mô hình để tăng xác suất các lời giải đúng và giảm xác suất các lời giải sai.

DAPO được lựa chọn vì có các kỹ thuật giúp huấn luyện RL ổn định hơn, bao gồm **Clip-Higher**, **Dynamic Sampling**, **Token-level Policy Gradient Loss** và **Overlong Reward Shaping**. Các kỹ thuật này đặc biệt phù hợp với bài toán toán học, nơi mô hình cần sinh lời giải từng bước và có thể được chấm điểm tự động bằng đáp án cuối cùng.

---

## 15. Tóm tắt ngắn gọn

```text
Input:
    Prompt bài toán từ DAPO-Math-17k

Model:
    HuggingFaceTB/qwen3-1.7b-gsm8k-sft

Generation:
    Sinh nhiều lời giải cho mỗi prompt

Reward:
    So sánh Answer cuối với ground_truth

Optimization:
    DAPO cập nhật model để tăng xác suất lời giải đúng

Evaluation:
    GSM8K, MATH-500, held-out math set
```
