# Mô tả bộ dữ liệu DAPO-Math-17k

## 1. Tổng quan

**DAPO-Math-17k** là bộ dữ liệu toán học được sử dụng cho huấn luyện mô hình ngôn ngữ lớn bằng các phương pháp học tăng cường có thể kiểm chứng đáp án, đặc biệt là **DAPO** (*Decoupled Clip and Dynamic sAmpling Policy Optimization*) và các biến thể gần với **GRPO/RLVR**.

Sau quá trình làm sạch, bộ dữ liệu trong thực nghiệm này còn lại khoảng **17.000 mẫu**. Mỗi mẫu là một bài toán toán học kèm theo đáp án chuẩn, dùng để mô hình tự sinh lời giải và nhận reward dựa trên việc đáp án cuối cùng có khớp với ground truth hay không.

Điểm quan trọng của bộ dữ liệu này là **không cung cấp sẵn lời giải mẫu như dữ liệu SFT**, mà chủ yếu cung cấp:

- đề bài toán,
- yêu cầu mô hình giải từng bước,
- định dạng đáp án cuối,
- đáp án chuẩn,
- thông tin reward để chấm tự động.

Vì vậy, DAPO-Math-17k phù hợp hơn với huấn luyện **reinforcement learning for reasoning** thay vì huấn luyện giám sát truyền thống.

---

## 2. Mục đích sử dụng

Bộ dữ liệu được dùng để cải thiện khả năng suy luận toán học của mô hình ngôn ngữ, đặc biệt trong các bài toán cần nhiều bước lập luận.

Trong quá trình huấn luyện DAPO, mô hình nhận một đề toán từ trường `prompt`, sau đó sinh ra một hoặc nhiều lời giải. Hệ thống reward sẽ trích xuất đáp án cuối cùng trong câu trả lời của mô hình và so sánh với `ground_truth`.

Nếu đáp án đúng, mô hình nhận reward cao. Nếu đáp án sai, mô hình nhận reward thấp hoặc bằng 0. Nhờ đó, mô hình dần học được cách tạo lời giải toán có khả năng dẫn đến đáp án chính xác hơn.

---

## 3. Đặc điểm chính của bộ dữ liệu

Bộ dữ liệu DAPO-Math-17k có một số đặc điểm nổi bật:

| Đặc điểm | Mô tả |
|---|---|
| Loại dữ liệu | Bài toán toán học dạng văn bản |
| Số lượng sau làm sạch | Khoảng 17.000 mẫu |
| Lĩnh vực | Toán học, suy luận nhiều bước |
| Dạng huấn luyện phù hợp | DAPO, GRPO, RLVR |
| Có lời giải mẫu không? | Không bắt buộc, chủ yếu có prompt và đáp án chuẩn |
| Có ground truth không? | Có |
| Chấm điểm tự động | Có thể dùng rule-based reward |
| Phù hợp với model nhỏ | Có, nếu giới hạn độ dài prompt/output hợp lý |

---

## 4. Cấu trúc một mẫu dữ liệu

Một mẫu dữ liệu sau khi làm sạch có dạng gần như sau:

```json
{
  "data_source": "math_dapo",
  "prompt": [
    {
      "content": "Solve the following math problem step by step. The last line of your response should be of the form Answer: $Answer ...",
      "role": "user"
    }
  ],
  "ability": "MATH",
  "reward_model": {
    "ground_truth": "34",
    "style": "rule-lighteval/MATH_v2"
  },
  "extra_info": {
    "index": "9a9b6eb4-a1cb-49d1-8c1e-62eaf2f74079"
  },
  "id_index": "9a9b6eb4-a1cb-49d1-8c1e-62eaf2f74079"
}
```

---

## 5. Ý nghĩa các trường dữ liệu

### 5.1. `data_source`

```json
"data_source": "math_dapo"
```

Trường này cho biết nguồn hoặc nhóm dữ liệu của mẫu. Trong trường hợp này, giá trị `math_dapo` thể hiện đây là mẫu thuộc tập dữ liệu toán học dùng cho DAPO.

Trường này hữu ích khi trộn nhiều nguồn dữ liệu khác nhau, ví dụ:

- math_dapo,
- gsm8k,
- math,
- numina,
- custom_math.

---

### 5.2. `prompt`

```json
"prompt": [
  {
    "content": "...",
    "role": "user"
  }
]
```

Đây là phần đầu vào của mô hình. Trường `prompt` thường được tổ chức theo định dạng hội thoại, trong đó `role = "user"` biểu thị nội dung người dùng đưa cho mô hình.

Nội dung prompt thường gồm ba phần:

1. Yêu cầu mô hình giải bài toán từng bước.
2. Đề bài toán cụ thể.
3. Yêu cầu định dạng dòng đáp án cuối.

Ví dụ phần yêu cầu định dạng:

```text
The last line of your response should be of the form Answer: $Answer
```

Việc chuẩn hóa định dạng đáp án cuối giúp hệ thống reward dễ trích xuất và so sánh kết quả hơn.

---

### 5.3. `ability`

```json
"ability": "MATH"
```

Trường này cho biết năng lực hoặc miền nhiệm vụ của mẫu dữ liệu. Ở đây, `MATH` nghĩa là mẫu thuộc nhóm bài toán toán học.

Trường này có thể dùng để:

- lọc dữ liệu theo năng lực,
- thống kê tập dữ liệu,
- trộn nhiều loại nhiệm vụ trong một pipeline huấn luyện.

---

### 5.4. `reward_model`

```json
"reward_model": {
  "ground_truth": "34",
  "style": "rule-lighteval/MATH_v2"
}
```

Đây là phần quan trọng nhất đối với huấn luyện DAPO/RLVR.

#### `ground_truth`

```json
"ground_truth": "34"
```

Đây là đáp án chuẩn của bài toán. Trong quá trình huấn luyện, hệ thống reward sẽ so sánh đáp án cuối mà mô hình sinh ra với giá trị này.

Ví dụ, nếu mô hình sinh:

```text
Answer: 34
```

thì mẫu này được xem là đúng.

Nếu mô hình sinh:

```text
Answer: 35
```

thì mẫu này được xem là sai.

#### `style`

```json
"style": "rule-lighteval/MATH_v2"
```

Trường này mô tả kiểu chấm điểm hoặc định dạng rule dùng để kiểm tra đáp án. Với các bài toán có đáp án rõ ràng, có thể dùng rule-based reward để kiểm tra chính xác đáp án cuối.

Điều này giúp bộ dữ liệu phù hợp với các phương pháp RL có reward kiểm chứng được, vì không cần con người chấm thủ công từng lời giải.

---

### 5.5. `extra_info`

```json
"extra_info": {
  "index": "9a9b6eb4-a1cb-49d1-8c1e-62eaf2f74079"
}
```

Trường này chứa thông tin phụ của mẫu dữ liệu. Trong ví dụ trên, `index` là một mã định danh duy nhất dạng UUID.

Trường này có thể dùng để:

- truy vết mẫu dữ liệu,
- kiểm tra trùng lặp,
- debug khi huấn luyện,
- đối chiếu kết quả sinh của mô hình với từng bài toán cụ thể.

---

### 5.6. `id_index`

```json
"id_index": "9a9b6eb4-a1cb-49d1-8c1e-62eaf2f74079"
```

Trường này cũng là mã định danh của mẫu dữ liệu. Trong bản đã làm sạch, `id_index` có thể được dùng như khóa chính để đảm bảo mỗi sample có ID riêng.

---

## 6. Vì sao DAPO-Math-17k phù hợp với DAPO?

DAPO là phương pháp học tăng cường được thiết kế để cải thiện khả năng suy luận của mô hình ngôn ngữ thông qua việc sinh nhiều lời giải và tối ưu dựa trên reward.

DAPO-Math-17k phù hợp với DAPO vì:

1. **Có đáp án chuẩn rõ ràng**  
   Mỗi bài toán có `ground_truth`, giúp hệ thống reward kiểm tra đúng/sai tự động.

2. **Bài toán yêu cầu suy luận nhiều bước**  
   Prompt yêu cầu mô hình giải từng bước, giúp kích hoạt khả năng Chain-of-Thought.

3. **Không cần nhãn lời giải chi tiết**  
   DAPO không bắt buộc cần lời giải mẫu như SFT. Mô hình tự sinh lời giải, sau đó reward chỉ cần kiểm tra đáp án cuối.

4. **Phù hợp với RLVR**  
   Toán học là miền rất phù hợp với reinforcement learning with verifiable rewards, vì đáp án cuối thường có thể kiểm chứng bằng luật.

5. **Kích thước vừa phải**  
   Khoảng 17.000 mẫu là mức hợp lý để huấn luyện thử nghiệm trên model nhỏ hoặc trung bình, đặc biệt khi mỗi prompt có thể sinh nhiều rollout trong quá trình RL.

---

## 7. Khác biệt giữa DAPO-Math-17k và dữ liệu SFT

| Tiêu chí | Dữ liệu SFT | DAPO-Math-17k |
|---|---|---|
| Có lời giải mẫu | Có | Không bắt buộc |
| Có đáp án chuẩn | Có thể có | Có |
| Mục tiêu | Bắt chước lời giải mẫu | Tối ưu qua reward |
| Cách train | Supervised Fine-Tuning | Reinforcement Learning |
| Mô hình học từ | Câu trả lời chuẩn | Kết quả đúng/sai sau khi tự sinh |
| Phù hợp với | SFT, instruction tuning | DAPO, GRPO, RLVR |

Nói ngắn gọn:

```text
SFT: model học "hãy viết giống lời giải mẫu này".
DAPO: model tự thử lời giải, sau đó học từ reward đúng/sai.
```

---

## 8. Quy trình sử dụng trong huấn luyện DAPO

Một pipeline huấn luyện với DAPO-Math-17k có thể được mô tả như sau:

```text
DAPO-Math-17k
        ↓
Lấy prompt bài toán
        ↓
Model sinh nhiều lời giải cho cùng một prompt
        ↓
Trích xuất dòng Answer cuối cùng
        ↓
So sánh với ground_truth
        ↓
Tính reward
        ↓
Cập nhật model bằng DAPO
```

Với mỗi prompt, mô hình thường sinh nhiều response khác nhau. Điều này giúp thuật toán RL có tín hiệu so sánh giữa các lời giải đúng và sai.

---

## 9. Ví dụ minh họa

Với sample:

```json
"ground_truth": "34"
```

Mô hình có thể sinh một lời giải như sau:

```text
We solve the geometry problem step by step.
...
Therefore, a + b + c = 34.

Answer: 34
```

Nếu reward function trích xuất được `34` ở dòng cuối và so sánh khớp với ground truth, response này được xem là đúng.

Ngược lại, nếu mô hình sinh:

```text
Answer: 32
```

thì response bị xem là sai.

---

## 10. Lưu ý khi dùng cho model Qwen3-1.7B

Với model nhỏ như **Qwen3-1.7B** và giới hạn output khoảng **4028 token**, cần chú ý các điểm sau:

### 10.1. Giới hạn độ dài

Không nên để response quá dài. Có thể đặt:

```text
max_prompt_length: 1024 hoặc 2048
max_response_length: 2048 hoặc 4096
```

Nếu bài toán quá dài hoặc cần lời giải quá dài, model nhỏ dễ sinh lan man, vượt độ dài hoặc mất format đáp án.

### 10.2. Lọc bài quá khó

Một số bài toán trong DAPO-Math-17k có thể thuộc dạng hình học, tổ hợp hoặc olympiad-style. Với model 1.7B, nên cân nhắc lọc theo độ khó hoặc bắt đầu từ subset dễ hơn.

Gợi ý:

```text
Stage 1: bài ngắn, số học, đại số cơ bản
Stage 2: bài trung bình, nhiều bước hơn
Stage 3: bài khó hơn như hình học, tổ hợp, chứng minh
```

### 10.3. Chuẩn hóa format đáp án

Reward phụ thuộc mạnh vào việc trích xuất đáp án cuối. Vì vậy cần đảm bảo prompt thống nhất định dạng:

```text
Answer: ...
```

hoặc:

```text
\boxed{...}
```

Nếu mỗi sample dùng một định dạng khác nhau, reward có thể bị nhiễu.

### 10.4. Kiểm tra ground truth

Một số đáp án có thể ở dạng:

```text
34
```

hoặc:

```text
\frac{3}{2}
```

hoặc:

```text
2\sqrt{5}
```

Do đó reward function cần xử lý tốt các dạng biểu thức toán học, không chỉ so sánh chuỗi đơn giản.

---

## 11. Ưu điểm của bộ dữ liệu

DAPO-Math-17k có các ưu điểm sau:

- Phù hợp với huấn luyện RL cho reasoning.
- Có ground truth để chấm tự động.
- Không cần nhãn lời giải chi tiết.
- Số lượng 17k mẫu tương đối vừa phải.
- Có thể dùng để tạo nhiều rollout từ cùng một prompt.
- Phù hợp để cải thiện khả năng giải toán từng bước.
- Tốt cho các thuật toán như DAPO, GRPO, RLVR.

---

## 12. Hạn chế của bộ dữ liệu

Bộ dữ liệu cũng có một số hạn chế:

- Không có lời giải chuẩn để dùng trực tiếp cho SFT.
- Reward chủ yếu dựa trên đáp án cuối, nên mô hình có thể đúng đáp án nhưng reasoning chưa chắc đúng hoàn toàn.
- Một số bài toán có thể quá khó với model nhỏ 1.7B.
- Nếu reward extraction không tốt, mô hình có thể bị phạt sai dù đáp án thực chất đúng.
- Cần kiểm tra trùng lặp với tập benchmark nếu dùng để đánh giá.

---

## 13. Vai trò trong thực nghiệm

Trong thực nghiệm huấn luyện mô hình toán học, DAPO-Math-17k được sử dụng làm tập dữ liệu RL chính. Mỗi sample đóng vai trò là một bài toán đầu vào, còn đáp án chuẩn trong `reward_model.ground_truth` được dùng để xây dựng tín hiệu reward.

Cụ thể, mô hình được yêu cầu giải bài toán từng bước và đưa ra đáp án cuối theo định dạng cố định. Sau đó, hệ thống chấm điểm tự động sẽ kiểm tra đáp án cuối cùng của mô hình. Tín hiệu đúng/sai này được dùng để cập nhật tham số mô hình thông qua thuật toán DAPO.

---

## 14. Đoạn mô tả ngắn có thể đưa vào báo cáo

Bộ dữ liệu **DAPO-Math-17k** là tập dữ liệu toán học được sử dụng cho huấn luyện mô hình ngôn ngữ bằng học tăng cường với reward kiểm chứng được. Sau quá trình làm sạch, tập dữ liệu còn khoảng **17.000 mẫu**, mỗi mẫu bao gồm đề bài toán, thông tin miền nhiệm vụ, đáp án chuẩn và cấu hình reward dùng để chấm tự động. Khác với dữ liệu SFT, DAPO-Math-17k không yêu cầu lời giải mẫu đầy đủ mà cho phép mô hình tự sinh lời giải, sau đó sử dụng đáp án chuẩn để tính reward. Nhờ đặc điểm này, bộ dữ liệu phù hợp với các phương pháp như **DAPO**, **GRPO** và **RLVR**, đặc biệt trong bài toán cải thiện khả năng suy luận toán học nhiều bước của mô hình ngôn ngữ.

---

## 15. Nguồn tham khảo

- DAPO paper: `DAPO: An Open-Source LLM Reinforcement Learning System at Scale`
- Public dataset: `BytedTsinghua-SIA/DAPO-Math-17k`
- Processed dataset reference: `open-r1/DAPO-Math-17k-Processed`
- Reward style observed in sample: `rule-lighteval/MATH_v2`
