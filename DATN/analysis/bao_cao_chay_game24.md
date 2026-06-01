# Báo cáo chạy thực nghiệm trên bộ dữ liệu Game24

## 1. Mục tiêu

Thực nghiệm Game24 được xây dựng để đánh giá khả năng suy luận tổ hợp và tìm kiếm lời giải của mô hình ngôn ngữ lớn. Với mỗi bài toán, mô hình nhận 4 số nguyên và phải tạo một biểu thức sử dụng đúng 4 số đó, mỗi số đúng một lần, kết hợp với các phép toán `+`, `-`, `*`, `/` và dấu ngoặc sao cho giá trị cuối cùng bằng 24.

Game24 là benchmark phù hợp cho bài toán reasoning vì đầu vào rất ngắn nhưng không gian tìm kiếm lớn. Mô hình không chỉ cần tính toán đúng mà còn phải biết thử nhiều nhánh, tránh dead-end và kiểm chứng biểu thức cuối cùng.

## 2. Bộ dữ liệu đánh giá

Bộ dữ liệu gốc của Game24 có 1,362 puzzle. Tuy nhiên, nếu đánh giá trên toàn bộ dữ liệu, kết quả có thể bị ảnh hưởng bởi số lượng lớn các bài dễ. Vì vậy, đồ án sử dụng chiến lược lựa chọn dữ liệu có chủ đích: chỉ giữ lại các bài có `Solved_Rate_Val <= 90`.

Sau bước lọc, tập đánh giá còn:

| Giai đoạn | Số mẫu | Ghi chú |
|---|---:|---|
| Dữ liệu gốc `24.csv` | 1,362 | Toàn bộ puzzle Game24 |
| Tập đánh giá sau lọc | 653 | Chỉ giữ puzzle có solved rate không vượt quá 90% |

File đánh giá chính:

```text
D:\DATN\dataset\data\game24\game24_hard_0_90.json
D:\DATN\dataset\data\game24\game24_hard_0_90.csv
```

Các trường dữ liệu chính:

| Trường | Ý nghĩa |
|---|---|
| `Rank` | Thứ hạng puzzle, rank càng cao thì bài càng khó |
| `Puzzles` | 4 số đầu vào |
| `AMT (s)` | Thời gian trung bình giải bài |
| `Solved rate` | Tỷ lệ giải đúng dạng phần trăm |
| `Solved_Rate_Val` | Tỷ lệ giải đúng đã chuyển sang số |
| `Difficulty` | Nhãn độ khó |

Thống kê tập 653 mẫu:

| Chỉ số | Giá trị |
|---|---:|
| Số puzzle | 653 |
| Solved rate trung bình | 75.25% |
| Solved rate thấp nhất | 20.7% |
| Solved rate cao nhất | 90% |
| AMT trung bình | 20.07 giây |
| Rank trung bình | 989.15 |

Phân bố độ khó:

| Độ khó | Số mẫu | Tỷ lệ |
|---|---:|---:|
| Dễ | 22 | 3.37% |
| Trung bình | 188 | 28.79% |
| Khó | 443 | 67.84% |

Như vậy, tập đánh giá sau xử lý tập trung mạnh vào nhóm bài khó. Đây là lựa chọn hợp lý vì mục tiêu của đồ án là đánh giá reasoning, không chỉ đo khả năng giải các bài trực tiếp.

## 3. Dữ liệu huấn luyện Game24

Đồ án sử dụng hai giai đoạn chuẩn bị dữ liệu cho Game24.

### 3.1. Stage 1: SFT bootstrap

File đầu ra:

```text
D:\DATN\traning_data\game24\stage1_train_3k.jsonl
D:\DATN\traning_data\game24\stage1_dev_300.jsonl
```

Dữ liệu Stage 1 được rút từ tập `train_game24_mixed_7k.jsonl`. Sau khi canonicalize và loại trùng biểu thức, tập huấn luyện được đưa về 3,000 mẫu train và 300 mẫu dev.

Thống kê Stage 1:

| Chỉ số | Train | Dev |
|---|---:|---:|
| Số mẫu | 3,000 | 300 |
| Easy | 731 | 61 |
| Medium | 1,080 | 123 |
| Hard | 949 | 92 |
| Very hard | 240 | 24 |

Nguồn dữ liệu Stage 1:

| Nguồn | Train |
|---|---:|
| Search | 1,797 |
| CoT | 1,203 |

Stage 1 đóng vai trò bootstrap, giúp mô hình học định dạng lời giải và các bước reasoning cơ bản trước khi chuyển sang giai đoạn học tăng cường.

### 3.2. Stage 2: Dữ liệu cho RL/GRPO

File đầu ra:

```text
D:\DATN\traning_data\game24\stage2_train_3k.jsonl
D:\DATN\traning_data\game24\stage2_dev_300.jsonl
```

Stage 2 được thiết kế cho học tăng cường. Dữ liệu chỉ giữ correct traces sạch, loại trùng theo exact trace và canonical expression, sau đó lấy mẫu theo độ khó.

Thống kê Stage 2:

| Chỉ số | Giá trị |
|---|---:|
| Correct rows ban đầu | 31,151 |
| Valid correct traces | 31,151 |
| Failed rows dùng làm metadata | 733,537 |
| Exact trace duplicates removed | 17,464 |
| Canonical duplicates removed | 10,547 |
| Clean pool | 5,000 |
| Train samples | 3,000 |
| Dev samples | 300 |
| Unique train puzzles | 624 |
| Unique dev puzzles | 38 |

Phân bố độ khó Stage 2 train:

| Độ khó | Số mẫu |
|---|---:|
| Easy | 600 |
| Medium | 1,200 |
| Hard | 900 |
| Very hard | 300 |

Nguồn trace Stage 2 train:

| Nguồn | Số mẫu |
|---|---:|
| CoT | 1,557 |
| BFS | 1,404 |
| MCTS | 39 |

Phân tích thêm từ script `analysis/analyze_game24_rl_dataset.py` cho thấy:

| Chỉ số | Giá trị |
|---|---:|
| Tổng mẫu train/dev/test | 3,600 |
| Valid expression rate | 99.72% |
| Unique puzzles | 662 |

Điều này cho thấy dữ liệu Stage 2 tương đối sạch, phù hợp cho GRPO/RL. Các trường như `reward_spec`, `difficulty_score`, `solution_count`, `failed_trace_count`, `partial_states` giúp thiết kế reward và phân tích độ khó của prompt.

## 4. Phương pháp đánh giá

Đồ án triển khai ba nhóm phương pháp suy luận chính:

| Phương pháp | Mô tả |
|---|---|
| Baseline | Mô hình trả lời trực tiếp, không yêu cầu quy trình suy luận rõ ràng |
| Chain-of-Thought | Prompt yêu cầu mô hình giải từng bước trước khi đưa ra biểu thức cuối |
| Tree-of-Thought | Mở rộng nhiều nhánh suy luận, chấm điểm trạng thái trung gian và chọn nhánh tốt |

Kết quả được kiểm chứng tự động bằng cách parse biểu thức cuối cùng, kiểm tra biểu thức có tính ra 24 hay không và có dùng đúng 4 số đầu vào hay không.

## 5. Kết quả thực nghiệm

### 5.1. DeepSeek-R1-Distill-Qwen-7B

| Phương pháp | Số mẫu | Đúng | Accuracy | Avg time | Extraction rate |
|---|---:|---:|---:|---:|---:|
| Baseline | 653 | 131 | 20.06% | 50.26s | 71.06% |
| CoT | 653 | 176 | 26.95% | 71.42s | 60.95% |
| ToT | 653 | 296 | 45.33% | 80.28s | 45.33% |

Nhận xét: Với mô hình 7B, CoT cải thiện so với baseline, nhưng ToT cho kết quả tốt nhất. Điều này phù hợp với đặc thù Game24 vì bài toán cần tìm kiếm nhiều nhánh thay vì chỉ sinh một chuỗi suy luận tuyến tính.

### 5.2. DeepSeek-R1-0528-Qwen3-8B

| Phương pháp | Số mẫu | Đúng | Accuracy | Avg time | Extraction rate |
|---|---:|---:|---:|---:|---:|
| Baseline | 653 | 237 | 36.29% | 101.69s | 98.16% |
| CoT | 653 | 231 | 35.38% | 101.84s | 97.40% |
| ToT | 653 | 159 | 24.35% | 143.04s | 24.35% |

Nhận xét: Với mô hình 8B, baseline và CoT cho kết quả gần nhau. CoT không cải thiện rõ rệt so với baseline, cho thấy việc yêu cầu suy luận từng bước không luôn đảm bảo tốt hơn nếu mô hình sinh sai nhánh ngay từ đầu. Kết quả ToT thấp hơn trong lần chạy này có thể liên quan đến việc parse/extraction hoặc chiến lược scoring chưa phù hợp với model 8B.

### 5.2.1. Phân tích riêng model `deepseek-ai/DeepSeek-R1-0528-Qwen3-8B`

Mô hình `deepseek-ai/DeepSeek-R1-0528-Qwen3-8B` được đánh giá trên cùng tập 653 bài Game24 khó (`game24_hard_0_90`). Ba phương pháp được chạy gồm Baseline, Chain-of-Thought và Tree-of-Thought.

Kết quả tổng hợp:

| Phương pháp | Tổng mẫu | Đúng | Sai | Accuracy |
|---|---:|---:|---:|---:|
| Baseline | 653 | 237 | 416 | 36.29% |
| CoT | 653 | 231 | 422 | 35.38% |
| ToT | 653 | 159 | 494 | 24.35% |

Kết quả cho thấy Baseline đạt cao nhất trong ba cách chạy với 36.29%. CoT đạt 35.38%, thấp hơn nhẹ so với Baseline. Điều này cho thấy trên model 8B này, việc yêu cầu mô hình sinh reasoning từng bước chưa giúp cải thiện hiệu quả giải Game24. Một nguyên nhân hợp lý là CoT làm output dài hơn, tăng khả năng sai định dạng hoặc đi theo một nhánh suy luận sai ngay từ đầu.

ToT đạt 24.35%, thấp nhất trong ba phương pháp. Với Game24, ToT về lý thuyết phù hợp vì bài toán cần search nhiều nhánh. Tuy nhiên, kết quả thực nghiệm cho thấy pipeline ToT hiện tại chưa tương thích tốt với model 8B. Vấn đề chính nằm ở bước sinh/trích xuất lời giải cuối và scoring nhánh trung gian, không chỉ nằm ở năng lực mô hình.

Phân tích lỗi cụ thể:

| Phương pháp | Đúng | Sai giá trị | Dùng sai số | Biểu thức lỗi | Thiếu/không trích xuất được biểu thức |
|---|---:|---:|---:|---:|---:|
| Baseline | 237 | 0 | 152 | 239 | 25 |
| CoT | 231 | 1 | 158 | 254 | 9 |
| ToT | 159 | 0 | 0 | 0 | 494 |

Tỷ lệ lỗi:

| Phương pháp | Đúng | Sai giá trị | Dùng sai số | Biểu thức lỗi | Thiếu/không trích xuất được biểu thức |
|---|---:|---:|---:|---:|---:|
| Baseline | 36.29% | 0.00% | 23.28% | 36.60% | 3.83% |
| CoT | 35.38% | 0.15% | 24.20% | 38.90% | 1.38% |
| ToT | 24.35% | 0.00% | 0.00% | 0.00% | 75.65% |

Với Baseline, lỗi lớn nhất là `biểu thức lỗi` với 239 mẫu, chiếm 36.60%. Điều này cho thấy mô hình thường sinh output có chứa lời giải nhưng phần biểu thức cuối không đủ sạch để parser kiểm chứng. Ngoài ra, có 152 mẫu dùng sai số, tức mô hình tạo biểu thức không khớp với đúng 4 số đầu vào.

Với CoT, lỗi biểu thức còn tăng lên 254 mẫu, chiếm 38.90%. Số lỗi dùng sai số là 158 mẫu. Như vậy, CoT không giải quyết được hai lỗi cốt lõi của Game24: giữ đúng ràng buộc multiset số đầu vào và sinh biểu thức cuối có cú pháp hợp lệ.

Với ToT, 494/653 mẫu rơi vào nhóm thiếu hoặc không trích xuất được biểu thức cuối, chiếm 75.65%. Đây là nguyên nhân chính khiến ToT thấp hơn Baseline và CoT trên model này. Nói cách khác, ToT có thể đã tạo quá trình tìm kiếm, nhưng output cuối không được chuẩn hóa đủ tốt để evaluator nhận diện là một đáp án hợp lệ.

Từ kết quả này, có thể rút ra ba nhận xét:

1. `deepseek-ai/DeepSeek-R1-0528-Qwen3-8B` có năng lực reasoning tốt hơn GPT-5.4 Nano trên Game24, nhưng vẫn gặp khó với tập 653 bài khó.
2. CoT không đảm bảo cải thiện nếu không có cơ chế kiểm chứng biểu thức và ràng buộc dùng đúng số.
3. ToT cần được tinh chỉnh lại phần output format, parser và scoring nhánh trước khi có thể phát huy hiệu quả trên model 8B.

### 5.3. GPT-5.4 Nano

| Phương pháp | Số mẫu | Đúng | Accuracy |
|---|---:|---:|---:|
| Baseline sequential | 653 | 27 | 4.13% |
| CoT sequential | 653 | 48 | 7.35% |

Nhận xét: GPT-5.4 Nano có kết quả thấp trên subset khó của Game24. CoT có cải thiện so với baseline, nhưng mức tăng vẫn nhỏ. Lỗi phổ biến gồm dùng sai số, biểu thức không bằng 24, thiếu expression hoặc expression không parse được.

## 6. Phân tích lỗi

Các lỗi chính khi chạy Game24 gồm:

| Nhóm lỗi | Mô tả |
|---|---|
| Wrong value | Biểu thức parse được nhưng kết quả khác 24 |
| Wrong numbers | Biểu thức không dùng đúng 4 số đầu vào |
| Invalid expression | Biểu thức sai cú pháp hoặc không parse được |
| Missing expression | Mô hình không đưa ra biểu thức cuối cùng rõ ràng |

Trong Game24, lỗi `wrong_numbers` đặc biệt quan trọng vì nhiều model có xu hướng tạo biểu thức hợp lý về mặt toán học nhưng lại bỏ sót hoặc dùng thừa số. Vì vậy, evaluator cần kiểm tra cả hai điều kiện: giá trị bằng 24 và dùng đúng multiset số đầu vào.

## 7. Nhận xét chung

Kết quả thực nghiệm cho thấy Game24 là bài toán khó đối với LLM, đặc biệt khi tập đánh giá được lọc về nhóm có solved rate không quá 90%. Trên mô hình 7B, ToT đem lại cải thiện lớn nhất, từ 20.06% ở baseline lên 45.33%. Điều này chứng minh rằng chiến lược tìm kiếm nhiều nhánh phù hợp hơn với Game24 so với suy luận tuyến tính.

Tuy nhiên, kết quả không chỉ phụ thuộc vào kích thước model mà còn phụ thuộc mạnh vào cách prompt, cách parse output, cách scoring nhánh và cách kiểm chứng biểu thức. Với mô hình 8B, CoT không vượt baseline và ToT giảm mạnh, cho thấy ToT cần được tinh chỉnh riêng cho từng model.

Về dữ liệu huấn luyện, pipeline Stage 1 và Stage 2 đã đi theo hướng hợp lý: dùng dữ liệu sạch, canonicalize biểu thức, loại trùng, phân tầng độ khó và giữ reward specification rõ ràng. Đây là tiền đề tốt để triển khai GRPO/RL, trong đó mô hình sinh nhiều candidate outputs cho mỗi puzzle và reward function tự động đánh giá tính đúng đắn.

## 8. Kết luận

Đồ án đã xây dựng được một pipeline Game24 tương đối đầy đủ:

1. Lọc tập đánh giá từ 1,362 mẫu xuống 653 mẫu khó hơn.
2. Chuẩn bị dữ liệu SFT Stage 1 gồm 3,000 train và 300 dev.
3. Chuẩn bị dữ liệu RL Stage 2 gồm 3,000 train và 300 dev, có phân bố độ khó rõ ràng.
4. Triển khai các phương pháp Baseline, CoT và ToT.
5. Kiểm chứng output bằng evaluator tự động.
6. So sánh kết quả giữa các model và phương pháp suy luận.

Kết quả nổi bật nhất là ToT trên DeepSeek-R1-Distill-Qwen-7B đạt 45.33%, cao hơn rõ rệt so với baseline và CoT. Điều này củng cố nhận định rằng với Game24, chất lượng search và kiểm chứng biểu thức quan trọng không kém, thậm chí quan trọng hơn việc chỉ tăng kích thước mô hình hoặc yêu cầu model giải thích từng bước.
