# Báo cáo kết quả thực nghiệm trên bộ dữ liệu ProntoQA / ProofWriter

## 1. Mục tiêu đánh giá

Thực nghiệm ProntoQA/ProofWriter được dùng để đánh giá khả năng suy luận logic của các mô hình ngôn ngữ lớn. Mỗi mẫu gồm một `context` chứa các facts và rules, một `query` cần chứng minh, lời giải tham chiếu `chain_of_thought`, và nhãn đúng `answer`.

Trong quá trình đánh giá, mô hình chỉ nhận `context` và `query`. Trường `answer` dùng để tính accuracy, còn `chain_of_thought` dùng để đối chiếu chất lượng proof khi pipeline có hỗ trợ.

File dữ liệu:

```text
D:\DATN\dataset\data\prontoqa\prontoqa_full_benchmark.json
```

Tổng số mẫu:

```text
2,800
```

Các category trong tập đánh giá:

| Category | Số mẫu |
|---|---:|
| baseline | 1,000 |
| deep_logic | 300 |
| robustness | 1,500 |

Trong tập đánh giá hiện tại, toàn bộ nhãn gold đều là `true`. Vì vậy lỗi của mô hình chủ yếu thể hiện ở ba dạng: dự đoán `false`, dự đoán `unknown`, hoặc không sinh được nhãn cuối hợp lệ.

## 2. Các mô hình và phương pháp đánh giá

Đồ án đánh giá nhiều mô hình và nhiều kiểu prompting:

| Nhóm | Model | Phương pháp |
|---|---|---|
| DeepSeek 7B | `DeepSeek-R1-Distill-Qwen-7B` | Baseline, CoT |
| DeepSeek 8B | `DeepSeek-R1-0528-Qwen3-8B` | Baseline, CoT |
| GPT | `gpt-5.4-nano` | Baseline, CoT |
| Fine-tuned ProofWriter | `hai1710/Deepseek-Distill-7B-ProofWriter-sft` | Async server evaluation |

Các file kết quả chính:

```text
D:\DATN\pipeline_outputs\prontoqa-DeepSeek-R1-Distill-Qwen-7B\prontoqa_eval_combined
D:\DATN\pipeline_outputs\prontoqa-DeepSeek-R1-0528-Qwen3-8B\prontoqa_eval_8b_baseline_cot
D:\DATN\gpt-54nano\outputs
D:\DATN\gpt-54nano\outputs_gpt54nano_cot
D:\DATN\evaluate_trained_models\outputs\prontoqa_test_async_server
```

## 3. Kết quả tổng hợp theo mô hình

| Model | Phương pháp | Tổng mẫu | Đúng | Sai | Accuracy |
|---|---|---:|---:|---:|---:|
| DeepSeek-R1-Distill-Qwen-7B | Baseline | 2,800 | 2,485 | 315 | 88.75% |
| DeepSeek-R1-Distill-Qwen-7B | CoT | 2,800 | 2,705 | 95 | 96.61% |
| DeepSeek-R1-0528-Qwen3-8B | Baseline | 2,800 | 2,727 | 73 | 97.39% |
| DeepSeek-R1-0528-Qwen3-8B | CoT | 2,800 | 2,742 | 58 | 97.93% |
| GPT-5.4 Nano | Baseline | 2,800 | 2,507 | 293 | 89.54% |
| GPT-5.4 Nano | CoT | 2,800 | 2,455 | 345 | 87.68% |
| Deepseek-Distill-7B-ProofWriter-sft | Async server | 2,800 | 2,354 | 446 | 84.07% |

Kết quả tốt nhất thuộc về `DeepSeek-R1-0528-Qwen3-8B` với phương pháp CoT, đạt **97.93%**. Baseline của cùng model cũng rất cao, đạt **97.39%**. Điều này cho thấy model 8B có khả năng suy luận logic tốt trên ProntoQA ngay cả khi không dùng prompt CoT quá phức tạp.

`DeepSeek-R1-Distill-Qwen-7B` có sự cải thiện rất rõ khi chuyển từ Baseline sang CoT: từ **88.75%** lên **96.61%**. Đây là mức tăng **7.86 điểm phần trăm**, cho thấy CoT đặc biệt hữu ích với model 7B.

Với `GPT-5.4 Nano`, Baseline đạt **89.54%**, cao hơn CoT **87.68%**. Điều này cho thấy CoT không phải lúc nào cũng cải thiện kết quả; với model nhỏ hơn, yêu cầu sinh suy luận dài có thể làm tăng khả năng đi lệch hoặc chọn nhãn `unknown`.

Model fine-tuned `hai1710/Deepseek-Distill-7B-ProofWriter-sft` đạt **84.07%**. Kết quả này thấp hơn các model DeepSeek gốc trong pipeline, nhưng đây là model được deploy riêng qua server và có lỗi invalid đáng kể do format output.

## 4. Kết quả theo category

### 4.1. DeepSeek-R1-Distill-Qwen-7B

| Phương pháp | Category | Số mẫu | Đúng | Accuracy | Proof accuracy TB | Avg time |
|---|---|---:|---:|---:|---:|---:|
| Baseline | baseline | 1,000 | 875 | 87.50% | 76.25% | 3.75s |
| Baseline | deep_logic | 300 | 269 | 89.67% | 80.40% | 4.15s |
| Baseline | robustness | 1,500 | 1,341 | 89.40% | 72.52% | 4.21s |
| CoT | baseline | 1,000 | 981 | 98.10% | 84.44% | 11.12s |
| CoT | deep_logic | 300 | 278 | 92.67% | 75.83% | 16.09s |
| CoT | robustness | 1,500 | 1,446 | 96.40% | 85.34% | 11.55s |

Với model 7B, CoT cải thiện mạnh ở cả ba nhóm. Nhóm baseline tăng từ **87.50%** lên **98.10%**, nhóm robustness tăng từ **89.40%** lên **96.40%**. Riêng nhóm deep_logic tăng ít hơn, từ **89.67%** lên **92.67%**, cho thấy các bài logic sâu vẫn khó hơn.

### 4.2. DeepSeek-R1-0528-Qwen3-8B

| Phương pháp | Category | Số mẫu | Đúng | Accuracy | Proof accuracy TB | Avg time |
|---|---|---:|---:|---:|---:|---:|
| Baseline | baseline | 1,000 | 990 | 99.00% | 72.47% | 4.55s |
| Baseline | deep_logic | 300 | 286 | 95.33% | 82.44% | 4.52s |
| Baseline | robustness | 1,500 | 1,451 | 96.73% | 78.58% | 4.44s |
| CoT | baseline | 1,000 | 988 | 98.80% | 46.89% | 13.47s |
| CoT | deep_logic | 300 | 292 | 97.33% | 55.46% | 14.72s |
| CoT | robustness | 1,500 | 1,462 | 97.47% | 73.59% | 15.46s |

Model 8B đạt kết quả rất cao. CoT giúp tăng accuracy tổng từ **97.39%** lên **97.93%**, nhưng làm thời gian trung bình tăng từ **4.49s** lên **14.67s**. Điều này cho thấy CoT chỉ cải thiện nhẹ về final answer nhưng tốn thời gian hơn nhiều.

Điểm đáng chú ý là `proof_accuracy` trung bình của CoT thấp hơn baseline, dù final accuracy cao hơn. Điều này có thể xảy ra khi mô hình đưa ra nhãn cuối đúng nhưng proof sinh ra không khớp hoàn toàn với chuỗi tham chiếu, hoặc cách tính proof accuracy khắt khe với từng bước suy luận.

### 4.3. GPT-5.4 Nano

| Phương pháp | Category | Số mẫu | Đúng | Accuracy | Invalid |
|---|---|---:|---:|---:|---:|
| Baseline | baseline | 1,000 | 903 | 90.30% | 0 |
| Baseline | deep_logic | 300 | 250 | 83.33% | 0 |
| Baseline | robustness | 1,500 | 1,354 | 90.27% | 0 |
| CoT | baseline | 1,000 | 871 | 87.10% | 0 |
| CoT | deep_logic | 300 | 236 | 78.67% | 0 |
| CoT | robustness | 1,500 | 1,348 | 89.87% | 1 |

Với GPT-5.4 Nano, Baseline tốt hơn CoT. Nhóm deep_logic là nhóm khó nhất, chỉ đạt **83.33%** ở Baseline và **78.67%** ở CoT. CoT làm giảm kết quả ở cả ba category, đặc biệt giảm mạnh ở deep_logic.

### 4.4. Deepseek-Distill-7B-ProofWriter-sft

| Category | Số mẫu | Đúng | Accuracy | Invalid | Invalid rate |
|---|---:|---:|---:|---:|---:|
| baseline | 1,000 | 884 | 88.40% | 40 | 4.00% |
| deep_logic | 300 | 244 | 81.33% | 14 | 4.67% |
| robustness | 1,500 | 1,226 | 81.73% | 98 | 6.53% |

Model fine-tuned có kết quả tốt nhất ở nhóm baseline, nhưng giảm rõ ở deep_logic và robustness. Nhóm robustness có invalid rate cao nhất, cho thấy output format dễ bị lệch khi context có nhiều nhiễu hoặc yêu cầu kiểm tra ổn định.

## 5. Phân tích lỗi theo mô hình

### 5.1. DeepSeek-R1-Distill-Qwen-7B

| Phương pháp | Tổng lỗi | Accuracy | Nhận xét lỗi |
|---|---:|---:|---|
| Baseline | 315 | 88.75% | Lỗi chủ yếu do suy luận chưa đủ bước hoặc kết luận cuối chưa ổn định |
| CoT | 95 | 96.61% | CoT giảm lỗi mạnh, đặc biệt ở baseline và robustness |

Với model 7B, CoT là cải thiện rõ rệt. Số lỗi giảm từ **315** xuống còn **95**, tức giảm **220 lỗi**. Điều này chứng minh rằng với model 7B, prompt suy luận từng bước giúp mô hình nối các rule/fact tốt hơn và đưa ra kết luận cuối ổn định hơn.

Tuy nhiên, category deep_logic vẫn còn 22 lỗi trong cấu hình CoT. Đây là nhóm yêu cầu nhiều bước suy luận, nên mô hình vẫn có thể bỏ sót rule trung gian hoặc mất dấu thực thể.

### 5.2. DeepSeek-R1-0528-Qwen3-8B

| Phương pháp | Tổng lỗi | Accuracy | Nhận xét lỗi |
|---|---:|---:|---|
| Baseline | 73 | 97.39% | Lỗi ít, chủ yếu nằm ở deep_logic và robustness |
| CoT | 58 | 97.93% | Tốt nhất toàn bộ thực nghiệm, nhưng chậm hơn baseline |

Model 8B có lỗi rất thấp. Baseline chỉ sai **73/2800** mẫu, CoT sai **58/2800** mẫu. CoT giảm thêm **15 lỗi**, nhưng thời gian chạy tăng khoảng 3.3 lần.

Do đó, nếu ưu tiên accuracy tối đa, CoT là lựa chọn tốt nhất. Nếu ưu tiên tốc độ, Baseline của model 8B đã đủ mạnh vì đạt **97.39%** với thời gian trung bình chỉ **4.49s**.

### 5.3. GPT-5.4 Nano

| Phương pháp | Tổng lỗi | False | Unknown | Invalid | Accuracy |
|---|---:|---:|---:|---:|---:|
| Baseline | 293 | 144 | 149 | 0 | 89.54% |
| CoT | 345 | 40 | 304 | 1 | 87.68% |

Với GPT-5.4 Nano, Baseline sai 293 mẫu. Trong đó có **144 lỗi false** và **149 lỗi unknown**. Hai loại lỗi gần như cân bằng.

Khi chuyển sang CoT, số lỗi tăng lên 345. Đáng chú ý, lỗi `false` giảm từ **144** xuống **40**, nhưng lỗi `unknown` tăng mạnh từ **149** lên **304**. Điều này cho thấy CoT làm model thận trọng hơn: nó ít kết luận sai thành `false`, nhưng lại có xu hướng trả lời `unknown` quá nhiều.

Vì toàn bộ gold trong tập này là `true`, việc tăng dự đoán `unknown` làm accuracy giảm rõ rệt.

### 5.4. Deepseek-Distill-7B-ProofWriter-sft

| Nhóm lỗi | Số lượng | Tỷ lệ toàn tập | Tỷ lệ trong tổng lỗi |
|---|---:|---:|---:|
| Dự đoán `unknown` thay vì `true` | 160 | 5.71% | 35.87% |
| Không parse được đáp án | 152 | 5.43% | 34.08% |
| Dự đoán `false` thay vì `true` | 134 | 4.79% | 30.04% |

Tổng lỗi của model fine-tuned là **446/2800** mẫu. Lỗi lớn nhất là trả lời `unknown`, sau đó là invalid và false.

Nhóm invalid khá lớn, chiếm **152 mẫu**. Đây là điểm cần chú ý vì invalid không hẳn là lỗi suy luận; nhiều trường hợp có thể do mô hình sinh output không đúng format hoặc parser không trích xuất được nhãn cuối.

## 6. So sánh các xu hướng lỗi

### 6.1. CoT giúp mạnh với DeepSeek 7B

DeepSeek 7B tăng từ **88.75%** lên **96.61%** khi dùng CoT. Đây là cải thiện lớn nhất trong toàn bộ thực nghiệm. Với model này, reasoning từng bước giúp giảm lỗi suy luận logic.

### 6.2. CoT chỉ cải thiện nhẹ với DeepSeek 8B

DeepSeek 8B đã rất mạnh ở Baseline. CoT chỉ tăng từ **97.39%** lên **97.93%**, nhưng thời gian tăng từ **4.49s** lên **14.67s**. Vì vậy, CoT có lợi về accuracy nhưng không tối ưu về chi phí thời gian.

### 6.3. CoT làm GPT-5.4 Nano thận trọng quá mức

GPT-5.4 Nano CoT giảm lỗi `false`, nhưng tăng mạnh lỗi `unknown`. Đây là dấu hiệu model nhỏ hơn khi được yêu cầu reasoning dài có xu hướng né kết luận và chọn `unknown`.

### 6.4. Model fine-tuned cần cải thiện format output

Model `hai1710/Deepseek-Distill-7B-ProofWriter-sft` có **152 invalid outputs**. Đây là nhóm lỗi có thể cải thiện bằng prompt hoặc reward format mà không nhất thiết phải thay đổi kiến trúc model.

## 7. Nhận xét chung

Kết quả trên ProntoQA cho thấy model tốt nhất trong đồ án là `DeepSeek-R1-0528-Qwen3-8B` với CoT, đạt **97.93%**. Tuy nhiên, nếu xét cân bằng giữa tốc độ và độ chính xác, Baseline của cùng model cũng rất đáng chú ý vì đạt **97.39%** với thời gian thấp hơn nhiều.

`DeepSeek-R1-Distill-Qwen-7B` cho thấy hiệu quả rõ ràng của CoT. Điều này phù hợp với đặc trưng của ProntoQA: mô hình cần nối các luật logic theo từng bước để chứng minh truy vấn.

`GPT-5.4 Nano` có kết quả khá tốt ở Baseline nhưng CoT lại làm giảm accuracy do tăng dự đoán `unknown`. Điều này cho thấy prompt dài hơn không luôn tốt hơn, đặc biệt với model nhỏ hoặc model thiên về trả lời an toàn.

Model fine-tuned ProofWriter đạt **84.07%**, thấp hơn các model nền mạnh hơn, nhưng vẫn cho thấy khả năng học task. Điểm yếu chính là invalid output và lỗi `unknown`.

## 8. Hướng cải thiện

Các hướng cải thiện chính:

| Vấn đề | Hướng xử lý |
|---|---|
| Invalid output | Ép format `<answer>True</answer>` hoặc `Final answer: True` |
| Trả lời `unknown` quá nhiều | Bổ sung mẫu suy luận nhiều bước có gold `true` |
| CoT làm output dài và lệch | Rút gọn CoT, yêu cầu proof ngắn |
| Proof accuracy thấp dù final đúng | Tối ưu prompt để proof khớp từng bước hơn |
| Robustness thấp | Tăng dữ liệu có nhiễu và rule không liên quan |

Với RL/GRPO, reward nên gồm:

| Điều kiện | Reward |
|---|---:|
| Đúng nhãn cuối | +1.0 |
| Sai nhãn | -0.5 |
| Không parse được | -1.0 |
| Đúng format | +0.1 |
| Trả lời `unknown` sai khi gold là `true` | -0.5 |

## 9. Kết luận

Thực nghiệm ProntoQA cho thấy hiệu năng phụ thuộc mạnh vào cả model và prompting strategy. Kết quả tốt nhất là:

```text
DeepSeek-R1-0528-Qwen3-8B + CoT: 97.93%
```

Kết quả cân bằng tốt giữa tốc độ và accuracy là:

```text
DeepSeek-R1-0528-Qwen3-8B + Baseline: 97.39%
```

Với model 7B, CoT là chiến lược rất hiệu quả, giúp tăng accuracy từ **88.75%** lên **96.61%**. Với GPT-5.4 Nano, CoT không hiệu quả vì làm tăng mạnh lỗi `unknown`.

Nhìn chung, ProntoQA là bộ dữ liệu phù hợp để đánh giá suy luận logic có cấu trúc. Các lỗi phổ biến nhất gồm suy luận thiếu bước, dự đoán `unknown` quá nhiều, và output không đúng format. Vì vậy, ngoài cải thiện model, cần chú ý mạnh đến prompt format, parser và reward cho định dạng đáp án cuối.
