# Game24 RL Dataset Analysis

## 1. Mục tiêu phân tích

Script này phân tích bộ dữ liệu Game24 dùng cho giai đoạn học tăng cường, đặc biệt là GRPO/RL sau SFT. Trọng tâm là kiểm tra chất lượng prompt, độ đa dạng puzzle, phân bố độ khó, nguồn sinh trace, khả năng rò rỉ giữa train/dev/test và tính hợp lệ của lời giải tham chiếu.

## 2. File dữ liệu

| Split | Path | Samples |
|---|---|---:|
| Train | `D:\DATN\traning_data\game24\stage2_train_3k.jsonl` | 3000 |
| Dev | `D:\DATN\traning_data\game24\stage2_dev_300.jsonl` | 300 |
| Test | `D:\DATN\traning_data\game24\stage2_test_300.jsonl` | 300 |
| Total |  | 3600 |

## 3. Chiến lược tạo dữ liệu

Báo cáo sinh dữ liệu stage 2 cho thấy dữ liệu được tạo theo hướng ưu tiên chất lượng: chỉ giữ correct traces hợp lệ, loại trùng lặp exact trace, loại trùng theo canonical expression, sau đó lấy mẫu theo curriculum/difficulty để tạo tập train/dev. Đây là chiến lược phù hợp với RL cho reasoning vì prompt cần đa dạng, lời giải tham chiếu cần sạch, và các mức độ khó phải đủ cân bằng để reward không bị lệch về bài quá dễ.

Các chỉ số từ `stage2_report.json`:

```json
{
  "raw_correct_rows": 31151,
  "valid_correct_traces": 31151,
  "raw_failed_rows_metadata": 733537,
  "exact_trace_duplicates_removed": 17464,
  "canonical_duplicates_removed": 10547,
  "canonical_supplement_added": 1860,
  "clean_pool": 5000,
  "train_samples": 3000,
  "dev_samples": 300,
  "train_unique_puzzles": 624,
  "dev_unique_puzzles": 38,
  "train_difficulty": {
    "medium": 1200,
    "hard": 900,
    "easy": 600,
    "very_hard": 300
  },
  "dev_difficulty": {
    "medium": 102,
    "hard": 98,
    "easy": 60,
    "very_hard": 40
  },
  "train_source": {
    "CoT": 1557,
    "BFS": 1404,
    "MCTS": 39
  },
  "dev_source": {
    "CoT": 179,
    "BFS": 121
  },
  "train_out": "D:\\DATN\\traning_data\\game24\\stage2_train_3k.jsonl",
  "dev_out": "D:\\DATN\\traning_data\\game24\\stage2_dev_300.jsonl"
}
```

## 4. Phân bố split

| split_eval | count | percent |
| --- | --- | --- |
| train | 3000 | 83.3333 |
| dev | 300 | 8.3333 |
| test | 300 | 8.3333 |

## 5. Phân bố độ khó

| difficulty | count | percent |
| --- | --- | --- |
| medium | 1404 | 39.0 |
| hard | 1096 | 30.4444 |
| easy | 720 | 20.0 |
| very_hard | 380 | 10.5556 |

Nhận xét: tập RL nên có nhiều bài medium/hard để mô hình học search và reasoning, nhưng vẫn cần một phần easy để giữ ổn định reward trong giai đoạn đầu. Nếu very_hard quá nhiều, policy dễ nhận reward âm liên tục và học kém ổn định.

## 6. Nguồn sinh trace

| source_type | count | percent |
| --- | --- | --- |
| CoT | 1915 | 53.1944 |
| BFS | 1646 | 45.7222 |
| MCTS | 39 | 1.0833 |

Nhận xét: dữ liệu có nhiều nguồn như BFS, CoT và MCTS. BFS giúp đảm bảo tính đúng và cấu trúc bước rõ ràng; CoT giúp trace tự nhiên hơn; MCTS nếu có sẽ tăng diversity cho các đường giải khó.

## 7. Kiểm tra tính hợp lệ lời giải

| Chỉ số | Giá trị |
|---|---:|
| Có expression | 100.00% |
| Expression tính ra 24 | 100.00% |
| Dùng đúng 4 số | 99.72% |
| Hợp lệ hoàn toàn | 99.72% |
| Số mẫu lỗi | 10 |

## 8. Độ đa dạng và trùng lặp

| Chỉ số | Giá trị |
|---|---:|
| Unique puzzles | 662 |
| Unique canonical expressions | 2482 |
| Duplicate puzzle rows | 2938 |
| Duplicate canonical expression rows | 1118 |

## 9. Kiểm tra leakage train/dev/test

| split | puzzle_overlap | canonical_expr_overlap |
| --- | --- | --- |
| dev | 0 | 0 |
| test | 0 | 0 |

Nếu `puzzle_overlap` lớn, kết quả dev/test có thể cao hơn thực tế vì model đã thấy cùng puzzle trong train. Với đánh giá RL nghiêm túc, nên ưu tiên tách theo `puzzle_key`, không chỉ tách theo dòng.

## 10. Thống kê độ dài và độ khó

```json
{
  "difficulty_score": {
    "count": 3600,
    "min": 1.8,
    "max": 6.22,
    "mean": 2.745,
    "median": 2.21
  },
  "solution_count": {
    "count": 3600,
    "min": 1.0,
    "max": 24.0,
    "mean": 6.858333333333333,
    "median": 6.0
  },
  "failed_trace_count": {
    "count": 3600,
    "min": 564.0,
    "max": 1365.0,
    "mean": 1004.3861111111111,
    "median": 1011.0
  },
  "prompt_chars": {
    "count": 3600,
    "min": 133.0,
    "max": 137.0,
    "mean": 134.195,
    "median": 134.0
  },
  "reference_chars": {
    "count": 3600,
    "min": 148.0,
    "max": 215.0,
    "mean": 157.33972222222224,
    "median": 157.0
  },
  "thought_steps": {
    "count": 3600,
    "min": 3.0,
    "max": 3.0,
    "mean": 3.0,
    "median": 3.0
  }
}
```

## 11. Tần suất số

| number | count |
| --- | --- |
| 1 | 1185 |
| 2 | 1260 |
| 3 | 1283 |
| 4 | 1445 |
| 5 | 792 |
| 6 | 1235 |
| 7 | 864 |
| 8 | 1202 |
| 9 | 832 |
| 10 | 835 |
| 11 | 868 |
| 12 | 1721 |
| 13 | 878 |

## 12. Tần suất phép toán trong lời giải tham chiếu

| operator | count |
| --- | --- |
| * | 3125 |
| + | 3296 |
| - | 3156 |
| / | 1234 |

## 13. Kết luận dùng cho báo cáo

Bộ dữ liệu Game24 stage 2 được thiết kế cho học tăng cường bằng cách giữ lại các prompt sạch, có lời giải đúng, có phân bố độ khó theo curriculum và có thông tin reward rõ ràng. Các trường như `solution_count`, `failed_trace_count`, `difficulty_score`, `partial_states` và `reward_spec` giúp phân tích độ khó, khả năng sinh reward và chất lượng rollout. Đây là dạng dữ liệu phù hợp để dùng làm prompt set cho GRPO: mô hình sinh nhiều lời giải cho cùng một puzzle, reward function kiểm tra biểu thức có bằng 24 hay không, có dùng đúng 4 số hay không, và có đúng định dạng hay không.

Các biểu đồ và bảng chi tiết được lưu trong:

`D:\DATN\analysis\game24_rl_dataset_analysis`
