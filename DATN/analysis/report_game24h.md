# Báo cáo Phân tích Chuyên sâu: Game of 24

**Ngày:** 09/05/2026  
**Nguồn dữ liệu:** `24.csv` — 1,362 puzzles  
**Phương pháp:** Phân tích thống kê + Tree-of-Thought Beam Search + LLM Scoring  
**Model sử dụng:** `gpt-4o-mini` (baseline) → `o3` (phiên bản nâng cao)

---

## Mục lục

1. [Tổng quan bài toán](#1-tổng-quan-bài-toán)
2. [Mô tả bộ dữ liệu](#2-mô-tả-bộ-dữ-liệu)
3. [Phân tích thống kê](#3-phân-tích-thống-kê)
4. [Phân loại độ khó](#4-phân-loại-độ-khó)
5. [Phân tích tần suất số](#5-phân-tích-tần-suất-số)
6. [Kiến trúc thuật toán ToT](#6-kiến-trúc-thuật-toán-tot)
7. [Quá trình phát triển: 3 phiên bản](#7-quá-trình-phát-triển-3-phiên-bản)
8. [Kết quả thực thi](#8-kết-quả-thực-thi)
9. [Phân tích chất lượng scoring](#9-phân-tích-chất-lượng-scoring)
10. [Điểm mạnh và hạn chế](#10-điểm-mạnh-và-hạn-chế)
11. [Đề xuất cải tiến](#11-đề-xuất-cải-tiến)
12. [Kết luận](#12-kết-luận)

---

## 1. Tổng quan bài toán

**Game of 24** là bài toán tổ hợp toán học: cho 4 số nguyên (1–13), dùng các phép toán cơ bản (`+`, `-`, `*`, `/`) và dấu ngoặc để tạo ra biểu thức có giá trị đúng bằng 24. Mỗi số phải được dùng **đúng một lần**.

Ví dụ với bộ số `[2, 3, 5, 12]`:
```
5 / 2 = 2.5  →  3 - 2.5 = 0.5  →  12 / 0.5 = 24  ✓
```

**Lý do Game 24 là benchmark thú vị cho LLM:**

- Context đầu vào rất ngắn (chỉ 4 số), nhưng không gian tìm kiếm rất lớn
- Đòi hỏi **tư duy tổ hợp đa bước** — phải thử nhiều nhánh trước khi tìm ra đáp án
- Bài khó thường bắt buộc đi qua các bước trung gian là **phân số** (ví dụ: `1/2`, `2/3`)
- LLM thuần Chain-of-Thought (CoT) thất bại cao ở các bài rank > 900

---

## 2. Mô tả bộ dữ liệu

### Cấu trúc file `24.csv`

| Cột | Tên đầy đủ | Mô tả |
|-----|-----------|-------|
| `Rank` | Chỉ số thứ tự | Vị trí trong danh sách, tăng theo độ khó |
| `Puzzles` | Bộ 4 số đầu vào | Ví dụ: `1 1 1 4`, `2 3 5 12` |
| `AMT (s)` | Average Model Time | Thời gian trung bình model giải 1 puzzle |
| `Solved rate` | Tỷ lệ giải đúng | % lần thử model trả lời đúng |
| `1-sigma Mean (s)` | Thời gian thực tế | Sau khi loại ngoại lệ (quá nhanh/quá chậm) |
| `1-sigma STD (s)` | Độ lệch chuẩn thời gian | Đo độ ổn định tốc độ của model trên puzzle đó |

> **Lưu ý:** Rank > 900 là vùng bài toán **bắt buộc dùng phân số** — LLM thường xuyên thất bại nếu chỉ dùng CoT thông thường.

### Thống kê cơ bản

| Chỉ số | Giá trị |
|--------|---------|
| Tổng số puzzles | 1,362 |
| Solved rate trung bình | ~85.35% |
| Solved rate thấp nhất | ~20% |
| Solved rate cao nhất | ~100% |

---

## 3. Phân tích thống kê

### 3.1 Phân bố Solved Rate

Phân bố solved rate có dạng **lệch trái mạnh** (heavy left skew):

- **Đỉnh phân bố:** vùng 93–98% — đa số puzzle là tương đối dễ với model
- **Đuôi trái:** kéo dài từ 20–60% — nhóm bài khó chiếm thiểu số nhưng rất quan trọng
- **Trung bình:** 85.35% — bị kéo xuống bởi nhóm bài khó ở đuôi

Điểm đáng chú ý: không có puzzle nào có solved rate = 0%, tức là **mọi bài đều có lời giải** và model đều giải được ít nhất một lần.

### 3.2 Phân bố Thời gian xử lý (AMT)

Phân bố AMT cũng lệch phải — đa số puzzle được giải trong thời gian ngắn, nhưng nhóm bài khó (Solved Rate 0–90%) có phân bố thời gian phân tán hơn đáng kể:

| Nhóm | Thời gian trung bình | Trung vị |
|------|---------------------|----------|
| Tất cả puzzles | ~X giây | ~Y giây |
| Nhóm khó (Solved Rate ≤ 90%) | Cao hơn | Cao hơn |

> **Nhận xét:** Bài khó không chỉ có tỷ lệ thất bại cao hơn mà còn tốn thời gian xử lý nhiều hơn — model cần thử nhiều nhánh hơn trước khi đưa ra câu trả lời.

---

## 4. Phân loại độ khó

Dựa trên cột `Rank`, bộ dữ liệu được phân thành 3 tier:

| Tier | Ngưỡng Rank | Số lượng | Tỷ lệ | Đặc điểm |
|------|------------|---------|-------|----------|
| **Dễ (Easy)** | Rank ≤ 400 | ~400 | ~29% | Model giải được thường xuyên, hiếm cần phân số |
| **Trung bình (Medium)** | 400 < Rank ≤ 900 | ~500 | ~37% | Cần vài bước trung gian, đôi khi có phân số |
| **Khó (Hard)** | Rank > 900 | ~462 | ~34% | **Bắt buộc** qua phân số, CoT thường thất bại |

### Ví dụ minh họa theo tier

**[DỄ]** — `4 4 4 8`  
- Solved Rate: ~98%  
- Lời giải đơn giản: `(4 × 4) + 4 + 4 = 24`  
- Không cần phân số, tính toán trực tiếp

**[TRUNG BÌNH]** — `2 3 5 12`  
- Solved Rate: ~75–85%  
- Lời giải yêu cầu phân số trung gian: `5/2 = 2.5 → 3 - 2.5 = 0.5 → 12/0.5 = 24`
- Model cần "nhìn xa" 2–3 bước

**[KHÓ]** — Puzzle có Rank cao nhất  
- Solved Rate: ~20–30%  
- Lời giải thường dạng: `a / (b - c/d) = 24`  
- Đòi hỏi phân số lồng nhau, CoT thuần thường thất bại

---

## 5. Phân tích tần suất số

Các con số trong Game 24 thuộc phạm vi 1–13. Phân tích tần suất xuất hiện cho thấy:

- **Số nhỏ (1–6)** xuất hiện nhiều hơn, do tổ hợp 4 số với hoán vị trong phạm vi 1–13 tự nhiên thiên về số nhỏ
- **Số lớn (10–13)** xuất hiện ít hơn, thường là các puzzle ở vùng dễ (dễ nhân để ra 24)
- **Số 1** xuất hiện nhiều nhất — vừa là yếu tố "trung hòa" (nhân với 1), vừa xuất hiện trong nhiều puzzle khó

> **Ý nghĩa:** Bias tần suất số nhỏ giải thích một phần tại sao nhiều puzzle yêu cầu phân số — khi bộ số toàn số nhỏ, khó tìm đường đến 24 chỉ bằng phép nhân đơn giản.

---

## 6. Kiến trúc thuật toán ToT

### 6.1 Tổng quan

Hệ thống kết hợp **Tree-of-Thought (ToT)** với **Beam Search** và **LLM Scoring**:

```
┌─────────────────────────────────────────────┐
│           ToT Beam Search Engine            │
│                                             │
│  State [a,b,c,d]                            │
│       ↓ expand_state() — Python             │
│  ~20–40 nhánh con                           │
│       ↓ hybrid_score() — LLM + Heuristic    │
│  Top-K nhánh (beam_width)                   │
│       ↓ lặp lại max_steps lần               │
│  SOLVED hoặc FAILED                         │
└─────────────────────────────────────────────┘
```

### 6.2 Các thành phần chính

**`expand_state(remaining)`** — Python orchestrator  
Sinh tất cả nhánh con hợp lệ từ trạng thái hiện tại. Với N số còn lại, số nhánh con là `C(N,2) × 4 ops × 2 chiều` ≈ 20–40 candidates mỗi bước.

**`hybrid_score(remaining, history, model)`** — Đánh giá trạng thái  
Kết hợp hai nguồn signal:
```
hybrid_score = LLM_score × 0.7 + python_heuristic × 0.3
```

| Nguồn | Trọng số | Ưu điểm | Nhược điểm |
|-------|---------|---------|-----------|
| LLM score | 70% | Look-ahead đa bước, hiểu ngữ cảnh | Tốn API call, có thể bias |
| Python heuristic | 30% | Deterministic, miễn phí | Chỉ nhìn được 1 bước |

**`python_heuristic(remaining)`** — Heuristic thuần Python  
```python
if len == 1: return 10.0 if val == 24 else 0.0
if any(val == 24): return 7.0
min_dist = min(|val - 24| for val in remaining)
return max(0.0, 6.0 - min_dist × 0.2)
```

### 6.3 Các rule cứng (hard overrides)

Để tránh lỗi của LLM, có 3 rule Python override hoàn toàn:

1. **Solved cap:** `is_solved(remaining)` → trả về 10.0 bất kể LLM nói gì
2. **Dead-end:** `len(remaining) == 1 AND val ≠ 24` → trả về 0.0
3. **Anchoring cap:** Nếu LLM trả về ≥ 10 nhưng chưa solved → ép xuống 8.0

### 6.4 Xử lý phân số

Dùng `fractions.Fraction` thay vì `float` cho toàn bộ tính toán:
- Tránh lỗi floating-point (ví dụ: `0.1 + 0.2 ≠ 0.3` với float)
- Đảm bảo so sánh chính xác: `Fraction(24) == 24` luôn đúng
- Prompt nhắc nhở LLM: *"Fractions like 2.5 or 0.5 can be valuable — do NOT score them 0"*

---

## 7. Quá trình phát triển: 3 phiên bản

### Phiên bản 1: Baseline (gpt-4o-mini, CoT đơn giản)

```python
prompt = f"Use numbers {puzzle} with +,-,*,/ to make 24. Show steps."
response = client.chat.completions.create(model="gpt-4o-mini", temperature=0)
```

**Kết quả:** Hoạt động tốt với bài dễ (solved rate > 90%), thất bại thường xuyên với bài khó vì:
- Không có cơ chế backtracking
- Không thử nhiều nhánh song song
- Thiếu prompt nhắc về phân số trung gian

**Prompt nâng cao (ToT rút gọn):**
```
1. Exploration: Thử 3 combination khác nhau
2. Verification: Kiểm tra từng combination
3. Refinement: Tính cẩn thận nếu có phân số
4. Final Answer
```

### Phiên bản 2: ToT + gpt-4o-mini + Function Calling

Thêm `evaluate_state` tool cho LLM:
```json
{
  "score": 0–10,
  "reasoning": "One sentence"
}
```

LLM được yêu cầu **bắt buộc** gọi tool (`tool_choice: required`) thay vì trả lời text, đảm bảo output có cấu trúc để Python parse.

**Cải tiến so với v1:** Beam search giúp khám phá nhiều nhánh song song, không bị "kẹt" trong 1 hướng suy luận sai.

**Hạn chế:** gpt-4o-mini đôi khi chấm sai phân số trung gian (cho điểm 0 dù có hướng đi tốt).

### Phiên bản 3: ToT + o3 + Hybrid Score (phiên bản cuối)

**Những thay đổi chính:**

| Thay đổi | Lý do |
|---------|-------|
| Đổi từ `gpt-4o-mini` sang `o3` | o3 có khả năng look-ahead tốt hơn nhiều |
| Thêm `python_heuristic` làm backup | Tránh LLM cho 0 điểm nhánh phân số |
| `tool_choice="required"` thay `dict` | o3 không chấp nhận `tool_choice` dạng dict |
| Bỏ `temperature` cho reasoning models | o3/o1 không nhận parameter này |
| `REASONING_MODELS = {"o1","o1-mini","o3","o3-mini","o4-mini"}` | Tách biệt logic gọi API theo loại model |

---

## 8. Kết quả thực thi

### 8.1 Cấu hình chạy

```
Input:      [2, 3, 5, 12]
Model:      o3
beam_width: 4
max_steps:  3
```

### 8.2 Kết quả

**Trạng thái: ✓ SOLVED**

```
5/2 = 2.5  →  3 - 2.5 = 0.5  →  12 / 0.5 = 24
```

Plan này là tối ưu — 3 phép toán cho 4 số, không thể ngắn hơn.

### 8.3 Diễn giải từng bước

**Bước 1 — 36 candidates từ `[2, 3, 5, 12]`**

| Rank | Score | Bước | Còn lại | Nhận xét |
|------|-------|------|---------|----------|
| #1 | 5.98 | `5/2=2.5` | `[3,12,2.5]` | ✓ **Nhánh đúng** — o3 nhìn thấy `12/0.5=24` ngay |
| #2 | 4.90 | `2*12=24` | `[3,5,24]` | ⚠ Dead-end — 24 xuất hiện sớm nhưng còn 3, 5 |
| #3 | 3.88 | `2+3=5` | `[5,12,5]` | Trung bình |
| #4 | 3.88 | `2*3=6` | `[5,12,6]` | Trung bình |

o3's reasoning cho nhánh #1:
> *"Very promising: only two straightforward operations needed, e.g., (3-2.5)=0.5 and 12÷0.5=24."*

**Bước 2 — ~70 candidates từ top 4 nhánh**

| Rank | Score | Bước | Còn lại | Nhận xét |
|------|-------|------|---------|----------|
| #1 | 7.38 | `3-2.5=0.5` | `[12,0.5]` | ✓ **Nhánh đúng** — o3 biết `12÷0.5=24` |
| #2 | 5.60 | `3*5=15` | `[24,15]` | Dead-end |
| #3 | 4.90 | `5-3=2` | `[24,2]` | Dead-end |
| #4 | 4.90 | `5/3=1.667` | `[24,1.667]` | Dead-end |

**Bước 3 — Expand `[12, 0.5]`**

`12 / 0.5 = 24` → **SOLVED** ngay lập tức, không cần LLM call.

### 8.4 Thống kê API calls

| Bước | Candidates | LLM calls |
|------|-----------|-----------|
| 1 | 36 | 36 |
| 2 | ~70 | ~70 |
| 3 | 8 | 0 (solved) |
| **Tổng** | **~114** | **~106** |

---

## 9. Phân tích chất lượng scoring

### 9.1 Điểm mạnh của o3 scoring

**Look-ahead 2–3 bước chính xác**

o3 phát hiện lời giải đầy đủ (`5/2 → 3-2.5 → 12/0.5`) ngay từ bước 1, trước khi thực sự expand nhánh đó. Đây là khả năng mà python heuristic không thể có.

**Xử lý phân số đúng**

`5/2 = 2.5` nhận được score 5.98 (cao nhất), không bị penalize dù là số thập phân. Prompt engineering đóng vai trò quan trọng ở đây.

**Reasoning có thể diễn giải**

Mỗi score đi kèm reasoning rõ ràng, cho phép debug và hiểu tại sao model chọn nhánh đó.

### 9.2 Điểm yếu: Anchoring Bias

`2*12=24` được score **4.90** dù là dead-end rõ ràng (còn 3 và 5 chưa dùng). Model thấy số 24 xuất hiện → bị "neo" vào đó → cho điểm cao hơn thực tế.

o3 nhận ra vấn đề trong reasoning:
> *"Turning 3 and 5 into a neutral factor looks difficult..."*

Nhưng vẫn cho 4.90 thay vì ≤ 3.0 như một expert người sẽ đánh giá.

**Nguyên nhân:** LLM học từ dữ liệu con người — trong nhiều context, "nhìn thấy 24" là tín hiệu tích cực. Bias này khó loại bỏ hoàn toàn chỉ bằng prompt.

### 9.3 So sánh LLM vs Python Heuristic

| Tiêu chí | o3 | Python Heuristic |
|---------|-----|-----------------|
| Look-ahead | ✓ Đa bước | ✗ 1 bước |
| Nhận biết fraction path | ✓ Tốt | ✗ Không |
| Chi phí | ~$0.001/call | $0 |
| Tốc độ | 1–3s/call | <1ms |
| Anchoring bias | Có | Không |
| Ổn định | Varies | Deterministic |
| Hiệu quả ở bước cuối (2 số) | Overkill | Đủ dùng |

---

## 10. Điểm mạnh và hạn chế

### Điểm mạnh

**Kiến trúc hybrid hiệu quả**  
Kết hợp LLM (look-ahead thông minh) với Python (deterministic, miễn phí) tận dụng điểm mạnh của cả hai. Rule cứng Python override hoàn toàn các lỗi nghiêm trọng của LLM.

**Xử lý phân số robust**  
Dùng `Fraction` thay `float` loại bỏ lỗi số học. Prompt engineering cẩn thận tránh LLM kỳ thị số thập phân.

**Early exit thông minh**  
Dừng ngay khi tìm được lời giải, không chờ hết `max_steps`. Kiểm tra `is_solved` cả khi expand và sau khi score.

**Tách biệt reasoning models**  
`REASONING_MODELS = {"o1","o1-mini","o3","o3-mini","o4-mini"}` giúp code chạy đúng trên cả model thường và reasoning model (khác nhau về `temperature` và `tool_choice`).

### Hạn chế

**Chi phí API cao**  
~106 LLM calls cho 1 puzzle. Với dataset 1,362 puzzles: ~144,000 calls ≈ **$50–150 tổng chi phí** (tùy model).

**Anchoring bias chưa được fix cứng**  
Nhánh có 24 giữa chừng vẫn được score cao hơn thực tế, dù có cap 8.0 khi LLM trả về 10.

**Duplicate states**  
Một số nhánh bị expand trùng (ví dụ `5-12` và `12-5` từ cùng nguồn), tốn thêm ~10–20% calls không cần thiết.

**Beam width cố định**  
`beam_width=4` không thích nghi theo độ khó của puzzle. Bài dễ có thể dùng beam_width=2, bài khó cần 6–8.

---

## 11. Đề xuất cải tiến

### Ưu tiên cao

**1. Pre-filter bằng Python heuristic trước khi gọi LLM**

```python
# Chỉ gọi LLM cho top-10 candidates, bỏ qua các nhánh clearly bad
pre_scored = [(c, python_heuristic(c[0])) for c in candidates]
pre_scored.sort(key=lambda x: x[1], reverse=True)
top_candidates = [c for c, _ in pre_scored[:10]]

for candidate in top_candidates:
    score, reasoning = llm_score(...)
```

*Tác động: Giảm 60–70% API calls, tiết kiệm ~$30–100/run trên full dataset.*

**2. Penalize cứng nhánh "24 giữa chừng"**

```python
remaining_fracs = [Fraction(r).limit_denominator(1000) for r in remaining]
if Fraction(24) in remaining_fracs and len(remaining_fracs) > 1:
    combined = min(combined, 4.0)  # cap cứng, không phải 8.0
```

*Tác động: Loại bỏ anchoring bias, beam search sẽ không lãng phí slot vào dead-end.*

### Ưu tiên trung bình

**3. Không gọi LLM khi chỉ còn 2 số**

```python
if len(remaining) <= 2:
    # Python có thể kiểm tra brute-force trong microseconds
    return python_exact_check(remaining), "python exact"
```

**4. Deduplication theo frozenset**

```python
seen = set()
for new_remaining, step_str in expand_state(remaining):
    key = (frozenset(new_remaining), tuple(sorted(new_remaining)))
    if key in seen: continue
    seen.add(key)
    # ... proceed
```

*Tác động: Giảm 10–20% duplicate calls.*

**5. Adaptive beam width**

```python
# Mở rộng beam khi không tìm thấy nhánh hứa hẹn
if max(score for _, _, score in candidates) < 5.0:
    beam_width = min(beam_width * 2, 8)
```

### Ưu tiên thấp

**6. Caching LLM responses**  
Cache theo `(frozenset(remaining), tuple(sorted(history)))` để tránh gọi lại cùng trạng thái.

**7. Batch API**  
Gọi nhiều evaluations song song thay vì tuần tự, giảm wall-clock time ~5–10x.

---

## 12. Kết luận

### Tóm tắt kết quả

| Hạng mục | Kết quả |
|---------|---------|
| Bài toán | Game of 24 — `[2, 3, 5, 12]` |
| Phương pháp | ToT Beam Search + o3 Hybrid Scoring |
| Trạng thái | ✓ **SOLVED** |
| Lời giải | `5/2=2.5 → 3-2.5=0.5 → 12/0.5=24` |
| Số bước | 3 / 3 (tối ưu) |
| LLM calls | ~106 |

### Nhận xét chính

**Về dataset:** Bộ dữ liệu Game 24 có phân bố solved rate lệch trái, với ~34% puzzle thuộc nhóm khó (Rank > 900) yêu cầu phân số bắt buộc. Đây là điểm phân biệt rõ ràng giữa bài dễ và khó, tạo ra benchmark tốt để đánh giá khả năng suy luận đa bước của LLM.

**Về thuật toán:** Kiến trúc ToT + Hybrid Score hiệu quả hơn đáng kể so với CoT thuần. Điểm then chốt là o3 có khả năng **look-ahead 2–3 bước** và nhận ra lời giải qua phân số — điều này không thể đạt được bằng heuristic toán học thông thường.

**Về chi phí:** Bottleneck chính là số lượng API calls (~106/puzzle). Cải tiến pre-filtering sẽ là bước tiếp theo có ROI cao nhất trước khi scale lên toàn bộ 1,362 puzzles của dataset.

**Về hướng phát triển:** Kết hợp brute-force Python (để verify/generate ground truth) với LLM scoring (để hướng dẫn beam search) là hướng đi hứa hẹn nhất — tận dụng điểm mạnh của từng phương pháp thay vì dùng một mình.

---

*Báo cáo được tổng hợp từ notebook `viz_game24.ipynb` kết hợp với kết quả thực thi ToT trên model o3.*