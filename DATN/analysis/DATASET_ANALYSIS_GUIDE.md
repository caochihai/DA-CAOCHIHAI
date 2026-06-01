# HƯỚNG DẪN CHI TIẾT PHÂN TÍCH BỘ DỮ LIỆU (DATN)

Tài liệu này cung cấp cái nhìn sâu sắc về cấu trúc, cách thức vận hành và phương pháp phân tích 3 bộ dữ liệu chính trong nghiên cứu về khả năng suy luận và lập kế hoạch của LLM.

---

## 📂 Cấu trúc Thư mục Dữ liệu & Phân tích

```text
D:\DATN\
├── dataset\raw_data\       # Chứa dữ liệu thô
│   ├── blocksworld\        # Planning Domain Definition Language (PDDL)
│   ├── game24\             # Mathematical Reasoning (CSV)
│   └── prontoqa\           # Logical Reasoning (Python Engine)
└── analysis\               # Thư mục phân tích (Đang xem)
    ├── viz_blocksworld.py  # Phân tích PDDL
    ├── viz_game24.py       # Phân tích CSV
    └── viz_prontoqa.py     # Phân tích Logic Hops
```

---

## 🛠 1. Blocksworld (Khả năng Lập kế hoạch)

### 🧩 Mô tả Kỹ thuật
Bộ dữ liệu sử dụng chuẩn **PDDL** (Planning Domain Definition Language), chia làm 2 phần:
- **Domain (`generated_domain.pddl`)**: Định nghĩa "luật chơi". Bao gồm các vị từ (`on`, `ontable`, `clear`) và các hành động (`stack`, `unstack`, `pickup`, `putdown`).
- **Problem Instance (`generated/*.pddl`)**: Định nghĩa "bàn cờ" cụ thể. Bao gồm danh sách các khối (`objects`) và trạng thái đích (`goal`).

### 📊 Chỉ số Phân tích
- **Number of Blocks**: Đo lường quy mô không gian trạng thái ($2^n$).
- **Goal Complexity**: Số lượng điều kiện `(on A B)` cần thỏa mãn đồng thời.

---

## 🔢 2. Game of 24 (Suy luận Số học & Tìm kiếm)

### 🧩 Mô tả Kỹ thuật
Bộ dữ liệu được lưu dưới dạng `24.csv`. Mỗi dòng đại diện cho một bài toán:
- **Input**: 4 con số (ví dụ: `1, 1, 4, 6`).
- **Target**: Luôn là `24`.
- **Solved Rate**: Tỷ lệ giải thành công từ các mô hình benchmark (như GPT-4, Claude).

### 📊 Chỉ số Phân tích
- **Difficulty Distribution**: Phân loại bài toán từ Dễ đến Rất Khó dựa trên `Solved rate`.
- **Search Space**: LLM phải thử nghiệm nhiều tổ hợp dấu `(+, -, *, /)` và ngoặc đơn.

---

## 🧠 3. ProntoQA (Suy luận Logic Hình thức)

### 🧩 Mô tả Kỹ thuật
Không giống 2 bộ dữ liệu trên, ProntoQA là một **Synthetic Engine**.
- **Ontology (Bản thể học)**: Có thể chuyển đổi giữa `True` (Ví dụ: Mèo là động vật) và `Fictional` (Ví dụ: Wumpus là Tumpus) để tránh việc LLM sử dụng kiến thức ghi nhớ thay vì suy luận logic.
- **Hops (Số bước nhảy)**: Khoảng cách logic từ giả thiết đến kết luận.

### 📊 Chỉ số Phân tích
- **Reasoning Accuracy vs. Hops**: Vẽ biểu đồ đường để thấy sự sụt giảm hiệu năng khi số bước suy luận tăng lên.

---

## 🚀 Hướng dẫn Sử dụng Script Phân tích

### Cài đặt môi trường
Đảm bảo bạn đã cài đặt các thư viện cần thiết:
```bash
pip install pandas matplotlib seaborn jupytext
```

### Chạy phân tích
Bạn có thể chạy các file `.py` trực tiếp hoặc chuyển đổi chúng sang Jupyter Notebook:
1. **Chạy cell**: Mở file `.py` trong VS Code, sử dụng tính năng **Interactive Window**.
2. **Chuyển đổi**:
   ```bash
   jupytext --to notebook viz_game24.py
   ```

---
*Cập nhật lần cuối: 08/05/2026*
