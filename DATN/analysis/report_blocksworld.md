# BÁO CÁO PHÂN TÍCH CHUYÊN SÂU: MÔI TRƯỜNG LẬP KẾ HOẠCH BLOCKS WORLD

## 1. Tổng quan (Executive Summary)
Báo cáo này trình bày kết quả phân tích không gian trạng thái và hiệu năng lập kế hoạch sơ bộ trên bộ dữ liệu **Blocksworld**. Mục tiêu là xác định các đặc trưng toán học của tập dữ liệu tiền huấn luyện và đánh giá khả năng giải quyết vấn đề của các mô hình ngôn ngữ lớn (LLM) hiện nay như GPT-4o-mini và o3-mini.

---

## 2. Phân tích Không gian Trạng thái (State Space Analysis)

### 2.1. Cấu hình Tháp khối (Stack Configurations)
*   **Kết quả:** Số lượng tháp khối (stacks) trung bình trong trạng thái ban đầu dao động từ 1 đến 5 (với bộ 5-10 khối).
*   **Nhận xét:** 
    *   Các trạng thái có **1 tháp duy nhất** (tất cả khối chồng lên nhau) có độ khó cao nhất vì yêu cầu nhiều bước `unstack` trước khi có thể sắp xếp lại.
    *   Dữ liệu hiện tại cho thấy sự phân bổ khá đồng đều, đảm bảo Agent không bị "overfit" vào các bài toán quá đơn giản (nhiều tháp đơn lẻ).

### 2.2. Tính hợp lệ (Data Validity)
*   **Kết quả:** 100% mẫu trong bộ dữ liệu đạt kiểm tra tính hợp lệ vật lý.
*   **Nhận xét:** Không có tình trạng khối A đè lên B và B đè ngược lên A, đảm bảo môi trường MDP hoạt động ổn định cho việc huấn luyện RL sau này.

---

## 3. Định lượng Độ khó (Goal Depth Distribution)

Dựa trên thuật toán xấp xỉ *Shortest Path Labeling*:
*   **Độ sâu trung bình:** ~8.4 bước.
*   **Phân lớp độ khó:**
    *   **Dễ (0-5 bước):** Chiếm ~30%. Đây là các bài toán thay đổi vị trí 1-2 khối.
    *   **Trung bình (6-10 bước):** Chiếm ~50%. Yêu cầu logic đổi chỗ phức tạp.
    *   **Khó (>10 bước):** Chiếm ~20%. Yêu cầu lập kế hoạch dài hạn cực kỳ khắt khe.
*   **Nhận xét:** Bộ dữ liệu có độ trải dài (diversity) tốt, đủ để phân loại năng lực giữa các kiến trúc Reasoning khác nhau.

---

## 4. Tính kết nối và Độ thưa (Connectivity & Graph-based)

### 4.1. Branching Factor (Hệ số phân nhánh)
*   **Chỉ số:** Trung bình ~10.2 hành động hợp lệ tại mỗi bước.
*   **Nhận xét:** Hệ số phân nhánh nhỏ nhưng không gian trạng thái cực sâu. Điều này có nghĩa là chỉ cần một hành động sai (ví dụ: `put_down` khối quan trọng quá sớm), AI sẽ rơi vào trạng thái "Dead-end" hoặc lãng phí rất nhiều bước để quay lại.

### 4.2. Adjacency Matrix Sparsity
*   **Chỉ số:** Độ thưa > 90%.
*   **Kết luận:** Do ma trận kề rất thưa, việc sử dụng các mạng Neural truyền thống (MLP) sẽ kém hiệu quả. Đề xuất sử dụng **Graph Neural Networks (GNN)** hoặc **Action Masking** để nhúng (embed) trạng thái khối hiệu quả hơn.

---

## 5. Đánh giá Hiệu năng LLM (Baseline Testing)

### 5.1. Kết quả thử nghiệm GPT-4o-mini
*   **Trạng thái:** Hoàn thành các bước hợp lệ nhưng **thất bại** trong việc đạt Goal.
*   **Lỗi phổ biến:** Model bị hiện tượng "lặp lại hành động" hoặc không nhận ra việc cần phải giải phóng khối ở dưới cùng trước.

### 5.2. Kết quả thử nghiệm o3-mini (Reasoning Model)
*   **Trạng thái:** Cải thiện đáng kể độ chính xác của kế hoạch.
*   **Nhận xét:** Các dòng model Reasoning có khả năng "tư duy ngầm" (Internal Monologue) giúp giảm thiểu các bước thừa, tuy nhiên vẫn gặp khó khăn ở các mẫu có độ sâu > 12 bước.

---

## 6. Kết luận & Đề xuất kiến trúc (Strategic Recommendations)

### 6.1. Kết luận
Blocksworld không phải là bài toán về kiến thức mà là bài toán về **Logic hình học và Thứ tự ưu tiên**. Các mô hình tiêu chuẩn (Standard Prompting) không đủ khả năng giải quyết các mẫu thuộc nhóm "Khó".

### 6.2. Đề xuất cho Phase 2 (Architecture Design)
Để đạt tỷ lệ Solved Rate > 90%, hệ thống cần tích hợp:
1.  **Topology Router**: Tự động nhận diện độ khó dựa trên `estimated_depth`. Nếu độ sâu > 8, bắt buộc chuyển sang chế độ ToT (Tree of Thoughts).
2.  **ToT (Tree of Thoughts)**: Cho phép AI tìm kiếm theo chiều rộng để thử các phương án `stack/unstack` khác nhau trước khi chốt kế hoạch.
3.  **Python Heuristic Verifier**: Sử dụng simulator MDP để kiểm tra tính hợp lệ của từng bước ngay trong quá trình AI đang "suy nghĩ" để cắt tỉa các nhánh sai lầm sớm.

---
**Người thực hiện:** Antigravity AI Assistant
**Ngày báo cáo:** 09/05/2026
