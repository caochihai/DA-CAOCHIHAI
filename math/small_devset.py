import json
import random

def stratified_split_by_length(input_file, train_output, dev_output, dev_size=500):
    print(f"Đang đọc dữ liệu từ: {input_file}...")
    
    # SỬA LỖI ĐỌC FILE: Dùng json.load() để đọc mảng JSON chuẩn thay vì đọc từng dòng
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
        
    total_size = len(data)
    if dev_size >= total_size:
        raise ValueError("Kích thước tập Dev phải nhỏ hơn tổng số dữ liệu!")

    # Bước 1: Tính toán độ dài thực tế của từng sample
    for item in data:
        # File gốc của bạn có thể là 'question' hoặc 'prompt'
        prompt_len = len(item.get('question', item.get('prompt', '')))
        answer_len = len(item.get('answer', item.get('chosen', ''))) 
        item['_length'] = prompt_len + answer_len
        
    # Bước 2: Sắp xếp toàn bộ data từ ngắn nhất đến dài nhất
    data.sort(key=lambda x: x['_length'])
    
    train_data = []
    dev_data = []
    random.seed(42) # Để tái lập lại đúng kết quả nếu chạy lại
    
    # Bước 3 & 4: Chia giỏ và bốc thăm
    bucket_size = total_size / dev_size
    
    for i in range(dev_size):
        # Xác định điểm đầu và cuối của giỏ thứ i
        start_idx = int(i * bucket_size)
        end_idx = int((i + 1) * bucket_size) if i < dev_size - 1 else total_size
        
        bucket = data[start_idx:end_idx]
        
        # Bốc ngẫu nhiên 1 câu trong giỏ này cho Dev
        dev_idx = random.randint(0, len(bucket) - 1)
        
        for j, item in enumerate(bucket):
            # Xóa bỏ trường '_length' tạm thời cho sạch dữ liệu
            item_copy = item.copy()
            del item_copy['_length']
            
            if j == dev_idx:
                dev_data.append(item_copy)
            else:
                train_data.append(item_copy)
                
    # Bước 5: Trộn xáo trộn (shuffle) lại cả 2 tập để phá bỏ thứ tự độ dài
    random.shuffle(train_data)
    random.shuffle(dev_data)
    
    # SỬA LỖI GHI FILE: Dùng json.dump() để ghi mảng JSON chuẩn
    with open(dev_output, 'w', encoding='utf-8') as f:
        json.dump(dev_data, f, ensure_ascii=False, indent=4)
            
    with open(train_output, 'w', encoding='utf-8') as f:
        json.dump(train_data, f, ensure_ascii=False, indent=4)
            
    print("=== HOÀN TẤT CHIA PHÂN TẦNG (STRATIFIED) ===")
    print(f"Tổng số sample gốc : {len(data)}")
    print(f"-> Đã tách vào Dev  : {len(dev_data)} sample (lưu tại {dev_output})")
    print(f"-> Đã tách vào Train: {len(train_data)} sample (lưu tại {train_output})")

# ==========================================
# CÁCH SỬ DỤNG:
# ==========================================
if __name__ == "__main__":
    stratified_split_by_length(
        input_file=r"D:\math\math_data\math\data\dapo_math_dev_1k.json",
        train_output=r"D:\math\math_data\math\data\dapo_math_sft_4k_split\dapo_math_sft_4k_part_9.json",
        dev_output=r"D:\math\math_data\math\data\dapo_math_dev_500.json",
        dev_size=500
    )