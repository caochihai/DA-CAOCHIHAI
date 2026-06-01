from datasets import load_dataset, concatenate_datasets
import pandas as pd

def get_hard_math_dataset():
    # Sử dụng bộ dữ liệu cụ thể bạn đã tìm thấy
    dataset_path = "qwedsacf/competition_math"
    
    print(f"🚀 Đang tải bộ dữ liệu: {dataset_path}...")
    
    try:
        # Tải toàn bộ các split có sẵn (thường là train/test)
        dataset = load_dataset(dataset_path)
        
        # Gộp tất cả các split lại để lọc được nhiều mẫu Level 5 nhất
        all_splits = []
        for split in dataset.keys():
            all_splits.append(dataset[split])
        
        full_ds = concatenate_datasets(all_splits)
        
        # Hàm lọc linh hoạt để tránh lỗi định dạng (số vs chuỗi)
        def filter_level_5(example):
            level = str(example.get('level', '')).strip()
            return '5' in level

        hard_problems = full_ds.filter(filter_level_5)

        print(f"✅ Thành công! Tìm thấy {len(hard_problems)} mẫu Level 5.")
        
        # Chuyển sang Pandas để bạn dễ dàng quan sát hoặc xử lý tiếp
        df = hard_problems.to_pandas()
        
        # Nếu muốn lấy chính xác khoảng 3000 mẫu (hoặc tối đa có thể)
        # Bộ này thường có khoảng 2.600 - 3.000 mẫu Level 5.
        return hard_problems, df

    except Exception as e:
        print(f"❌ Lỗi khi tải dữ liệu: {e}")
        return None, None

if __name__ == "__main__":
    hard_ds, df_hard = get_hard_math_dataset()
    
    if df_hard is not None:
        # Hiển thị thống kê các chủ đề trong Level 5
        print("\n--- Thống kê chủ đề bài toán khó ---")
        if 'type' in df_hard.columns:
            print(df_hard['type'].value_counts())
        
        # Lưu file để dùng cho training
        output_file = "math_level5_3k_samples.jsonl"
        hard_ds.to_json(output_file, force_ascii=False)
        print(f"\n💾 Đã lưu {len(df_hard)} mẫu vào: {output_file}")