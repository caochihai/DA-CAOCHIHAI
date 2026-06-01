import json
from transformers import AutoTokenizer
import pandas as pd
import numpy as np

def analyze_token_lengths(file_path, model_id="Qwen/Qwen2.5-7B-Instruct"):
    print(f"🔄 Đang tải tokenizer cho {model_id}...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    
    input_lengths = []
    output_lengths = []
    total_lengths = []
    
    print(f"📊 Đang phân tích file: {file_path}...")
    
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            data = json.loads(line)
            
            # Đếm token cho phần câu hỏi (Input)
            input_tokens = tokenizer.encode(data['problem'], add_special_tokens=False)
            # Đếm token cho phần lời giải (Reasoning/Output)
            output_tokens = tokenizer.encode(data['solution'], add_special_tokens=False)
            
            input_lengths.append(len(input_tokens))
            output_lengths.append(len(output_tokens))
            total_lengths.append(len(input_tokens) + len(output_tokens))

    # Tạo bảng thống kê
    stats = {
        "Metric": ["Max", "Min", "Mean (Trung bình)", "P95 (95% mẫu dưới mức này)", "P99"],
        "Input (Problem)": [
            max(input_lengths), min(input_lengths), 
            int(np.mean(input_lengths)), int(np.percentile(input_lengths, 95)),
            int(np.percentile(input_lengths, 99))
        ],
        "Output (Solution)": [
            max(output_lengths), min(output_lengths), 
            int(np.mean(output_lengths)), int(np.percentile(output_lengths, 95)),
            int(np.percentile(output_lengths, 99))
        ],
        "Total (Sum)": [
            max(total_lengths), min(total_lengths), 
            int(np.mean(total_lengths)), int(np.percentile(total_lengths, 95)),
            int(np.percentile(total_lengths, 99))
        ]
    }
    
    df_stats = pd.DataFrame(stats)
    print("\n" + "="*50)
    print("THỐNG KÊ ĐỘ DÀI TOKEN")
    print("="*50)
    print(df_stats.to_string(index=False))
    print("="*50)
    
    return df_stats

if __name__ == "__main__":
    # Thay đường dẫn file jsonl bạn vừa tải về
    file_path = "math_level5_3k_samples.jsonl"
    analyze_token_lengths(file_path)