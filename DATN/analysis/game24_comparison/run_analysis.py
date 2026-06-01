import json
import pandas as pd
import os

def analyze_results(baseline_path, cot_path):
    results = {}
    
    for path, name in [(baseline_path, 'Baseline'), (cot_path, 'CoT')]:
        if os.path.exists(path):
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                df = pd.DataFrame(data)
                
                accuracy = df['is_correct'].mean() * 100
                avg_time = df['time'].mean()
                
                results[name] = {
                    'Accuracy': '{:.2f}%'.format(accuracy),
                    'Avg Time': '{:.2f}s'.format(avg_time),
                    'Total': len(df)
                }
            except Exception as e:
                results[name] = f"Error loading file: {str(e)}"
        else:
            results[name] = "File not found"
            
    return results

if __name__ == "__main__":
    baseline = r'D:\DATN\pipeline_outputs\game24_8B-DeepSeek-R1-0528-Qwen3-8B\game24_eval_baseline\game24_8b_baseline_results.json'
    cot = r'D:\DATN\pipeline_outputs\game24_8B-DeepSeek-R1-0528-Qwen3-8B\game24_eval_COT\game24_8b_cot_results.json'
    
    print("Game of 24 Evaluation Comparison")
    print("="*40)
    analysis = analyze_results(baseline, cot)
    for method, metrics in analysis.items():
        print(f"{method}:")
        if isinstance(metrics, dict):
            for k, v in metrics.items():
                print(f"  - {k}: {v}")
        else:
            print(f"  - {metrics}")
    print("="*40)
    print("Full analysis available in compare_game24.ipynb")
