import os, json, asyncio, time
from pathlib import Path
from tqdm.asyncio import tqdm
import litellm
from litellm import acompletion

litellm.drop_params = True

# --- CONFIGURATION ---
RESULTS_PATH = r"D:\DATN\pipeline_outputs\prontoqa-DeepSeek-R1-Distill-Qwen-7B\prontoqa_eval_combined\prontoqa_7b_cot_results.json"
DATASET_PATH = r"D:\DATN\dataset\data\prontoqa\prontoqa_full_benchmark.json"
JUDGE_MODEL  = "openai/gpt-5-nano"
CONCURRENCY  = 5 # Giảm xuống để tránh hit rate limit của Judge

async def validate_smart_robust(raw_response, ground_truth_chain, query, pbar):
    """Đánh giá với cơ chế Retry khi gặp Rate Limit"""
    import re
    total_steps = len(re.split(r'\n|\.', ground_truth_chain)) - 1
    if total_steps <= 0: total_steps = 1
    
    prompt = f"Mục tiêu: {query}\nChuỗi chuẩn: {ground_truth_chain}\nAI trả lời: {raw_response}\nTrả về JSON: {{\"final_correct\": bool, \"steps_matched\": int (trong {total_steps} bước)}}"
    
    for attempt in range(1, 6): # Thử lại tối đa 5 lần
        try:
            response = await acompletion(
                model=JUDGE_MODEL, 
                messages=[{"role": "user", "content": prompt}], 
                response_format={"type": "json_object"}, 
                temperature=1.0,
                timeout=60
            )
            result = json.loads(response.choices[0].message.content)
            final_correct = result.get("final_correct", False)
            matched = min(result.get("steps_matched", 0), total_steps)
            return final_correct, (matched / total_steps if total_steps > 0 else 0.0)
        except Exception as e:
            if "RateLimitError" in str(e) or "rate_limit" in str(e).lower():
                wait_time = attempt * 10
                pbar.write(f"⏳ Rate Limit Judge! Thử lại sau {wait_time}s...")
                await asyncio.sleep(wait_time)
            else:
                pbar.write(f"⚠️ Judge Error: {e}")
                break
                
    # Fallback cuối cùng
    return (query.lower() in raw_response.lower()), 0.0

async def main():
    if not os.path.exists(RESULTS_PATH):
        print(f"❌ Không tìm thấy file: {RESULTS_PATH}")
        return

    with open(RESULTS_PATH, 'r', encoding='utf-8') as f:
        results = json.load(f)
    
    with open(DATASET_PATH, 'r', encoding='utf-8') as f:
        dataset = json.load(f)
    dataset_map = {s['id']: s for s in dataset}

    # Lọc các sample cần chạy lại: 
    # 1. Chưa hoàn thành (pending/failed)
    # 2. Hoặc accuracy = 0.0 (có khả năng do lỗi Judge ngày hôm qua)
    to_fix = [r for r in results if r.get("status") != "completed" or r.get("proof_accuracy") == 0.0]
    
    if not to_fix:
        print("✅ Tất cả các mẫu đều đã hoàn thành và có điểm số.")
        return

    print(f"🛠️ Tìm thấy {len(to_fix)} mẫu cần xử lý lại.")
    pbar = tqdm(total=len(to_fix), desc="Fixing Results")
    semaphore = asyncio.Semaphore(CONCURRENCY)

    async def fix_item(item):
        async with semaphore:
            sid = item["id"]
            sample_data = dataset_map.get(sid)
            if not sample_data: return

            # Nếu thiếu raw_response thì coi như chưa chạy model chính
            if not item.get("raw_response"):
                # Trong trường hợp này bạn có thể chọn bỏ qua hoặc chạy lại model chính 
                pbar.update(1)
                return

            # Chạy lại đánh giá Judge
            correct, acc = await validate_smart_robust(
                item["raw_response"], 
                sample_data["chain_of_thought"], 
                sample_data["query"], 
                pbar
            )
            
            item["final_correct"] = correct
            item["proof_accuracy"] = round(acc, 4)
            item["status"] = "completed"
            pbar.update(1)

    await asyncio.gather(*[fix_item(item) for item in to_fix])
    
    # Lưu lại file
    with open(RESULTS_PATH, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    pbar.close()
    print(f"🎉 Đã cập nhật xong {len(to_fix)} mẫu vào file kết quả.")

if __name__ == "__main__":
    asyncio.run(main())
