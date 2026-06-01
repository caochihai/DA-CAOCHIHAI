import os, json, re, time, asyncio
from dotenv import load_dotenv
import litellm
from litellm import acompletion
from tqdm.asyncio import tqdm
from pathlib import Path

load_dotenv() # Lay API Key tu file .env

# --- CAU HINH ---
# Ban co the thay doi duong dan file can fix o day
FILE_TO_FIX = r"D:\DATN\pipeline_outputs\prontoqa-DeepSeek-R1-Distill-Qwen-7B\prontoqa_eval_combined\prontoqa_7b_baseline_results.json"
JUDGE_MODEL = "openai/gpt-4o-mini"
CONCURRENCY = 5 # Chay cham thoi de khong bi Rate Limit nua

async def validate_smart_retry(query, raw_response, ground_truth_chain):
    """Goi OpenAI de cham diem lai voi co che retry"""
    total_steps = len(re.split(r'\n|\.', ground_truth_chain)) - 1
    if total_steps <= 0: total_steps = 1
    
    prompt = f"Muc tieu: {query}\nChuoi chuan: {ground_truth_chain}\nAI tra loi: {raw_response}\nTra ve JSON: {{\"final_correct\": bool, \"steps_matched\": int (trong {total_steps} buoc)}}"
    
    retry_delay = 5
    for attempt in range(1, 6):
        try:
            response = await acompletion(
                model=JUDGE_MODEL,
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
                temperature=0.0,
                timeout=60
            )
            result = json.loads(response.choices[0].message.content)
            final_correct = result.get("final_correct", False)
            matched = min(result.get("steps_matched", 0), total_steps)
            return final_correct, round(matched / total_steps, 4)
        except Exception as e:
            if "rate_limit" in str(e).lower():
                await asyncio.sleep(retry_delay)
                retry_delay *= 2
                continue
            return None, None # Loi khac thi bo qua de retry sau
    return None, None

async def main():
    if not os.path.exists(FILE_TO_FIX):
        print(f"File khong ton tai: {FILE_TO_FIX}")
        return

    with open(FILE_TO_FIX, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # Can lay them thong tin tu dataset goc de co ground_truth_chain
    DATASET_PATH = r"D:\DATN\dataset\data\prontoqa\prontoqa_full_benchmark.json"
    with open(DATASET_PATH, 'r', encoding='utf-8') as f:
        dataset = {item['id']: item for item in json.load(f)}

    # Loc ra nhung cau can fix (status hoan thanh nhung accuracy = 0)
    to_fix = [i for i in data if i.get("status") == "completed" and i.get("proof_accuracy") == 0.0]
    
    if not to_fix:
        print("Chuc mung! Khong co cau nao bi loi accuracy = 0.0.")
        return

    print(f"Tim thay {len(to_fix)} cau can cham diem lai. Bat dau call OpenAI...")
    
    semaphore = asyncio.Semaphore(CONCURRENCY)
    pbar = tqdm(total=len(to_fix), desc="Fixing Judges")

    async def fix_item(item):
        async with semaphore:
            # Lay thong tin goc tu dataset
            original = dataset.get(item['id'])
            if not original:
                pbar.update(1)
                return

            correct, acc = await validate_smart_retry(
                original['query'], 
                item['raw_response'], 
                original['chain_of_thought']
            )
            
            if correct is not None:
                item['final_correct'] = correct
                item['proof_accuracy'] = acc
            pbar.update(1)

    # Chay dong thoi
    await asyncio.gather(*[fix_item(i) for i in to_fix])
    
    # Luu lai file
    with open(FILE_TO_FIX, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    
    print(f"\nDa cap nhat xong {len(to_fix)} cau vao file: {FILE_TO_FIX}")

if __name__ == "__main__":
    asyncio.run(main())
