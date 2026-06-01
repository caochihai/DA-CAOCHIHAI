import json, os
from pathlib import Path
from litellm import completion
from tqdm import tqdm
from dotenv import load_dotenv

load_dotenv()

# Duong dan file
RESULTS_FILE = r"D:\DATN\pipeline_outputs\prontoqa-DeepSeek-R1-0528-Qwen3-8B\prontoqa_eval_8b_baseline_cot\prontoqa_8b_cot_results.json"
DATASET_FILE = r"D:\DATN\dataset\data\prontoqa\prontoqa_full_benchmark.json"
AUDIT_FILE = r"D:\DATN\errors_audit.txt"

def audit_errors():
    if not os.path.exists(RESULTS_FILE):
        print("File ket qua khong ton tai.")
        return

    # Load data
    with open(RESULTS_FILE, 'r', encoding='utf-8') as f:
        results = json.load(f)
    with open(DATASET_FILE, 'r', encoding='utf-8') as f:
        dataset = {item['id']: item for item in json.load(f)}

    # Loc 24 cau bi diem 0
    errors = [i for i in results if i.get("status") == "completed" and i.get("proof_accuracy") == 0.0]
    
    print(f"Dang phan tich {len(errors)} cau loi vao file {AUDIT_FILE}...")
    
    with open(AUDIT_FILE, 'w', encoding='utf-8') as out:
        out.write(f"=== BAO CAO PHAN TICH LOI (24 CAU SAI) ===\n\n")
        
        for idx, item in enumerate(tqdm(errors)):
            original = dataset.get(item['id'])
            if not original: continue
            
            # Goi GPT de lay loi giai thich tai sao sai
            explanation = ""
            try:
                prompt = f"""Hay phan tich tai sao cau tra loi duoi day bi cham 0 diem. 
Doi chieu giua 'Response' va 'Ground Truth'. Neu model tra loi dung ma bi cham sai, hay ghi la 'JUDGE_ERROR'.
Neu model sai logic, hay chi ra loi sai.

Query: {original['query']}
Ground Truth: {original['chain_of_thought']}
Response: {item['raw_response']}

Phan tich ngan gon:"""
                
                res = completion(
                    model="openai/gpt-4o-mini",
                    messages=[{"role": "user", "content": prompt}],
                    api_key=os.getenv("OPENAI_API_KEY")
                )
                explanation = res.choices[0].message.content
            except:
                explanation = "Khong the lay phan tich tu OpenAI."

            # Ghi vao file
            out.write(f"--- LOI SO {idx+1} ---\n")
            out.write(f"ID: {item['id']}\n")
            out.write(f"Cau hoi: {original['query']}\n")
            out.write(f"Dap an dung: {original['chain_of_thought']}\n")
            out.write(f"DeepSeek tra loi:\n{item['raw_response']}\n")
            out.write(f"PHAN TICH CUA JUDGE:\n{explanation}\n")
            out.write(f"{'='*60}\n\n")

    print(f"Xong! Ban hay mo file {AUDIT_FILE} de xem chi tiet tung loi.")

if __name__ == "__main__":
    audit_errors()
