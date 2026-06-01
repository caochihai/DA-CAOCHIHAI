import json
from pathlib import Path

# Duong dan file ket qua cua ban
FILE_PATH = r"D:\DATN\pipeline_outputs\prontoqa-DeepSeek-R1-Distill-Qwen-7B\prontoqa_eval_combined\prontoqa_7b_baseline_results.json"

def check():
    path = Path(FILE_PATH)
    if not path.exists():
        print(f"File khong ton tai: {FILE_PATH}")
        return

    try:
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except Exception as e:
        print(f"Loi khi doc file: {e}")
        return

    # Loc nhung cau da xong nhung diem = 0 (dau hieu cua Judge Error/Rate Limit)
    completed = [i for i in data if i.get("status") == "completed"]
    errors = [i for i in completed if i.get("proof_accuracy") == 0.0]
    
    print(f"\n--- BAO CAO KIEM TRA FILE: {path.name} ---")
    print(f"Tong so cau da chay hoan tat: {len(completed)}")
    print(f"So cau nghi van loi Judge (Accuracy=0): {len(errors)}")
    
    if errors:
        print("\nDanh sach 5 ID dau tien bi loi (Accuracy=0):")
        for i in errors[:5]:
            print(f"- {i['id']}")
        
        print("\nLOI KHUYEN: Ban nen dung ban code co 'Retry' de chay lai nhung cau nay.")
    else:
        print("\nTuyet voi! Khong tim thay cau nao bi Accuracy=0.")

if __name__ == "__main__":
    check()
