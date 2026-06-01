import os
import json
import re
import requests
import concurrent.futures
import threading
import queue
import time
from dotenv import load_dotenv
from tqdm import tqdm

# Load các biến môi trường từ file .env
load_dotenv()

# ==========================================
# PHẦN 1: CẤU HÌNH API & SERVER
# ==========================================
print("Đang cấu hình môi trường gọi API...")

SERVERS = [
    {
        "name": "Server VN",
        "url": "https://mkp-api.fptcloud.com/v1/chat/completions",
        "key": os.getenv("FPT_API_KEY", "your-api-key")
    },
    {
        "name": "Server JP",
        "url": "https://mkp-api.fptcloud.jp/v1/chat/completions",
        "key": os.getenv("FPT_API_KEY2", "your-api-key2")
    },
    {
        "name": "Server VN1",
        "url": "https://mkp-api.fptcloud.com/v1/chat/completions",
        "key": os.getenv("FPT_API_KEY_VN1", "")
    },
    {
        "name": "Server VN2",
        "url": "https://mkp-api.fptcloud.com/v1/chat/completions",
        "key": os.getenv("FPT_API_KEY_VN2", "")
    },
    {
        "name": "Server JP1",
        "url": "https://mkp-api.fptcloud.jp/v1/chat/completions",
        "key": os.getenv("FPT_API_KEY_JP1", "")
    },
    {
        "name": "Server JP2",
        "url": "https://mkp-api.fptcloud.jp/v1/chat/completions",
        "key": os.getenv("FPT_API_KEY_JP2", "")
    },
    {
        "name": "Server JP3",
        "url": "https://mkp-api.fptcloud.com/v1/chat/completions",
        "key": os.getenv("FPT_API_KEY_JP3", "")
    },
]

# Lọc bỏ server nào chưa có key (phòng trường hợp .env thiếu)
SERVERS = [s for s in SERVERS if s["key"]]

MODEL_NAME = "GLM-4.7"
MAX_WORKERS = 16 # Tăng tốc độ tối đa lên 16 luồng cho mỗi server

# ==========================================
# PHẦN 2: CẤU HÌNH DỮ LIỆU
# ==========================================
DATASET_DIR = r"D:\math\math_data\math\data\dapo_math_sft_4k_split"
OUTPUT_DIR = r"D:\math\output" # Thư mục lưu kết quả gọn gàng

# Thiết lập True để chạy thử 10 sample đầu tiên của mỗi part
TEST_MODE = False
CHUNK_SIZE = 100 # Xử lý theo từng lô

def extract_answer(text):
    """Trích xuất con số cuối cùng sau chữ Answer: hoặc ở cuối chuỗi"""
    match = re.search(r'Answer:\s*\$?([\d,]+(?:\.\d+)?)', text, re.IGNORECASE)
    if match:
        return match.group(1).replace(',', '')
    
    # Fallback: Nếu không có chữ Answer:, tìm con số xuất hiện cuối cùng
    numbers = re.findall(r'-?\d+(?:,\d+)*(?:\.\d+)?', text)
    if numbers:
        return numbers[-1].replace(',', '')
    return None

def check_correctness(prediction_text, ground_truth):
    """Kiểm tra xem model có giải đúng không"""
    pred_ans = extract_answer(prediction_text)
    gt_ans = extract_answer(str(ground_truth))
    if not gt_ans:
        gt_ans = str(ground_truth).strip()
    
    if pred_ans is None:
        return False
    
    try:
        return abs(float(pred_ans) - float(gt_ans)) < 1e-6
    except ValueError:
        return pred_ans.lower() == gt_ans.lower()

def call_glm_api(question, temp, api_url, api_key):
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}"
    }
    data = {
        "model": MODEL_NAME,
        "messages": [
            {
                "role": "user",
                "content": question
            }
        ],
        "temperature": temp,
        "max_tokens": 16384,
        "top_p": 0.95,
        "stream": True # Bật Streaming để lách luật Timeout 100s của Cloudflare
    }
    
    try:
        # Tăng timeout lên 600s (10 phút) để chờ model nhả token đầu tiên thoải mái
        response = requests.post(api_url, headers=headers, json=data, stream=True, timeout=600)
        if response.status_code == 200:
            full_text = ""
            for line in response.iter_lines():
                if line:
                    decoded_line = line.decode('utf-8')
                    if decoded_line.startswith('data: '):
                        chunk = decoded_line[6:]
                        if chunk.strip() == '[DONE]':
                            break
                        try:
                            chunk_data = json.loads(chunk)
                            if "choices" in chunk_data and len(chunk_data["choices"]) > 0:
                                delta = chunk_data["choices"][0].get("delta", {})
                                if "content" in delta and delta["content"] is not None:
                                    full_text += str(delta["content"])
                        except json.JSONDecodeError:
                            pass
            return full_text
        else:
            # Cắt ngắn text lỗi (ví dụ file HTML) để màn hình không bị spam
            print(f"API Error: {response.status_code} - Lỗi từ Server FPT/Cloudflare")
    except Exception as e:
        print(f"Exception calling API: {str(e)}")
    
    return ""

def process_part(part_num, server_config):
    """Hàm xử lý trọn vẹn 1 file Part"""
    server_name = server_config["name"]
    api_url = server_config["url"]
    api_key = server_config["key"]
    
    DATASET_PATH = f"{DATASET_DIR}\\dapo_math_sft_4k_part_{part_num}.json"
    
    if not os.path.exists(DATASET_PATH):
        print(f"\n[{server_name}] [BỎ QUA] Không tìm thấy file: {DATASET_PATH}")
        return

    # Tạo thư mục con riêng cho từng part
    PART_OUT_DIR = os.path.join(OUTPUT_DIR, f"part_{part_num}")
    os.makedirs(PART_OUT_DIR, exist_ok=True)

    # File output được lưu gọn gàng vào trong thư mục part tương ứng
    SFT_OUT = os.path.join(PART_OUT_DIR, f"sft_easy.jsonl")
    DPO_OUT = os.path.join(PART_OUT_DIR, f"dpo_hard.jsonl")
    UNSOLVED_OUT = os.path.join(PART_OUT_DIR, f"unsolved.jsonl")
    STATE_FILE = os.path.join(PART_OUT_DIR, f"processed_ids.json")

    # Lock để ghi file an toàn giữa các luồng
    file_lock = threading.Lock()

    def save_checkpoint():
        """Lưu checkpoint ngay lập tức xuống ổ cứng"""
        with open(STATE_FILE, 'w') as f:
            json.dump(list(processed_ids), f)

    print(f"\n[{server_name}] BẮT ĐẦU XỬ LÝ: PART {part_num}")

    with open(DATASET_PATH, 'r', encoding='utf-8') as f:
        data = json.load(f)
        
    if TEST_MODE:
        data = data[:10]
        
    processed_ids = set()
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, 'r') as f:
            processed_ids = set(json.load(f))
            
    print(f"[{server_name}] Đã xử lý {len(processed_ids)} samples trước đó trong part {part_num}.")

    for chunk_start in range(0, len(data), CHUNK_SIZE):
        chunk_data = data[chunk_start:chunk_start+CHUNK_SIZE]
        active_items = []
        
        for i, sample in enumerate(chunk_data):
            global_idx = chunk_start + i
            if global_idx not in processed_ids:
                gt = sample.get('answer', sample.get('solution', sample.get('ground_truth', '')))
                active_items.append({
                    "id": global_idx,
                    "question": sample['question'],
                    "ground_truth": gt,
                    "rejected_history": []
                })
                
        if not active_items:
            continue
            
        print(f"\n[{server_name}] Part {part_num} - Bắt đầu xử lý chunk mới ({len(active_items)} items)")
        
        for attempt in range(1, 6):
            if not active_items:
                break
                
            print(f"[{server_name}] --- Vòng {attempt}: Đang xử lý {len(active_items)} câu ---")
            temp = 0.2 if attempt == 1 else 0.8
            
            def process_item(item):
                return call_glm_api(item["question"], temp, api_url, api_key)

            generated_texts = [None] * len(active_items)
            
            with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
                futures_to_idx = {}
                for idx, item in enumerate(active_items):
                    future = executor.submit(process_item, item)
                    futures_to_idx[future] = idx
                    time.sleep(1) # Delay 1s để tránh Rate Limit
                    
                for future in tqdm(concurrent.futures.as_completed(futures_to_idx), total=len(active_items), desc=f"[{server_name}] Part {part_num} - Vòng {attempt}", unit=" câu"):
                    idx = futures_to_idx[future]
                    generated_texts[idx] = future.result()
            
            next_active_items = []
            
            for item, generated_text in zip(active_items, generated_texts):
                if not generated_text:
                    item["rejected_history"].append({
                        "text": "",
                        "error_type": "api_error"
                    })
                    if attempt < 5:
                        next_active_items.append(item)
                    else:
                        with file_lock:
                            with open(UNSOLVED_OUT, "a", encoding='utf-8') as f:
                                f.write(json.dumps({
                                    "id": item["id"],
                                    "prompt": item["question"],
                                    "rejected": item["rejected_history"]
                                }, ensure_ascii=False) + "\n")
                            processed_ids.add(item["id"])
                            save_checkpoint()
                    continue

                is_correct = check_correctness(generated_text, item["ground_truth"])
                
                if is_correct:
                    with file_lock:
                        if attempt == 1:
                            with open(SFT_OUT, "a", encoding='utf-8') as f:
                                f.write(json.dumps({
                                    "id": item["id"],
                                    "prompt": item["question"],
                                    "chosen": generated_text
                                }, ensure_ascii=False) + "\n")
                        else:
                            with open(DPO_OUT, "a", encoding='utf-8') as f:
                                f.write(json.dumps({
                                    "id": item["id"],
                                    "prompt": item["question"],
                                    "chosen": generated_text,
                                    "rejected": item["rejected_history"]
                                }, ensure_ascii=False) + "\n")
                        processed_ids.add(item["id"])
                        save_checkpoint()
                else:
                    item["rejected_history"].append({
                        "text": generated_text,
                        "error_type": "incorrect_result"
                    })
                    if attempt < 5:
                        next_active_items.append(item)
                    else:
                        with file_lock:
                            with open(UNSOLVED_OUT, "a", encoding='utf-8') as f:
                                f.write(json.dumps({
                                    "id": item["id"],
                                    "prompt": item["question"],
                                    "rejected": item["rejected_history"]
                                }, ensure_ascii=False) + "\n")
                            processed_ids.add(item["id"])
                            save_checkpoint()
                        
            active_items = next_active_items

        print(f"[{server_name}] Đã hoàn thành chunk của part {part_num}.")

def worker_loop(server_config, part_queue):
    while True:
        try:
            # Lấy part_num ra khỏi hàng đợi
            part_num = part_queue.get_nowait()
        except queue.Empty:
            break # Hết việc để làm
            
        process_part(part_num, server_config)
        part_queue.task_done()
        
        # Nếu đang ở chế độ TEST, chỉ xử lý 1 part là dừng
        if TEST_MODE:
            print(f"\n[TEST MODE] {server_config['name']} đã chạy xong 10 sample của Part {part_num}. Tạm dừng.")
            break

def cleanup_api_errors():
    """Rà soát tất cả unsolved.jsonl, gỡ các câu bị api_error để chạy lại."""
    parts_to_retry = set()
    total_retry = 0

    for part_num in range(1, 10):
        part_dir = os.path.join(OUTPUT_DIR, f"part_{part_num}")
        unsolved_file = os.path.join(part_dir, "unsolved.jsonl")
        state_file = os.path.join(part_dir, "processed_ids.json")

        if not os.path.exists(unsolved_file):
            continue

        # Đọc file unsolved, tách ra câu lỗi API vs câu sai đáp án thật sự
        api_error_ids = set()
        keep_lines = []

        with open(unsolved_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                # Nếu có BẤT KỲ lần nào lỗi api_error → cho cơ hội chạy lại
                has_api_error = any(
                    r.get("error_type") == "api_error"
                    for r in item.get("rejected", [])
                )
                if has_api_error:
                    api_error_ids.add(item["id"])
                else:
                    keep_lines.append(json.dumps(item, ensure_ascii=False) + "\n")

        if not api_error_ids:
            continue

        # Ghi lại unsolved.jsonl chỉ giữ câu sai đáp án thật sự
        with open(unsolved_file, 'w', encoding='utf-8') as f:
            f.writelines(keep_lines)

        # Gỡ các ID lỗi API ra khỏi checkpoint → để process_part() tự nhận lại
        if os.path.exists(state_file):
            with open(state_file, 'r') as f:
                processed_ids = set(json.load(f))
            processed_ids -= api_error_ids
            with open(state_file, 'w') as f:
                json.dump(list(processed_ids), f)

        parts_to_retry.add(part_num)
        total_retry += len(api_error_ids)
        print(f"[Retry] Part {part_num}: {len(api_error_ids)} câu bị api_error sẽ được chạy lại")

    print(f"[Retry] Tổng cộng: {total_retry} câu cần retry từ {len(parts_to_retry)} part(s)")
    return parts_to_retry

def main():
    print("Đang khởi tạo Auto-Evaluator...")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ============================
    # PHASE 1: Xử lý chính
    # ============================
    print("\n" + "="*60)
    print("  PHASE 1: XỬ LÝ CHÍNH - 9 PARTS")
    print("="*60)

    part_queue = queue.Queue()
    for part_num in range(1, 10):
        part_queue.put(part_num)

    threads = []
    for server_config in SERVERS:
        t = threading.Thread(target=worker_loop, args=(server_config, part_queue))
        threads.append(t)
        t.start()

    for t in threads:
        t.join()

    print("\n✅ Phase 1 hoàn tất!")

    # ============================
    # PHASE 2: Rà soát & Retry lỗi API
    # ============================
    if not TEST_MODE:
        print("\n" + "="*60)
        print("  PHASE 2: RÀ SOÁT & RETRY CÁC CÂU LỖI API")
        print("="*60)

        parts_to_retry = cleanup_api_errors()

        if parts_to_retry:
            retry_queue = queue.Queue()
            for part_num in sorted(parts_to_retry):
                retry_queue.put(part_num)

            threads = []
            for server_config in SERVERS:
                t = threading.Thread(target=worker_loop, args=(server_config, retry_queue))
                threads.append(t)
                t.start()

            for t in threads:
                t.join()

            print("\n✅ Phase 2 hoàn tất! Đã retry xong các câu lỗi API.")
        else:
            print("Không có câu nào bị lỗi API. Tuyệt vời! 🎉")

    print("\n" + "="*60)
    print("  HOÀN TẤT TOÀN BỘ QUY TRÌNH!")
    print("="*60)

if __name__ == "__main__":
    main()

