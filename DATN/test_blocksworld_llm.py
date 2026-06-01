import sys
import os
import json
import re
from openai import OpenAI

# Hỗ trợ Unicode cho Windows Console
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding='utf-8')

# Load .env nếu có
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# Đảm bảo import được các module từ folder common và phase1_environment
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from common.config import OPENAI_API_KEY, MODEL_NAME
    from phase1_environment.mdp_environments import Blocksworld_Env
except ImportError:
    print("Lỗi: Không tìm thấy module common.config hoặc phase1_environment.mdp_environments.")
    sys.exit(1)

def test_blocksworld_gpt4o_mini():
    """
    Hàm kiểm thử khả năng lập kế hoạch của GPT-4o-mini trên một mẫu Blocksworld.
    """
    # 1. Load dữ liệu mẫu từ JSON đã chuẩn bị ở Phase 1
    data_path = os.path.join("phase1_environment", "data", "blocksworld_raw.json")
    if not os.path.exists(data_path):
        print(f"Lỗi: Không tìm thấy file dữ liệu tại {data_path}")
        return

    with open(data_path, 'r') as f:
        data = json.load(f)
    
    # Lấy mẫu bw_0 (hoặc mẫu đầu tiên)
    sample = data[0]
    print(f"--- Đang test mẫu ID: {sample['id']} ---")
    
    # Khởi tạo môi trường MDP
    env = Blocksworld_Env(sample['initial_state'], sample['goal_state'])
    initial_obs = env.reset()
    
    # 2. Xây dựng Prompt cho LLM
    prompt = f"""Bạn là một chuyên gia lập kế hoạch (Planning AI) trong thế giới các khối (Blocksworld).
Mục tiêu của bạn là đưa ra một chuỗi hành động tối ưu để chuyển từ Trạng thái ban đầu sang Trạng thái đích.

Các hành động hợp lệ:
- pick_up(X): Nhấc khối X lên từ bàn (nếu X đang trống và tay đang rảnh).
- put_down(X): Đặt khối X xuống bàn (nếu đang cầm X).
- stack(X, Y): Đặt khối X lên trên khối Y (nếu đang cầm X và Y đang trống).
- unstack(X, Y): Nhấc khối X ra khỏi khối Y (nếu X đang trên Y, X trống và tay đang rảnh).

Trạng thái ban đầu: {json.dumps(initial_obs)}
Trạng thái đích: {json.dumps(sample['goal_state'])}

Hãy liệt kê danh sách các bước theo định dạng:
Bước 1: [hành động]
Bước 2: [hành động]
...

Lưu ý: Chỉ đưa ra hành động, không giải thích dài dòng.
"""

    # Lấy API Key từ config hoặc env trực tiếp
    api_key = OPENAI_API_KEY or os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("Lỗi: OPENAI_API_KEY chưa được thiết lập.")
        return

    client = OpenAI(api_key=api_key)
    
    print(f"--- Đang gọi model: {MODEL_NAME} ---")
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": "You are an expert automated planner."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.0 # Deterministic
        )
        
        raw_plan = response.choices[0].message.content
        print("\n--- Kế hoạch từ Model ---")
        print(raw_plan)
        
        # 4. Thực thi và kiểm chứng trên Môi trường MDP
        print("\n--- Bắt đầu Verify kế hoạch trên Simulator ---")
        # Tìm các bước kiểu "Bước 1: ..." hoặc "Action 1: ..."
        steps = re.findall(r'(?:Bước|Step|Action)\s+\d+:\s*(.*)', raw_plan, re.IGNORECASE)
        
        if not steps:
            # Fallback nếu model trả về list đơn thuần
            steps = raw_plan.strip().split('\n')
            steps = [s for f in steps if (s := re.sub(r'^\d+[\.\)]\s*', '', f.strip()))]

        for i, act in enumerate(steps):
            clean_action = act.strip()
            if not clean_action or clean_action.startswith("---"): continue
            
            obs, reward, done, info = env.step(clean_action)
            
            status = "✅ Hợp lệ" if "error" not in info else f"❌ Lỗi: {info['error']}"
            print(f"Step {i+1}: {clean_action} -> {status}")
            
            if done:
                print("\n🎉 Chúc mừng! Model đã hoàn thành mục tiêu.")
                break
            if "error" in info:
                print("🛑 Dừng lại do hành động không hợp lệ.")
                break
        else:
            if not done:
                print("\n⚠️ Model đã thực hiện hết các bước nhưng chưa đạt được mục tiêu.")

    except Exception as e:
        print(f"Lỗi khi gọi API hoặc thực thi: {e}")

if __name__ == "__main__":
    test_blocksworld_gpt4o_mini()
