# %% [markdown]
# # PHÂN TÍCH CHUYÊN SÂU: KHÔNG GIAN TRẠNG THÁI BLOCKS WORLD
# Báo cáo này phân tích chi tiết dữ liệu tiền huấn luyện dựa trên các khía cạnh: State Space, Goal Depth, Graph Connectivity và Feature Correlation theo yêu cầu.

# %%
import os
import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Thiết lập giao diện hiển thị chuyên nghiệp
sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = [12, 6]
plt.rcParams['figure.dpi'] = 100
COLORS = {"primary": "#2E86AB", "secondary": "#E91E63", "accent": "#F6F5AE"}

bw_dir = r"../dataset/raw_data/blocksworld/generated"

# --- Hàm phụ trợ phân tích PDDL ---
def parse_pddl(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    init_match = re.search(r"\(:init(.*?)\)", content, re.DOTALL)
    goal_match = re.search(r"\(:goal(.*?)\)\)", content, re.DOTALL)
    init_state = init_match.group(1).strip() if init_match else ""
    goal_state = goal_match.group(1).strip() if goal_match else ""
    
    # 1. State Space: Đếm số tháp (stacks), số khối rảnh (clear)
    n_blocks = len(set(re.findall(r"\b(b\d+|block\d+|[a-z])\b", content)))
    n_stacks = init_state.count("ontable")
    n_clear = init_state.count("clear")
    n_goals = goal_state.count("on ") + goal_state.count("ontable ")
    
    # Validity check: Không thể có 0 tháp hoặc 0 khối rảnh nếu có block
    is_valid = (n_stacks > 0) and (n_clear > 0)
    
    # 2. Goal Depth (Heuristic approximation)
    init_preds = set(re.findall(r"\([a-z]+ [a-z0-9 ]+\)", init_state))
    goal_preds = set(re.findall(r"\([a-z]+ [a-z0-9 ]+\)", goal_state))
    misplaced = len(goal_preds - init_preds)
    estimated_depth = misplaced * 2  # Cần ít nhất 1 unstack + 1 stack
    
    # 3. Graph/Connectivity: Out-degree xấp xỉ
    # Mỗi clear block có thể di chuyển lên các clear block khác hoặc bàn
    out_degree = n_clear * n_clear
    
    # 4. Sparsity: Độ thưa ma trận kề (Adjacency Matrix)
    if n_blocks > 1:
        sparsity = 1.0 - ((n_blocks - n_stacks) / (n_blocks * (n_blocks - 1)))
    else:
        sparsity = 1.0

    return {
        "file": os.path.basename(file_path),
        "n_blocks": n_blocks,
        "n_stacks": n_stacks,
        "n_clear": n_clear,
        "n_goals": n_goals,
        "estimated_depth": estimated_depth,
        "out_degree": out_degree,
        "sparsity": sparsity,
        "is_valid": is_valid
    }

# Load dữ liệu
records = []
if os.path.exists(bw_dir):
    for root, dirs, files in os.walk(bw_dir):
        for file in files:
            if file.endswith(".pddl") and "domain" not in file:
                records.append(parse_pddl(os.path.join(root, file)))

df = pd.DataFrame(records)
print(f"--- EDA: Đã load {len(df)} mẫu PDDL ---")

# %% [markdown]
# ## 1. Phân tích phân phối Không gian trạng thái (State Space Distribution)
# **Mục đích:** Thống kê cấu hình tháp, Data Balancing và Validity Check để tránh model bị "overfit" trên các trạng thái đơn giản.

# %%
invalid_cases = df[~df['is_valid']]
print(f"❌ Số lượng mẫu không hợp lệ (Vô lý): {len(invalid_cases)} / {len(df)}")

plt.figure(figsize=(10, 5))
sns.countplot(data=df, x='n_stacks', palette="viridis", hue='n_stacks', legend=False)
plt.title("Thống kê Cấu hình khối (Số lượng Tháp tại Init)", fontsize=14, fontweight='bold')
plt.xlabel("Số lượng Tháp (Stacks)", fontsize=12)
plt.ylabel("Số lượng Mẫu", fontsize=12)
plt.tight_layout()
plt.show()

print(f"📊 Nhận xét: Số tháp trung bình là {df['n_stacks'].mean():.2f}. Nếu dữ liệu dồn về 1 tháp, Agent khó học cách giải các bài có cấu trúc rải rác.")

# %% [markdown]
# ## 2. Định lượng Độ khó qua Độ sâu mục tiêu (Goal Depth)
# **Mục đích:** Sử dụng *Shortest Path Labeling Approximation* để phân phối độ khó ($d$). Biểu đồ cần có độ trải dài từ 2-3 bước đến 15-20 bước.

# %%
plt.figure(figsize=(12, 5))
sns.histplot(df['estimated_depth'], bins=15, kde=True, color=COLORS['secondary'], alpha=0.7)
plt.axvline(df['estimated_depth'].mean(), color='blue', linestyle='--', linewidth=2, label=f"Trung bình: {df['estimated_depth'].mean():.1f} bước")
plt.title("Phân phối Độ sâu Mục tiêu Xấp xỉ (Estimated Goal Depth)", fontsize=14, fontweight='bold', pad=15)
plt.xlabel("Độ sâu mục tiêu xấp xỉ (d - số bước cần thiết)", fontsize=12)
plt.ylabel("Tần suất", fontsize=12)
plt.legend()
plt.tight_layout()
plt.show()

df['Difficulty'] = pd.cut(df['estimated_depth'], bins=[-1, 5, 10, 100], labels=['Dễ (0-5)', 'Trung bình (6-10)', 'Khó (>10)'])
print("--- PHÂN BỔ ĐỘ KHÓ ---")
print(df['Difficulty'].value_counts())

# %% [markdown]
# ## 3. Phân tích Connectivity & Graph-based
# **Mục đích:** Đánh giá Degree Distribution (Out-degree). Không gian trạng thái của Blocks World thường "gầy nhưng sâu", dễ dính Dead-ends.

# %%
plt.figure(figsize=(10, 5))
sns.kdeplot(df['out_degree'], fill=True, color=COLORS['primary'], alpha=0.6)
plt.title("Degree Distribution (Out-Degree hợp lệ tại Init)", fontsize=14, fontweight='bold')
plt.xlabel("Số lượng hành động hợp lệ (Branching Factor)", fontsize=12)
plt.ylabel("Mật độ xác suất", fontsize=12)
plt.tight_layout()
plt.show()

print(f"🔗 Branching factor trung bình: {df['out_degree'].mean():.2f}. Mức độ phân nhánh nhỏ đòi hỏi chiến lược Action Masking hiệu quả khi thiết kế Neural Network.")

# %% [markdown]
# ## 4. Vector hóa và Kiểm tra tương quan (Representation Analysis)
# **Mục đích:** Sparsity Check cho Adjacency Matrix và kiểm tra sự tương quan đặc trưng (Feature Correlation).

# %%
# Vẽ hai biểu đồ cạnh nhau: Sparsity và Heatmap
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Biểu đồ 1: Sparsity Check
sns.histplot(df['sparsity'], bins=10, color='purple', ax=axes[0])
axes[0].set_title("Độ thưa của Ma trận kề (Sparsity Check)", fontsize=13, fontweight='bold')
axes[0].set_xlabel("Sparsity Ratio")

# Biểu đồ 2: Heatmap Tương quan
features = ['n_blocks', 'n_stacks', 'n_clear', 'n_goals', 'estimated_depth', 'out_degree']
corr_matrix = df[features].corr()
sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", fmt=".2f", linewidths=1, ax=axes[1])
axes[1].set_title("Feature Correlation Heatmap", fontsize=13, fontweight='bold')

plt.tight_layout()
plt.show()

print("🔍 Nhận xét Tương quan:")
print("1. Đặc trưng 'n_blocks' và 'estimated_depth' sẽ quyết định độ khó.")
print("2. 'Sparsity' quá cao sẽ yêu cầu kỹ thuật Graph Neural Network (GNN) thay vì MLP truyền thống để nhúng trạng thái (State Embedding).")

# %% [markdown]
# ## 6. Kiểm thử mô phỏng với o3-mini (English Prompt)
# **Mục đích:** Đánh giá khả năng lập kế hoạch của Reasoning Model (o3-mini) trên một mẫu thực tế từ bộ dữ liệu và kiểm chứng bằng Simulator môi trường MDP.

# %%
import sys
import json
from openai import OpenAI

# Đảm bảo đường dẫn để import common và phase1_environment
sys.path.append("..") 
try:
    from common.config import OPENAI_API_KEY
    from phase1_environment.mdp_environments import Blocksworld_Env
except ImportError:
    print("⚠️ Cảnh báo: Không tìm thấy module common/phase1.")

def test_llm_planning(sample_idx=0, model_name="o3-mini"):
    # 1. Load mẫu dữ liệu thực tế từ Phase 1
    raw_path = "../phase1_environment/data/blocksworld_raw.json"
    if not os.path.exists(raw_path):
        print("❌ Error: blocksworld_raw.json not found.")
        return

    with open(raw_path, 'r') as f:
        data = json.load(f)
    
    sample = data[sample_idx]
    env = Blocksworld_Env(sample['initial_state'], sample['goal_state'])
    obs = env.reset()
    
    # 2. Xây dựng Prompt suy luận bằng tiếng Anh (Tối ưu cho o3-mini)
    prompt = f"""You are an expert automated planner in a Blocksworld environment.
Goal: Transition from the Initial State to the Goal State using a sequence of valid actions.

Valid actions:
- pick_up(X): Pick up block X from the table.
- put_down(X): Put down block X on the table.
- stack(X, Y): Stack block X on top of block Y.
- unstack(X, Y): Unstack block X from block Y.

Initial State: {json.dumps(obs)}
Goal State: {json.dumps(sample['goal_state'])}

Please output your plan using the following format:
Step 1: [action]
Step 2: [action]
...
"""

    # 3. Gọi model o3-mini thông qua OpenAI API
    api_key = os.getenv("OPENAI_API_KEY") or (OPENAI_API_KEY if 'OPENAI_API_KEY' in globals() else None)
    if not api_key:
        print("❌ Error: OPENAI_API_KEY is not set.")
        return
        
    client = OpenAI(api_key=api_key)
    print(f"--- 🧠 Querying {model_name} with English Prompt ---")
    
    try:
        # o3-mini và các reasoning models không hỗ trợ 'temperature'
        response = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": prompt}]
        )
        
        plan = response.choices[0].message.content
        print(f"\n--- 🧩 Plan for {sample['id']} ---")
        print(plan)
        
        # 4. Kiểm chứng qua Simulator MDP
        print("\n--- 🤖 Simulator Verification ---")
        # Tách các bước hành động
        steps = re.findall(r'(?:Step|Action|Bước)\s+\d+[:\.]\s*(.*)', plan, re.IGNORECASE)
        
        if not steps:
            steps = [s for f in plan.strip().split('\n') if (s := re.sub(r'^\d+[\.\)]\s*', '', f.strip()))]

        for i, act in enumerate(steps):
            clean_action = act.strip()
            if not clean_action or clean_action.startswith("-") or "(" not in clean_action: continue
            
            _, _, done, info = env.step(clean_action)
            status = "✅ Valid" if "error" not in info else f"❌ Error: {info['error']}"
            print(f"S{i+1}: {clean_action} -> {status}")
            
            if done:
                print("\n🎉 SUCCESS: Goal reached!")
                break
            if "error" in info:
                print("🛑 STOPPED: Invalid action logic.")
                break
        else:
            if not done:
                print("\n⚠️ FINISHED: All steps executed but goal not reached.")

    except Exception as e:
        print(f"❌ API Error: {e}")

# Chạy thử với o3-mini
if os.getenv("OPENAI_API_KEY") or (globals().get('OPENAI_API_KEY')):
    test_llm_planning(0, model_name="o3-mini")
else:
    print("⏭️ Skipping test due to missing API Key.")
