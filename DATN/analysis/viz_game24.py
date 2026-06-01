# %% [markdown]
# # PHÂN TÍCH CHUYÊN SÂU: GAME OF 24
# **Đặc trưng bộ dữ liệu**: Đánh giá khả năng tìm kiếm (Tree Search) và tư duy tổ hợp toán học của LLM.
# **Thách thức**: Context ngắn, nhưng không gian tìm kiếm cực lớn. LLM phải thử nghiệm nhiều nhánh trước khi ra kết quả.

# %% [markdown]
# ## 1. Khởi tạo và Tải dữ liệu
# Bước này chúng ta sẽ import thư viện, load file CSV và in ra các thông số cơ bản nhất để có cái nhìn tổng quan.

# %%
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from collections import Counter
from IPython.display import display

# Cấu hình màu sắc
COLORS = {"base": "#2196F3", "highlight": "#F44336", "excluded": "#BDBDBD"}
sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = [10, 5]

# Load dữ liệu
csv_path = r"../dataset/raw_data/game24/24.csv"
if not os.path.exists(csv_path):
    raise FileNotFoundError(f"Không tìm thấy file: {csv_path}")

df = pd.read_csv(csv_path)

print("=== THỐNG KÊ CƠ BẢN ===")
print(f"Tổng số lượng mẫu (Puzzles): {len(df)}")
print("5 mẫu dữ liệu đầu tiên:")
display(df.head())

# %% [markdown]
# ## 2. Phân loại Độ khó (Difficulty Analysis)
# Game 24 sử dụng cột `Solved rate` và `Rank` để đánh giá độ khó. 
# - Bài toán có Rank càng cao thì tỷ lệ giải được càng thấp.
# - **Ngưỡng (Threshold)**: `Rank > 900` được định nghĩa là bài toán Khó (thường bắt buộc phải đi qua các bước trung gian là phân số).

# %%
# Xử lý dữ liệu
df['Solved_Rate_Val'] = df['Solved rate'].str.replace('%', '').astype(float)

# Phân loại
def classify(rank):
    if rank > 900: return 'Khó (Hard)'
    elif rank > 400: return 'Trung bình (Medium)'
    else: return 'Dễ (Easy)'

df['Difficulty'] = df['Rank'].apply(classify)

# In số liệu rõ ràng
diff_counts = df['Difficulty'].value_counts().reindex(['Dễ (Easy)', 'Trung bình (Medium)', 'Khó (Hard)'])
print("=== SỐ LƯỢNG MẪU THEO ĐỘ KHÓ ===")
for diff, count in diff_counts.items():
    print(f"- {diff}: {count} mẫu ({count/len(df)*100:.1f}%)")

# %% [markdown]
# ## 3. Trực quan hóa 1: Phân bố Độ khó (Rank)
# Biểu đồ Histogram để thấy rõ sự dồn đập của các bài toán ở các mức Rank khác nhau. Vùng màu đỏ là vùng LLM thường xuyên thất bại nếu chỉ dùng Chain-of-Thought thông thường.

# %%
plt.figure()
sns.histplot(data=df, x='Rank', bins=30, color=COLORS['base'])
plt.axvline(x=900, color=COLORS['highlight'], linestyle='--', linewidth=2)
plt.text(920, plt.ylim()[1]*0.8, "Vùng Bắt Buộc\nDùng Phân Số\n(Rank > 900)", color=COLORS['highlight'], fontweight='bold')
plt.title('Phân bố Rank trong Game of 24', fontsize=14)
plt.xlabel('Rank (Độ khó tăng dần)')
plt.ylabel('Số lượng bài toán')
plt.show()

# %% [markdown]
# ## 4. Trực quan hóa 2: Khai thác Dữ liệu thô (Tần suất số)
# Đặc thù của Game 24 là các con số từ 1 đến 13. Việc phân tích tần suất xuất hiện của các số này giúp ta hiểu bias của bộ dữ liệu (ví dụ: số nhỏ thường xuất hiện nhiều hơn).

# %%
# Tách các con số từ chuỗi "Puzzles"
all_numbers = []
for p in df['Puzzles'].dropna():
    nums = str(p).split()
    all_numbers.extend([int(n) for n in nums if n.isdigit()])

num_counts = Counter(all_numbers)
freq_data = [num_counts.get(i, 0) for i in range(1, 14)]

plt.figure(figsize=(12, 3))
sns.heatmap([freq_data], annot=True, fmt="d", cmap="Blues", xticklabels=range(1, 14), yticklabels=['Tần suất'])
plt.title('Tần suất xuất hiện của các số (1-13) trong Game 24', fontsize=14)
plt.xlabel('Con số')
plt.show()

# %% [markdown]
# ## 5. Phân tích Chi tiết: Các ví dụ thực tế (Input/Output)
# In ra các bài toán cụ thể ở từng mức độ để hiểu rõ hơn "Dễ" và "Khó" khác nhau như thế nào trong thực tế.

# %%
print("=== VÍ DỤ MINH HỌA THEO ĐỘ KHÓ ===\n")

for diff in ['Dễ (Easy)', 'Trung bình (Medium)', 'Khó (Hard)']:
    sample = df[df['Difficulty'] == diff].sample(1).iloc[0]
    print(f"[{diff.upper()}]")
    print(f" - Input (4 số) : {sample['Puzzles']}")
    print(f" - Solved Rate  : {sample['Solved rate']}")
    print(f" - Mục tiêu     : LLM phải sinh ra biểu thức toán học dùng +, -, *, / sao cho kết quả = 24")
    print(f" - Vị trí Rank  : {sample['Rank']}/1362")
    print("-" * 50)
