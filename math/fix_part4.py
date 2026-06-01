import json
import os

file_path = r'D:\math\output\part_4\sft_easy.jsonl'
state_file = r'D:\math\output\part_4\processed_ids.json'

seen_ids = set()
unique_lines = []
dup_count = 0

with open(file_path, 'r', encoding='utf-8') as f:
    for line in f:
        data = json.loads(line)
        item_id = data['id']
        if item_id not in seen_ids:
            seen_ids.add(item_id)
            unique_lines.append(line)
        else:
            dup_count += 1
            print(f"  Duplicate found: id={item_id}")

print(f"Total duplicates removed: {dup_count}")

# Tạo checkpoint từ các ID đã xử lý
if not os.path.exists(state_file):
    with open(state_file, 'w') as f:
        json.dump(list(seen_ids), f)
    print(f"Created checkpoint with {len(seen_ids)} ids")
else:
    # Merge với checkpoint cũ nếu đã tồn tại
    with open(state_file, 'r') as f:
        existing = set(json.load(f))
    merged = existing | seen_ids
    with open(state_file, 'w') as f:
        json.dump(list(merged), f)
    print(f"Merged checkpoint: {len(existing)} existing + {len(seen_ids)} from file = {len(merged)} total")

# Ghi lại file đã dedup
with open(file_path, 'w', encoding='utf-8') as f:
    f.writelines(unique_lines)

print(f"Done. {len(unique_lines)} unique items kept in sft_easy.jsonl")
