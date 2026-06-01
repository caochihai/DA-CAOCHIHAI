# FPT AI Factory — vLLM Deployment Config

## Model
**Qwen/Qwen3-4B-Thinking-2507-FP8**

---

## Container Setup

| Thông số | Giá trị |
|---|---|
| **Template** | `vllm-openai-v0.10.1` |
| **GPU** | 1x H100 SXM (80GB VRAM) |
| **HTTP Port** | `8000` |
| **TCP Port** | `22` |
| **Persistent Disk** | `10 GB` |
| **Disk Path** | `/workspace` |

---

## Environment Variables

| Key | Value |
|---|---|
| `HUGGING_FACE_HUB_TOKEN` | `your_hf_token` |

---

## Startup Commands

**Command:**
```
python3
-m
vllm.entrypoints.openai.api_server
```

**Arguments:**
```
--model
Qwen/Qwen3-4B-Thinking-2507-FP8
--gpu-memory-utilization
0.9
--max-model-len
8192
```

---

## API Endpoint

```
https://qwenthinking-nr6so7ef-8000.serverless.fptcloud.com
```

---

## Gọi API

### Curl
```bash
curl -X POST https://qwenthinking-nr6so7ef-8000.serverless.fptcloud.com/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-4B-Thinking-2507-FP8",
    "messages": [
      {"role": "user", "content": "câu hỏi của bạn"}
    ],
    "max_tokens": 2048,
    "temperature": 0.6
  }'
```

### Python
```python
from openai import OpenAI

client = OpenAI(
    base_url="https://qwenthinking-nr6so7ef-8000.serverless.fptcloud.com/v1",
    api_key="none"
)

response = client.chat.completions.create(
    model="Qwen/Qwen3-4B-Thinking-2507-FP8",
    messages=[
        {"role": "user", "content": "câu hỏi của bạn"}
    ],
    max_tokens=2048,
    temperature=0.6
)

print(response.choices[0].message.content)
```

---

## Chi phí

| Thành phần | Giá |
|---|---|
| GPU H100 | `$2.54/giờ` |
| Persistent Disk 10GB | `$0.00230/giờ` |
| **Tổng** | **~$2.54/giờ** |

---

## Lưu ý

- ⚠️ **Tiền tính từ lúc nhấn Create** — kể cả đang khởi động
- ✅ **Stop container** khi không dùng để ngừng tính tiền GPU
- 🗑️ **Delete container** để chắc chắn không bị tính thêm
- 📝 Response trả về dạng `<think>...</think>` lẫn trong `content`