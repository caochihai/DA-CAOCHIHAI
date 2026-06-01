# Example Backend Implementation with Llama.cpp

This document provides example backend implementations for the math chat app.

## 1. Python Backend with Flask

```python
# requirements.txt
Flask==2.3.0
Flask-CORS==4.0.0
```

```python
# app.py
from flask import Flask, request, jsonify
from flask_cors import CORS
import subprocess
import os

app = Flask(__name__)
CORS(app)

LLAMA_PATH = "./main"
MODEL_PATH = "./model.gguf"

@app.route('/api/chat', methods=['POST'])
def chat():
    data = request.json
    message = data.get('message', '')
    system_prompt = data.get('system', None)

    if not message:
        return jsonify({'error': 'Message cannot be empty'}), 400

    prompt = message
    if system_prompt:
        prompt = f"{system_prompt}\n\n{message}"

    try:
        cmd = [
            LLAMA_PATH,
            '-m', MODEL_PATH,
            '-n', '256',
            '-p', prompt,
            '--no-display-prompt',
            '-e'
        ]
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=60
        )

        if result.returncode != 0:
            return jsonify({'error': f'Llama error: {result.stderr}'}), 500

        response = result.stdout.strip()
        return jsonify({'response': response})

    except subprocess.TimeoutExpired:
        return jsonify({'error': 'Request timeout'}), 504
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    if not os.path.exists(LLAMA_PATH):
        print(f"Error: Llama executable not found at {LLAMA_PATH}")
        exit(1)
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model not found at {MODEL_PATH}")
        exit(1)

    print(f"Starting server with Llama at {LLAMA_PATH}")
    print(f"Using model: {MODEL_PATH}")
    app.run(debug=True, port=5000)
```

**Install and run:**

```bash
pip install -r requirements.txt
python app.py
```

## 2. Node.js Backend with Express

```javascript
// package.json
{
  "name": "chat-api-backend",
  "version": "1.0.0",
  "dependencies": {
    "express": "^4.18.0",
    "cors": "^2.8.5"
  }
}
```

```javascript
// server.js
const express = require('express');
const cors = require('cors');
const { spawn } = require('child_process');

const app = express();
app.use(cors());
app.use(express.json());

const LLAMA_PATH = './main';
const MODEL_PATH = './model.gguf';

app.post('/api/chat', (req, res) => {
  const { message, system } = req.body;

  if (!message) {
    return res.status(400).json({ error: 'Message cannot be empty' });
  }

  const prompt = system ? `${system}\n\n${message}` : message;

  const llama = spawn(LLAMA_PATH, [
    '-m', MODEL_PATH,
    '-n', '256',
    '-p', prompt,
    '--no-display-prompt',
    '-e'
  ]);

  let stdout = '';
  let stderr = '';

  llama.stdout.on('data', (data) => {
    stdout += data.toString();
  });

  llama.stderr.on('data', (data) => {
    stderr += data.toString();
  });

  llama.on('close', (code) => {
    if (code !== 0) {
      return res.status(500).json({ error: `Llama error: ${stderr}` });
    }
    res.json({ response: stdout.trim() });
  });

  llama.on('error', (error) => {
    res.status(500).json({ error: error.message });
  });

  setTimeout(() => {
    llama.kill();
    res.status(504).json({ error: 'Request timeout' });
  }, 60000);
});

app.listen(5000, () => {
  console.log('Server running on http://localhost:5000');
  console.log(`Using Llama at: ${LLAMA_PATH}`);
  console.log(`Using model: ${MODEL_PATH}`);
});
```

**Install and run:**

```bash
npm install
node server.js
```

## 3. Setup Llama.cpp

1. Clone the repository:
   ```bash
   git clone https://github.com/ggerganov/llama.cpp
   cd llama.cpp
   ```

2. Build the project:
   - Linux/Mac:
     ```bash
     make
     ```
   - Windows (PowerShell):
     ```powershell
     mkdir build
     cd build
     cmake ..
     cmake --build . --config Release
     cd ..
     ```

3. Download a GGUF model:
   - Example sources: https://huggingface.co/models?other=gguf
   - Example model: `mistral-7b-instruct.Q4_K_M.gguf`

4. Test the model:
   ```bash
   ./main -m model.gguf -n 128 -p "Hello, how are you?"
   ```

## 4. Environment configuration

Create `.env` in the React project root:

```env
VITE_API_URL=http://localhost:8080
```

Or set the variable when running:

```bash
# Windows (cmd)
set VITE_API_URL=http://localhost:8080 && npm run dev

# Windows (PowerShell)
$env:VITE_API_URL="http://localhost:8080"; npm run dev

# Linux/Mac
export VITE_API_URL=http://localhost:8080 && npm run dev
```

Example backend command:

```powershell
D:\DEMO\backend\llama-b9354-bin-win-cpu-x64\llama-server.exe -m D:\DEMO\backend\models\qwen3-gsm8k-q4.gguf -c 5120 --port 8080
```

## 5. Troubleshooting

**Error: "Cannot find module 'XXXX'"**
- Check `LLAMA_PATH` and `MODEL_PATH`
- Ensure `main` is executable: `chmod +x main`

**Error: "Connection refused"**
- Verify the backend server is running
- Check the port (default: 5000)
- Verify `VITE_API_URL` in the frontend

**Slow responses**
- Large models need more compute
- Reduce `-n` (max tokens) for faster responses
- Use a smaller model (e.g. 7B instead of 70B)

**Out of memory**
- Reduce `--ctx-size`
- Use a quantized model (Q4, Q5 instead of F16)
- Increase RAM or swap

