@echo off
setlocal
pushd "%~dp0"

echo Starting backend in a new window...
start "Math Master Backend" /D "%~dp0" cmd /k "backend\llama-b9354-bin-win-cpu-x64\llama-server.exe -m backend\models\qwen3-gsm8k-q4.gguf -c 5120 --port 8080"

echo Waiting a moment for backend to initialize...
timeout /t 2 /nobreak >nul

echo Starting frontend in a new window...
start "Math Master Frontend" /D "%~dp0" cmd /k "set VITE_API_URL=http://localhost:8080&& npm run dev"

echo All processes started.
popd
