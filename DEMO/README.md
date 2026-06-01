# Math Studio

Math Studio is a math-focused chat interface built with React, TypeScript, and Vite. It is designed to connect to a local or remote reasoning model, stream responses, render mathematical content, and provide a clean user-facing demo for the thesis project.

The app works well as the presentation layer for local LLM experiments: it can talk to an OpenAI-compatible server, a llama.cpp server, or a simple custom `/api/chat` backend.

## Features

- Modern chat interface for math and reasoning tasks.
- Streaming assistant responses with thinking/reasoning support.
- Conversation history saved in `localStorage`.
- Automatic conversation titles from the first user message.
- Responsive layout for desktop and mobile.
- Math-friendly rendering through MathJax.
- Flexible API client with multiple backend fallbacks.

## Requirements

- Node.js 16 or newer
- npm or yarn
- A backend model server, if you want live model responses

## Install

```bash
npm install
```

## Run The App

Development mode:

```bash
npm run dev
```

The app usually opens at:

```text
http://localhost:5173
```

Build for production:

```bash
npm run build
npm run preview
```

## API Configuration

By default, the frontend uses:

```text
http://localhost:8080
```

You can override it with `VITE_API_URL`:

```bash
# Windows cmd
set VITE_API_URL=http://localhost:8080

# Windows PowerShell
$env:VITE_API_URL="http://localhost:8080"

# Linux/macOS
export VITE_API_URL=http://localhost:8080

npm run dev
```

The API client tries these endpoint styles in order:

```text
POST /v1/chat/completions
POST /completion
POST /api/chat
```

This makes the demo compatible with OpenAI-style vLLM servers, llama.cpp completion servers, and lightweight custom backends.

## Run Frontend And Backend On Windows

From the `DEMO/` folder, run:

```cmd
run-all.bat
```

This starts:

- a backend server on `http://localhost:8080`,
- the Vite frontend with `VITE_API_URL=http://localhost:8080`.

Example llama.cpp server command:

```powershell
D:\DEMO\backend\llama-b9354-bin-win-cpu-x64\llama-server.exe -m D:\DEMO\backend\models\qwen3-gsm8k-q4.gguf -c 5120 --port 8080
```

## Simple `/api/chat` Backend Contract

If you build your own backend, expose:

```text
POST /api/chat
Content-Type: application/json
```

Request body:

```json
{
  "message": "Solve 12 + 30"
}
```

Response body:

```json
{
  "response": "12 + 30 = 42"
}
```

Error body:

```json
{
  "error": "Error description"
}
```

## Project Structure

```text
src/
|-- components/           # React UI components
|   |-- ChatArea.tsx      # Message display area
|   |-- ChatInput.tsx     # User input form
|   |-- ChatMessage.tsx   # Individual message bubble
|   |-- Sidebar.tsx       # Conversation list
|   `-- Welcome.tsx       # Empty-state welcome view
|-- styles/               # Component CSS files
|   |-- ChatArea.css
|   |-- ChatInput.css
|   |-- ChatMessage.css
|   |-- Sidebar.css
|   `-- Welcome.css
|-- types/                # TypeScript types
|   `-- index.ts
|-- utils/                # API and response parsing utilities
|   |-- api.ts
|   `-- modelResponse.ts
|-- config/               # App configuration
|   `-- mathConfig.ts
|-- App.tsx
|-- App.css
|-- main.tsx
`-- index.css
```

## Workflow

1. The user sends a math or reasoning question.
2. The app creates or updates the active conversation.
3. `chatApi.sendMessageStream` sends the prompt to the configured backend.
4. Streaming chunks are parsed into visible answer text and optional thinking text.
5. The final response is saved into the conversation history.

## Scripts

```bash
npm run dev      # Start Vite development server
npm run build    # Type-check and build production assets
npm run preview  # Preview the production build
npm run lint     # Run ESLint on TypeScript/React source files
```

## Notes

- Runtime configuration can be copied from `../.env.example` or `DEMO/.env.example`.
- Do not commit real `.env` files or local model weights.
- Large local model files such as `.gguf`, `.bin`, and `.safetensors` should stay outside Git.

Math Studio is intentionally simple on the outside and flexible underneath, which makes it a good demo surface for the reasoning experiments in this repository.
