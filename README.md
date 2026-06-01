# DATN-CAOCHIHAI

A graduation thesis project focused on **training, evaluating, and demonstrating the reasoning ability of large language models on logical and mathematical problem-solving tasks**. The project covers the full workflow from dataset construction and model fine-tuning to benchmarking, error analysis, reporting, and an interactive demo interface for real-time model testing.

What makes this project stand out is that it does not stop at simply "running a model." It includes a fairly complete research pipeline: cleaned datasets, SFT/GRPO/DPO/DAPO training strategies, benchmarks across multiple reasoning styles, result reports, and a frontend demo that turns the research work into something people can actually experience.

## Highlights

- **Clear research direction:** focuses on multi-step reasoning tasks such as Game24, ProntoQA, BlocksWorld, GSM8K, and MATH-500.
- **Well-rounded pipeline:** covers data preprocessing, training, evaluation, report generation, and visualization.
- **Multiple reasoning strategies:** includes baseline prompting, Chain-of-Thought, Tree-of-Thought, SFT, GRPO, DPO, and DAPO experiments.
- **End-user demo:** `DEMO/` is a React + TypeScript Math Studio application with streaming responses, conversation history, and support for OpenAI-compatible or llama.cpp-style backends.
- **Strong evaluation mindset:** benchmark scripts are separated by task, with summaries, reports, error breakdowns, and visualizations instead of only manual result notes.

## Representative Results

Based on the summary files currently included in the project:

| Benchmark | Model / Strategy | Result |
|---|---:|---:|
| ProntoQA | DeepSeek-R1-0528-Qwen3-8B + CoT | 97.93% |
| ProntoQA | DeepSeek-R1-Distill-Qwen-7B + CoT | 96.61% |
| Game24 | DeepSeek-R1-Distill-Qwen-7B + ToT | 45.33% |
| MATH-500 | Qwen3-1.7B base | 55.20% |
| MATH-500 | Qwen3-1.7B GRPO | 65.60% |
| GSM8K | Qwen3-1.7B DPO/GRPO experiment line | 77.20% |

These numbers show clear experimental improvement, especially on tasks that require mathematical reasoning and strict answer verification.

## Project Structure

```text
.
|-- DATN/                         # Main research workspace
|   |-- analysis/                 # Notebooks, plots, and analysis reports
|   |-- common/                   # Shared config, evaluator, and reporter code
|   |-- evaluate_trained_models/  # Evaluation scripts for fine-tuned models
|   |-- pipeline/                 # Baseline / CoT / ToT benchmark pipelines
|   |-- train_model/              # SFT and GRPO training scripts
|   |-- traning_data/             # Training data processing scripts
|   `-- Docs/                     # Thesis documents
|-- DEMO/                         # Math Studio demo application
|   |-- src/                      # React + TypeScript frontend
|   |-- backend/                  # Local model / llama.cpp integration
|   `-- package.json              # Frontend scripts
|-- math/                         # DAPO/DPO math experiments and benchmarks
|   |-- *.py                      # Data processing, training, and benchmark scripts
|   |-- *.md                      # Method notes and dataset descriptions
|   `-- requirements.txt
|-- .env.example
|-- .gitignore
`-- README.md
```

## Tech Stack

- **Python** for data processing, benchmarking, training pipelines, and reporting.
- **Hugging Face Transformers / Datasets** for model and dataset workflows.
- **vLLM / llama.cpp** for high-speed inference and local model serving.
- **OpenAI-compatible APIs** for asynchronous LLM benchmark pipelines.
- **React + TypeScript + Vite** for the interactive demo interface.
- **Matplotlib / Seaborn / Pandas** for analysis and visualization.

## Quick Start

### 1. Python environment for DATN

```powershell
cd DATN
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

Some scripts require tokens or custom endpoints. Copy the example environment file and fill in the values you need:

```powershell
Copy-Item ..\.env.example .env
```

Common variables:

```env
OPENAI_API_KEY=your_openai_key
HF_TOKEN=your_huggingface_token
WANDB_API_KEY=your_wandb_key
PIPELINE_OUTPUT_ROOT=./pipeline_outputs
```

### 2. Summarize benchmark outputs

```powershell
cd DATN
python summarize_pipeline_outputs.py
```

The generated summaries and reports are written to the corresponding output directories.

### 3. Run the Math Studio demo

```powershell
cd DEMO
npm install
npm run dev
```

By default, the frontend calls the backend at:

```text
http://localhost:8080
```

You can override the backend endpoint with an environment variable:

```powershell
$env:VITE_API_URL="http://localhost:8080"
npm run dev
```

The demo supports several endpoint styles, including `/v1/chat/completions`, `/completion`, and `/api/chat`, so it can connect flexibly to a llama.cpp server or a custom backend.

### 4. Math DAPO/DPO experiments

```powershell
cd math
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

Main scripts:

```text
visualize_dapo_math.py             # Analyze and visualize DAPO-Math data
build_dpo_dataset_async.py         # Build DPO data from correct/incorrect responses
train_dpo_qwen3_h100_pairs.py      # Train Qwen3 1.7B with DPO
benchmark_math500_qwen3_grpo.py    # Run MATH-500 benchmark
```

## Data And Artifact Notes

Directories such as `venv/`, `node_modules/`, benchmark outputs, checkpoints, model weights, large datasets, and archives are ignored through `.gitignore`. This keeps the repository clean, lightweight, and suitable for GitHub.

Recommended files to commit:

- source code,
- data processing / training / evaluation scripts,
- example configuration files,
- important reports,
- README and documentation.

Files that should not be committed:

- `.env`,
- API tokens,
- large checkpoints or model weights,
- raw datasets,
- generated outputs,
- virtual environments.

## Project Impression

This is a strong research-oriented AI project: it has a clear problem space, multiple experimental directions, comparative results, evaluation pipelines, and a working demo interface. The structure shows a valuable thesis mindset: not only trying to achieve good results, but also proving, analyzing, and packaging those results into a system that can be rerun and reviewed.

In short, this project has the backbone of a serious AI thesis and enough product polish for others to immediately see what has been built.
