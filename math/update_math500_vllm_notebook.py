import json
from pathlib import Path


NOTEBOOK_PATH = Path("0147-nguyễns-notebook-may-25.ipynb")
SCRIPT_PATH = Path("benchmark_math500_qwen3_grpo_vllm.py")


def code_cell(source):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


def markdown_cell(source):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": source.splitlines(keepends=True),
    }


script = SCRIPT_PATH.read_text(encoding="utf-8")

nb = {
    "cells": [
        markdown_cell(
            "# MATH-500 vLLM Benchmark\n\n"
            "Notebook nay benchmark `Makrrr/Qwen3-1.7B-GSM8K-GRPO-verl` "
            "tren `HuggingFaceH4/MATH-500` bang vLLM.\n\n"
            "Output se luu vao `/root/math500_eval_qwen3_grpo_vllm`.\n"
        ),
        code_cell(
            "# Chay cell nay neu moi tao runtime hoac gap loi typing_extensions/pydantic/vLLM.\n"
            "# Sau khi cai xong, restart kernel/runtime roi chay cac cell ben duoi.\n"
            "import sys\n\n"
            "INSTALL_DEPS = False\n\n"
            "if INSTALL_DEPS:\n"
            "    !{sys.executable} -m pip install --no-cache-dir -U \"typing_extensions>=4.15.0\" \"pydantic>=2.13.0\" \"pydantic-core>=2.41.0\"\n"
            "    !{sys.executable} -m pip install --no-cache-dir -U datasets transformers tqdm vllm\n"
            "    print(\"Install done. Restart kernel/runtime, set INSTALL_DEPS=False, then run benchmark.\")\n"
        ),
        code_cell(
            "# Quick environment check.\n"
            "from typing_extensions import Sentinel\n"
            "import vllm\n"
            "print(\"Sentinel OK\")\n"
            "print(\"vLLM:\", vllm.__version__)\n"
            "!nvidia-smi\n"
        ),
        code_cell(script),
    ],
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "pygments_lexer": "ipython3",
        },
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

NOTEBOOK_PATH.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("Wrote notebook")
