import asyncio
import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI


def load_env_file(start_path: str | Path | None = None) -> None:
    current = Path(start_path or __file__).resolve()
    if current.is_file():
        current = current.parent

    for directory in [current, *current.parents]:
        env_path = directory / ".env"
        if not env_path.exists():
            continue
        with open(env_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                key = key.strip()
                value = value.strip().strip('"').strip("'")
                os.environ.setdefault(key, value)
        return


load_env_file()


@dataclass
class LLMResult:
    text: str
    finish_reason: str


def resolve_output_paths(script_file: str, output_filename: str) -> tuple[Path, Path]:
    script_path = Path(script_file).resolve()
    repo_root = script_path.parents[2]
    output_root = Path(
        os.environ.get("PIPELINE_OUTPUT_ROOT", repo_root / "pipeline_outputs")
    )
    run_dir = output_root / script_path.parent.name / script_path.stem
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir / output_filename, run_dir / "run.log"


def setup_logging(log_path: Path, level: str = "INFO") -> logging.Logger:
    logger = logging.getLogger("pipeline")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger


def write_json(path: str | Path, data: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)
    os.replace(tmp_path, path)


def init_wandb(wandb_module: Any, config: dict[str, Any], run_name: str) -> None:
    if config.get("wandb_key"):
        wandb_module.login(key=config["wandb_key"])
        wandb_module.init(
            project=config["wandb_project"],
            name=run_name,
            config=config,
        )
        return

    wandb_module.init(
        project=config["wandb_project"],
        name=run_name,
        config=config,
        mode=os.environ.get("WANDB_MODE", "disabled"),
    )


class NoOpWandb:
    def login(self, *args: Any, **kwargs: Any) -> None:
        return None

    def init(self, *args: Any, **kwargs: Any) -> None:
        return None

    def log(self, *args: Any, **kwargs: Any) -> None:
        return None

    def finish(self, *args: Any, **kwargs: Any) -> None:
        return None


def get_wandb() -> Any:
    try:
        import wandb

        return wandb
    except ModuleNotFoundError:
        return NoOpWandb()


class AsyncLLMClient:
    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: str,
        concurrency: int,
        timeout: float,
        max_retries: int,
        logger: logging.Logger,
    ) -> None:
        self.model = model
        self.client = AsyncOpenAI(
            base_url=base_url.rstrip("/"),
            api_key=api_key or "none",
            timeout=timeout,
            max_retries=0,
        )
        self.semaphore = asyncio.Semaphore(concurrency)
        self.max_retries = max_retries
        self.logger = logger

    async def generate(
        self,
        prompt: str,
        max_tokens: int,
        temperature: float,
        request_id: str = "",
    ) -> LLMResult:
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }

        async with self.semaphore:
            for attempt in range(1, self.max_retries + 2):
                try:
                    self.logger.debug(
                        "LLM request start id=%s attempt=%s max_tokens=%s temp=%s prompt_chars=%s",
                        request_id,
                        attempt,
                        max_tokens,
                        temperature,
                        len(prompt),
                    )
                    response = await self.client.chat.completions.create(**payload)
                    choice = response.choices[0]
                    text = choice.message.content or ""
                    finish_reason = choice.finish_reason or ""
                    self.logger.debug(
                        "LLM request done id=%s finish=%s response_chars=%s",
                        request_id,
                        finish_reason,
                        len(text),
                    )
                    return LLMResult(text=text, finish_reason=finish_reason)
                except Exception as exc:
                    if attempt > self.max_retries:
                        self.logger.exception("LLM request failed id=%s", request_id)
                        raise
                    wait = min(2 ** attempt, 30)
                    self.logger.warning(
                        "LLM request retry id=%s attempt=%s error=%s wait=%ss",
                        request_id,
                        attempt,
                        exc,
                        wait,
                    )
                    await asyncio.sleep(wait)
