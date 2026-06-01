import argparse
import json
import os
import sys
from typing import Dict, Iterable, List, Tuple

import requests

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None


VN_URL = "https://mkp-api.fptcloud.com/v1/chat/completions"
JP_URL = "https://mkp-api.fptcloud.jp/v1/chat/completions"
DEFAULT_MODEL = "GLM-4.7"


def load_env_file(path: str) -> None:
    if load_dotenv is not None:
        load_dotenv(path)
        return

    if not os.path.exists(path):
        return

    with open(path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            name, value = line.split("=", 1)
            value = value.strip().strip('"').strip("'")
            os.environ.setdefault(name.strip(), value)


def mask_secret(value: str) -> str:
    if not value:
        return "<empty>"
    if len(value) <= 10:
        return value[:2] + "***"
    return f"{value[:6]}...{value[-4:]} (len={len(value)})"


def endpoint_for_env_name(name: str) -> str:
    upper_name = name.upper()
    if upper_name == "FPT_API_KEY_JP3":
        return VN_URL
    if "JP" in upper_name or upper_name == "FPT_API_KEY2":
        return JP_URL
    return VN_URL


def iter_fpt_keys(selected_names: Iterable[str]) -> List[Tuple[str, str, str]]:
    selected = {name.upper() for name in selected_names}
    keys: List[Tuple[str, str, str]] = []

    for name, value in sorted(os.environ.items()):
        if not name.startswith("FPT_API_KEY"):
            continue
        if selected and name.upper() not in selected:
            continue
        if not value.strip():
            continue
        keys.append((name, value.strip(), endpoint_for_env_name(name)))

    return keys


def parse_sse_response(response: requests.Response) -> Tuple[bool, str]:
    text_parts: List[str] = []
    for line in response.iter_lines(decode_unicode=True):
        if not line:
            continue
        if not line.startswith("data: "):
            continue

        chunk = line[6:].strip()
        if chunk == "[DONE]":
            break

        try:
            payload = json.loads(chunk)
        except json.JSONDecodeError:
            continue

        choices = payload.get("choices") or []
        if not choices:
            continue
        delta = choices[0].get("delta") or {}
        content = delta.get("content")
        if content:
            text_parts.append(str(content))

    return bool(text_parts), "".join(text_parts)


def short_body(response: requests.Response) -> str:
    content_type = response.headers.get("content-type", "")
    body = response.text.strip()
    if "application/json" in content_type:
        try:
            body = json.dumps(response.json(), ensure_ascii=False)
        except ValueError:
            pass
    return body[:800] if body else "<empty body>"


def test_one_api(
    name: str,
    api_key: str,
    api_url: str,
    model: str,
    prompt: str,
    timeout: int,
    stream: bool,
) -> Dict[str, str]:
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": 64,
        "top_p": 0.95,
        "stream": stream,
    }

    try:
        response = requests.post(
            api_url,
            headers=headers,
            json=payload,
            stream=stream,
            timeout=timeout,
        )
    except requests.RequestException as exc:
        return {
            "name": name,
            "ok": "NO",
            "status": "request_exception",
            "detail": str(exc),
        }

    if response.status_code != 200:
        return {
            "name": name,
            "ok": "NO",
            "status": str(response.status_code),
            "detail": short_body(response),
        }

    if stream:
        has_text, answer = parse_sse_response(response)
    else:
        try:
            payload = response.json()
            answer = (
                payload.get("choices", [{}])[0]
                .get("message", {})
                .get("content", "")
            )
            has_text = bool(answer)
        except ValueError:
            answer = response.text[:800]
            has_text = bool(answer.strip())

    return {
        "name": name,
        "ok": "YES" if has_text else "NO",
        "status": "200",
        "detail": answer[:800] if answer else "HTTP 200 but no content parsed",
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Test each FPT API key in .env with the same chat completions endpoint used by dpo_sft_pipeline.py."
    )
    parser.add_argument("--env", default=".env", help="Path to .env file")
    parser.add_argument("--key", action="append", default=[], help="Only test this env var name. Can be repeated.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Model name to test")
    parser.add_argument("--timeout", type=int, default=60, help="Request timeout in seconds")
    parser.add_argument("--no-stream", action="store_true", help="Use non-streaming response")
    parser.add_argument("--list", action="store_true", help="List detected keys and endpoints without calling the API")
    parser.add_argument(
        "--prompt",
        default="Reply with exactly: API_OK",
        help="Tiny prompt used for the test request",
    )
    args = parser.parse_args()

    load_env_file(args.env)
    keys = iter_fpt_keys(args.key)

    if not keys:
        selected = ", ".join(args.key) if args.key else "FPT_API_KEY*"
        print(f"No non-empty {selected} variables found in {args.env}")
        return 1

    if args.list:
        print(f"Found {len(keys)} API key(s) in {args.env}")
        for name, api_key, api_url in keys:
            print(f"{name}: {mask_secret(api_key)} -> {api_url}")
        return 0

    print(f"Testing {len(keys)} API key(s) from {args.env}")
    print(f"Model: {args.model}")
    print(f"Mode: {'non-stream' if args.no_stream else 'stream'}")
    print()

    failures = 0
    for name, api_key, api_url in keys:
        print("=" * 80)
        print(f"{name}")
        print(f"Key: {mask_secret(api_key)}")
        print(f"URL: {api_url}")

        result = test_one_api(
            name=name,
            api_key=api_key,
            api_url=api_url,
            model=args.model,
            prompt=args.prompt,
            timeout=args.timeout,
            stream=not args.no_stream,
        )

        print(f"OK: {result['ok']}")
        print(f"Status: {result['status']}")
        print(f"Detail: {result['detail']}")
        if result["ok"] != "YES":
            failures += 1

    print("=" * 80)
    print(f"Passed: {len(keys) - failures}/{len(keys)}")
    return 0 if failures == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
