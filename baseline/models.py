"""One chat call to the Swiss AI endpoint. Nothing else."""
import base64
import os
import random
import re
import threading
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

ENV_FILE = Path(__file__).resolve().parent.parent / ".env"
RETRY_WAIT_S = 10
MAX_ATTEMPTS = 30  # 429s are transient; many parallel workers share one per-minute limit
JITTER_S = 8  # spread retries so parallel workers do not hit the limit together
TIMEOUT_S = 2700  # read timeout: a 16000-token answer at ~7 tokens/s (qwen3.5) takes about 40 min
CONNECT_TIMEOUT_S = 30  # a connection that does not open in 30 s is dead; retry it
SERVER_ERROR_ATTEMPTS = 3  # HTTP 5xx is often a busy or restarting server; try 3 times in all
SERVER_ERROR_WAIT_S = 30
JPEG_QUALITY = 85  # for the HTTP 413 fallback: 11 exam pages fit in about 3.4 MB of base64

# One cool-down for every thread of this process: after a 429 or a 5xx, nobody sends until it ends,
# so parallel workers slow down together instead of hammering a struggling endpoint.
_cooldown_lock = threading.Lock()
_cooldown_until = 0.0

MODELS = {
    "gemma4": "CSCS-Inference/google/gemma-4-31B-it",
    "qwen3.8": "SwissAI-Research/Qwen/Qwen3.8-27B",
    "qwen3.8fp8": "CSCS-Inference/Qwen/Qwen3.8-27B-FP8",  # answers while the copy above times out (7 Nov 2026)
    "qwen3.5": "RCP-AIaaS/Qwen/Qwen3.5-397B-A17B",
    "deepseek": "RCP-AIaaS/deepseek-ai/DeepSeek-V4.1-Flash-1017",
    "mistral": "RCP-AIaaS/mistralai/Mistral-Small-3.2-24B-Instruct-2506",
    "kimi": "CSCS-Inference/moonshotai/Kimi-K2.7-Code",
    "apertus70b": "CSCS-Inference/swiss-ai/Apertus-v1.5-70B",
    "apertus8b": "CSCS-Inference/swiss-ai/Apertus-v1.5-8B",
    "qwen3.6": "RCP-AIaaS/Qwen/Qwen3.6-35B-A3B",
    "glm5.3flash": "RCP-AIaaS/zai-org/GLM-5.3-Flash",
}

# Extra request fields per short name. Thinking models spend the whole token budget on
# reasoning and return no answer, so thinking is switched off where the server allows it.
OPTIONS = {
    "qwen3.5": {"chat_template_kwargs": {"enable_thinking": False}},
    "qwen3.6": {"chat_template_kwargs": {"enable_thinking": False}},
    "qwen3.8": {"chat_template_kwargs": {"enable_thinking": False}, "max_tokens": 16000},
    "qwen3.8fp8": {"chat_template_kwargs": {"enable_thinking": False}, "max_tokens": 16000},
    "deepseek": {"chat_template_kwargs": {"thinking": False}},
    # Since Nov 2026 the server ignores enable_thinking for GLM: it thinks until the token cap or
    # the gateway's ~8 min limit (HTTP 502). Low effort keeps the thinking short (12 tokens on a real task).
    "glm5.3flash": {"reasoning_effort": "low", "max_tokens": 24000},
    # Kimi is left out of the baseline (13 Nov 2026), see MODELS.md. It always thinks and no switch
    # stops it; on exam tasks the thinking fills all 8000 tokens and the answer is empty (207 of 213
    # calls failed). 12000+ tokens gives HTTP 500. Kept here so the failure can be reproduced.
    "kimi": {"max_tokens": 8000},
}


def load_env() -> tuple[str, str]:
    """Read the Swiss AI base URL and API key from .env. Fail if either is missing."""
    load_dotenv(ENV_FILE)
    base_url = os.environ.get("SWISSAI_BASE_URL", "").rstrip("/")
    api_key = os.environ.get("SWISSAI_API_KEY", "")
    if not api_key or not base_url:
        raise RuntimeError("SWISSAI_API_KEY and SWISSAI_BASE_URL must be set in .env")
    return base_url, api_key


def retry_wait(error_text: str) -> int:
    """Seconds to wait after a 429: the server's 'Retry after N seconds' hint plus a margin."""
    m = re.search(r"[Rr]etry after (\d+) seconds", error_text)
    return int(m.group(1)) + 2 if m else RETRY_WAIT_S


def start_cooldown(seconds: float) -> None:
    """Every thread waits `seconds` from now before its next request. 0 ends the cool-down."""
    global _cooldown_until
    with _cooldown_lock:
        _cooldown_until = time.monotonic() + seconds if seconds > 0 else 0.0


def wait_for_cooldown() -> None:
    """Sleep until the shared cool-down has ended."""
    with _cooldown_lock:
        remaining = _cooldown_until - time.monotonic()
    if remaining > 0:
        time.sleep(round(remaining, 1))


def image_part(path: Path) -> dict:
    """Encode one PNG as a base64 image part for the chat request."""
    data = base64.b64encode(Path(path).read_bytes()).decode()
    return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}}


def jpeg_part(path: Path) -> dict:
    """Encode one PNG as a base64 JPEG part at full resolution. About 30 % smaller than the PNG."""
    import pymupdf  # only needed for the 413 fallback
    data = base64.b64encode(pymupdf.Pixmap(str(path)).tobytes("jpeg", jpg_quality=JPEG_QUALITY)).decode()
    return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}}


def chat(model_id: str, text: str, image_paths: list[Path],
         temperature: float = 0.2, max_tokens: int = 4000, extra: dict | None = None) -> dict:
    """Send one text-plus-images message and return the reply text, finish reason, tokens and seconds.

    Retries on HTTP 429 and on connection errors, and up to SERVER_ERROR_ATTEMPTS times in all on
    HTTP 5xx; 429 and 5xx start a cool-down that every thread respects. On HTTP 413 (the request is
    over the server's size limit, about 4 MiB) it sends the images again once as JPEG; "image_format"
    in the result says which format the reply is for. Raises on any other failure, for example HTTP 400.
    """
    base_url, api_key = load_env()
    body = {
        "model": model_id, "temperature": temperature, "max_tokens": max_tokens,
        "messages": [{"role": "user", "content":
                      [{"type": "text", "text": text}] + [image_part(p) for p in image_paths]}],
        **(extra or {}),
    }
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    start = time.monotonic()
    resp = post_with_retries(f"{base_url}/chat/completions", headers, body)
    image_format = "png"
    if resp.status_code == 413 and image_paths:
        body["messages"][0]["content"] = [{"type": "text", "text": text}] + [jpeg_part(p) for p in image_paths]
        resp = post_with_retries(f"{base_url}/chat/completions", headers, body)
        image_format = "jpeg"
    if resp.status_code != 200:
        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:500]}")
    payload = resp.json()
    choices = payload.get("choices") or []
    if not choices:
        raise RuntimeError(f"no choices: {str(payload)[:500]}")
    usage = payload.get("usage", {})
    return {
        "text": choices[0]["message"].get("content") or "",
        "finish_reason": choices[0].get("finish_reason"),
        "tokens_in": usage.get("prompt_tokens"),
        "tokens_out": usage.get("completion_tokens"),
        "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
        "duration_s": round(time.monotonic() - start, 1),
        "image_format": image_format if image_paths else None,
    }


def post_with_retries(url: str, headers: dict, body: dict) -> requests.Response:
    """POST the body. Retry on HTTP 429, connection errors and (a few times) HTTP 5xx; return any other response."""
    server_errors = 0
    for attempt in range(1, MAX_ATTEMPTS + 1):
        wait_for_cooldown()
        try:
            resp = requests.post(url, headers=headers, json=body,
                                 timeout=(CONNECT_TIMEOUT_S, TIMEOUT_S))
        except (requests.ConnectionError, requests.exceptions.ConnectTimeout):
            # Network blips (DNS, refused or dead connections) are transient like 429s.
            if attempt == MAX_ATTEMPTS:
                raise
            time.sleep(RETRY_WAIT_S + random.uniform(0, JITTER_S))
            continue
        if resp.status_code == 429 and attempt < MAX_ATTEMPTS:
            start_cooldown(retry_wait(resp.text) + random.uniform(0, JITTER_S))
            continue
        if resp.status_code >= 500:
            server_errors += 1
            if server_errors < SERVER_ERROR_ATTEMPTS and attempt < MAX_ATTEMPTS:
                start_cooldown(SERVER_ERROR_WAIT_S + random.uniform(0, JITTER_S))
                continue
        break
    return resp
