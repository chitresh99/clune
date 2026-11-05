"""Gemini JSON calls with an on-disk response cache and rate-limit backoff.

Every response is stored under `cache_dir/{sha256}.json`, keyed on model,
prompts and generation config, so reruns of a stage cost nothing.
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from clune import config

log = logging.getLogger(__name__)

RETRY_CODES = {429, 500, 502, 503, 504}


class QuotaExhausted(RuntimeError):
    """The server asked us to wait longer than LLM_MAX_SERVER_WAIT_S (e.g. a daily
    quota). Callers stop making calls; cached work is kept and a rerun resumes."""


@dataclass
class LLMResult:
    data: dict[str, Any] | None  # parsed JSON, None if the reply was not valid JSON
    text: str
    cached: bool
    key: str


@dataclass
class CallStats:
    calls: int = 0
    cache_hits: int = 0
    retries: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0
    errors: list[str] = field(default_factory=list)


def cache_key(model: str, system: str, prompt: str, gen: dict[str, Any], schema: dict[str, Any]) -> str:
    blob = json.dumps(
        {"model": model, "system": system, "prompt": prompt, "gen": gen, "schema": schema},
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(blob.encode()).hexdigest()


def _retry_delay(err: Exception) -> float | None:
    """Server-suggested delay (google.rpc.RetryInfo "retryDelay": "12s"), if any."""
    m = re.search(r"retryDelay['\"]?\s*[:=]\s*['\"]?(\d+(?:\.\d+)?)s", str(err))
    return float(m.group(1)) if m else None


class GeminiJSON:
    def __init__(self, cache_dir: Path, model: str = config.GEMINI_MODEL) -> None:
        self.cache_dir = cache_dir
        self.model = model
        self.stats = CallStats()
        self._client: Any = None
        self._last_call = 0.0
        cache_dir.mkdir(parents=True, exist_ok=True)

    def _gen(self) -> dict[str, Any]:
        return {
            "temperature": config.GEMINI_TEMPERATURE,
            "thinking_level": config.GEMINI_THINKING_LEVEL,
        }

    def _get_client(self) -> Any:
        if self._client is None:
            from dotenv import load_dotenv
            from google import genai

            from clune.paths import REPO_ROOT

            load_dotenv(REPO_ROOT / ".env")
            self._client = genai.Client()  # reads GOOGLE_API_KEY
        return self._client

    def call(self, system: str, prompt: str, schema: dict[str, Any]) -> LLMResult:
        gen = self._gen()
        key = cache_key(self.model, system, prompt, gen, schema)
        path = self.cache_dir / f"{key}.json"
        if path.exists():
            rec = json.loads(path.read_text())
            self.stats.cache_hits += 1
            return LLMResult(_parse(rec["response_text"]), rec["response_text"], True, key)

        from google.genai import errors, types

        client = self._get_client()
        cfg = types.GenerateContentConfig(
            system_instruction=system,
            temperature=gen["temperature"],
            thinking_config=types.ThinkingConfig(thinking_level=gen["thinking_level"]),
            response_mime_type="application/json",
            response_json_schema=schema,
        )
        attempt = 0
        while True:
            wait = config.LLM_MIN_INTERVAL_S - (time.monotonic() - self._last_call)
            if wait > 0:
                time.sleep(wait)
            self._last_call = time.monotonic()
            try:
                resp = client.models.generate_content(model=self.model, contents=prompt, config=cfg)
                break
            except errors.APIError as e:
                if e.code not in RETRY_CODES or attempt >= config.LLM_MAX_RETRIES:
                    raise
                server = _retry_delay(e)
                if server is not None and server > config.LLM_MAX_SERVER_WAIT_S:
                    raise QuotaExhausted(
                        f"Gemini {e.code}: server asks to retry in {server:.0f}s "
                        f"(> {config.LLM_MAX_SERVER_WAIT_S:.0f}s); quota likely exhausted"
                    ) from e
                delay = server or min(
                    config.LLM_BACKOFF_MAX_S, config.LLM_BACKOFF_BASE_S * 2**attempt
                )
                delay += random.uniform(0, 1)
                attempt += 1
                self.stats.retries += 1
                log.warning("Gemini %s, retry %d in %.1fs", e.code, attempt, delay)
                time.sleep(delay)

        text = resp.text or ""
        usage = resp.usage_metadata
        u = {
            "input": getattr(usage, "prompt_token_count", None) or 0,
            "output": getattr(usage, "candidates_token_count", None) or 0,
            "thinking": getattr(usage, "thoughts_token_count", None) or 0,
        }
        self.stats.calls += 1
        self.stats.input_tokens += u["input"]
        self.stats.output_tokens += u["output"]
        self.stats.thinking_tokens += u["thinking"]
        rec = {
            "key": key,
            "model": self.model,
            "gen": gen,
            "system": system,
            "prompt": prompt,
            "schema": schema,
            "response_text": text,
            "usage": u,
            "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(rec, ensure_ascii=False, indent=1))
        tmp.replace(path)
        return LLMResult(_parse(text), text, False, key)


def _parse(text: str) -> dict[str, Any] | None:
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None
