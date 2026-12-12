"""Answer generation: an LLM via OpenRouter, or an extractive fallback with no API key."""

from __future__ import annotations

import logging
import os
from typing import Protocol

from .chunking import _SENT_SPLIT
from .config import Config
from .utils import tokenize

log = logging.getLogger(__name__)


class Generator(Protocol):
    name: str

    def generate(self, question: str, context: list[dict], prompt: str) -> str: ...


class OpenRouterGenerator:
    """
    LLM answers through OpenRouter, using the OpenAI SDK pointed at OpenRouter's
    OpenAI-compatible endpoint. Any model on OpenRouter works; set CLUNE_LLM_MODEL.

    Reasoning models spend part of max_tokens on hidden reasoning before the
    visible answer, so the budget needs headroom (default 2000). If the budget
    runs out mid-reasoning, `content` comes back empty; we report that instead of
    returning a blank answer. reasoning_details only needs passing back in
    multi-turn chats; each RAG query here is a single turn, so it is not kept.
    """

    BASE_URL = "https://openrouter.ai/api/v1"

    def __init__(self, model: str, max_tokens: int, reasoning_effort: str | None, api_key: str) -> None:
        from openai import OpenAI  # type: ignore

        self.client = OpenAI(base_url=self.BASE_URL, api_key=api_key)
        self.model, self.max_tokens, self.reasoning_effort = model, max_tokens, reasoning_effort
        self.name = f"openrouter:{model}"

    def generate(self, question: str, context: list[dict], prompt: str) -> str:
        extra = {"reasoning": {"effort": self.reasoning_effort}} if self.reasoning_effort else None
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=self.max_tokens,
            temperature=0.0,  # grounded QA wants determinism, not creativity
            extra_body=extra,
        )
        reply = response.choices[0].message
        if not reply.content:
            finish = response.choices[0].finish_reason
            return f"[no answer text returned (finish_reason={finish}); raise max_answer_tokens or lower reasoning effort]"
        return reply.content


class ExtractiveGenerator:
    """
    No-LLM fallback: returns the context sentences with the most query-term overlap,
    each with its citation. Lets you test retrieval end to end without an API key.
    """

    name = "extractive-fallback"

    def generate(self, question: str, context: list[dict], prompt: str) -> str:
        q = set(tokenize(question))
        scored = []
        for c in context:
            for sent in _SENT_SPLIT.split(c["text"]):
                overlap = len(q & set(tokenize(sent)))
                if overlap:
                    scored.append((overlap, -c["cite"], sent.strip(), c["cite"]))
        if not scored:
            return "I do not know based on the indexed sources."
        scored.sort(reverse=True)
        return " ".join(f"{s} [{cite}]" for _, _, s, cite in scored[:3])


def make_generator(cfg: Config) -> Generator:
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if api_key:
        model = os.environ.get("CLUNE_LLM_MODEL", cfg.llm_model)  # env wins over saved config
        try:
            return OpenRouterGenerator(model, cfg.max_answer_tokens, cfg.reasoning_effort or None, api_key)
        except ImportError:
            log.warning("OPENROUTER_API_KEY set but `openai` is not installed (uv sync --extra llm); using extractive fallback")
    return ExtractiveGenerator()
