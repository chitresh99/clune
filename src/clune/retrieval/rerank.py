"""Second-stage rerankers."""

from __future__ import annotations

from typing import Protocol

DEFAULT_CE_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class Reranker(Protocol):
    name: str

    def rerank(self, query: str, candidates: list[dict]) -> list[dict]: ...


class IdentityReranker:
    """Keeps fused order. Default when no cross-encoder is installed."""

    name = "identity"

    def rerank(self, query: str, candidates: list[dict]) -> list[dict]:
        return candidates


class CrossEncoderReranker:
    """
    Second-stage precision. A cross-encoder reads (query, passage) jointly, so it is
    far more accurate than a bi-encoder but costs one forward pass per pair. That
    is why it only sees the top k_rerank fused candidates, never the corpus.
    """

    def __init__(self, model_name: str = DEFAULT_CE_MODEL) -> None:
        from sentence_transformers import CrossEncoder  # type: ignore

        self.model = CrossEncoder(model_name)
        self.name = f"ce:{model_name}"

    def rerank(self, query: str, candidates: list[dict]) -> list[dict]:
        if not candidates:
            return candidates
        scores = self.model.predict([(query, c["text"]) for c in candidates])
        for c, s in zip(candidates, scores):
            c["rerank_score"] = float(s)
        return sorted(candidates, key=lambda c: -c["rerank_score"])


def make_reranker(enabled: bool, model_name: str = DEFAULT_CE_MODEL) -> Reranker:
    """IdentityReranker unless enabled; a clear error if sentence-transformers is missing."""
    if not enabled:
        return IdentityReranker()
    try:
        return CrossEncoderReranker(model_name)
    except ImportError as e:
        raise SystemExit("--rerank needs sentence-transformers: run `uv sync --extra models`") from e
