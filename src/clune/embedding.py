"""Chunk text -> unit-norm vectors. Hashing fallback and sentence-transformers."""

from __future__ import annotations

import math
from collections import Counter
from typing import Protocol, Sequence

import numpy as np

from .config import Config
from .utils import stable_hash64, tokenize


class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Return float32 array of shape (len(texts), dim), each row L2-normalised."""
        ...


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(norms, 1e-12)).astype(np.float32)


class HashingEmbedder:
    """
    Dependency-free embedder: signed feature hashing of unigrams + bigrams.

    It is lexical, not semantic, so it will not match "car" to "automobile".
    It exists so the whole pipeline runs offline and deterministically.
    Swap in SentenceTransformerEmbedder for real semantic retrieval.
    """

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim
        self.name = f"hashing-v1-{dim}"

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            toks = tokenize(text)
            feats = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
            for f, c in Counter(feats).items():
                h = stable_hash64(f)
                sign = 1.0 if (h >> 62) & 1 else -1.0
                out[row, h % self.dim] += sign * (1.0 + math.log(c))  # sublinear tf
        return _l2_normalize(out)


class SentenceTransformerEmbedder:
    """Real bi-encoder. Same model must embed documents and queries."""

    def __init__(self, model_name: str) -> None:
        from sentence_transformers import SentenceTransformer  # type: ignore

        self.model = SentenceTransformer(model_name)
        # renamed to get_embedding_dimension in newer sentence-transformers; support both
        get_dim = getattr(self.model, "get_embedding_dimension", None) or self.model.get_sentence_embedding_dimension
        self.dim = int(get_dim())
        self.name = f"st:{model_name}"

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        v = self.model.encode(list(texts), batch_size=64, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(v, dtype=np.float32)


def make_embedder(cfg: Config) -> Embedder:
    if cfg.embedder == "hashing":
        return HashingEmbedder(cfg.dim)
    emb = SentenceTransformerEmbedder(cfg.embedder)
    cfg.dim = emb.dim
    return emb