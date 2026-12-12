"""Tokenizer, deterministic hashing for ids and shard routing, stage timer."""

from __future__ import annotations

import hashlib
import re
import time


_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOP = frozenset(
    "a an and are as at be by for from has have in is it its of on or that the this to was were will with".split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens, stopwords removed. Shared by BM25 and the hashing embedder."""
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOP]


def stable_hash64(s: str) -> int:
    """Deterministic 63-bit hash. Python's hash() is salted per process, so never use it for ids."""
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "big") & ((1 << 63) - 1)


def chunk_id_for(doc_id: str, ordinal: int) -> int:
    """Chunk ids are derived, not allocated: re-ingesting the same doc yields the same ids (idempotent)."""
    return stable_hash64(f"{doc_id}\x00{ordinal}")


def shard_for(doc_id: str, n_shards: int) -> int:
    """Route by doc_id so every chunk of a document lives on one shard. Updates and deletes stay local."""
    return stable_hash64(doc_id) % n_shards


class Timer:
    def __init__(self) -> None:
        self.stages: dict[str, float] = {}

    def stage(self, name: str):
        timer = self

        class _Ctx:
            def __enter__(self):
                self.t0 = time.perf_counter()

            def __exit__(self, *exc):
                timer.stages[name] = (time.perf_counter() - self.t0) * 1000.0

        return _Ctx()
