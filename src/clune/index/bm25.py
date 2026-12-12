"""In-memory inverted index with Okapi BM25 scoring for one shard."""

from __future__ import annotations

import math
import threading
from collections import Counter, defaultdict
from typing import Iterable

from ..utils import tokenize


class BM25Shard:
    """
    In-memory inverted index with Okapi BM25 scoring (Lucene's idf variant,
    which is never negative).

        idf(t)   = ln(1 + (N - df + 0.5) / (df + 0.5))
        score    = sum_t idf(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len / avg_len))

    Why keep BM25 next to dense vectors: dense retrieval is weak on exact strings
    (error codes, part numbers, rare names) that BM25 nails. At 100M docs this
    role is played by Elasticsearch / OpenSearch / Tantivy, not a Python dict.
    """

    def __init__(self, k1: float, b: float) -> None:
        self.k1, self.b = k1, b
        self.postings: dict[str, dict[int, int]] = defaultdict(dict)  # term -> {chunk_id: tf}
        self.doc_len: dict[int, int] = {}
        self.total_len = 0
        self.lock = threading.RLock()

    def add(self, chunk_id: int, text: str) -> None:
        toks = tokenize(text)
        with self.lock:
            if chunk_id in self.doc_len:
                self.remove([chunk_id])
            for t, tf in Counter(toks).items():
                self.postings[t][chunk_id] = tf
            self.doc_len[chunk_id] = len(toks)
            self.total_len += len(toks)

    def remove(self, chunk_ids: Iterable[int]) -> None:
        # O(vocab) per call. Fine for a teaching index; real engines use segment
        # merges with tombstones so deletes are O(1) and cleaned up in the background.
        ids = set(chunk_ids)
        with self.lock:
            ids &= self.doc_len.keys()
            if not ids:
                return
            for posting in self.postings.values():
                for cid in ids & posting.keys():
                    del posting[cid]
            for cid in ids:
                self.total_len -= self.doc_len.pop(cid)

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        q_terms = set(tokenize(query))
        with self.lock:
            n = len(self.doc_len)
            if n == 0 or not q_terms:
                return []
            avg = self.total_len / n
            scores: dict[int, float] = defaultdict(float)
            for t in q_terms:
                posting = self.postings.get(t)
                if not posting:
                    continue
                df = len(posting)
                idf = math.log(1.0 + (n - df + 0.5) / (df + 0.5))
                for cid, tf in posting.items():
                    norm = self.k1 * (1.0 - self.b + self.b * self.doc_len[cid] / avg)
                    scores[cid] += idf * tf * (self.k1 + 1.0) / (tf + norm)
        top = sorted(scores.items(), key=lambda x: -x[1])[:k]
        return [(int(c), float(s)) for c, s in top]

    def __len__(self) -> int:
        return len(self.doc_len)
