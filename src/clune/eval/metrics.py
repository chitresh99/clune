"""Retrieval metrics: recall@k and MRR."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Sequence

import numpy as np

if TYPE_CHECKING:
    from ..pipeline import RAG


def evaluate(rag: RAG, queries: list[tuple[str, str]], ks: Sequence[int] = (1, 3, 5)) -> dict:
    """recall@k: fraction of queries whose relevant doc appears in the top k. MRR: mean of 1/rank."""
    hits = {k: 0 for k in ks}
    rr_total = 0.0
    lat = []
    for q, gold in queries:
        t0 = time.perf_counter()
        cands, _ = rag.retrieve(q)
        lat.append((time.perf_counter() - t0) * 1000)
        docs = []
        for c in cands:
            if c["doc_id"] not in docs:
                docs.append(c["doc_id"])
        rank = docs.index(gold) + 1 if gold in docs else None
        for k in ks:
            hits[k] += int(rank is not None and rank <= k)
        rr_total += 1.0 / rank if rank else 0.0
    n = len(queries)
    return {
        **{f"recall@{k}": round(hits[k] / n, 3) for k in ks},
        "mrr": round(rr_total / n, 3),
        "p50_retrieve_ms": round(float(np.percentile(lat, 50)), 3),
        "n_queries": n,
    }
