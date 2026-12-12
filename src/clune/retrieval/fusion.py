"""Reciprocal Rank Fusion of dense and sparse rankings."""

from __future__ import annotations

from collections import defaultdict
from typing import Sequence


def reciprocal_rank_fusion(rankings: Sequence[Sequence[int]], k: int = 60) -> list[tuple[int, float]]:
    """
    RRF(d) = sum over rankings r of 1 / (k + rank_r(d)), rank starting at 1.

    Uses ranks only, never raw scores, because cosine similarity and BM25 live on
    different, uncalibrated scales. k=60 is the value from Cormack, Clarke and
    Buettcher (SIGIR 2009); it damps the influence of any single list's top hit.
    """
    scores: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] += 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: -x[1])
