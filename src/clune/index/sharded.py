"""Shards and scatter-gather search across them."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ..config import Config
from .bm25 import BM25Shard
from .vector import VectorShard


class Shard:
    def __init__(self, shard_id: int, cfg: Config) -> None:
        self.shard_id = shard_id
        self.vectors = VectorShard(cfg.dim, cfg.index_factory, cfg.nprobe, cfg.train_size)
        self.bm25 = BM25Shard(cfg.bm25_k1, cfg.bm25_b)


class ShardedIndex:
    """
    Scatter-gather over N shards.

    Each shard returns its local top-k; the coordinator merges them. Because every
    shard is asked for k, the global top-k is exact with respect to what each shard
    can find. In a real cluster each Shard is a process/machine, the thread pool is
    an RPC fan-out, and each shard has R replicas for throughput and availability.
    """

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.shards = [Shard(i, cfg) for i in range(cfg.n_shards)]
        self.pool = ThreadPoolExecutor(max_workers=max(2, cfg.n_shards * 2), thread_name_prefix="shard")

    def dense_search(self, q_vec: np.ndarray, k: int) -> list[tuple[int, float]]:
        futures = [self.pool.submit(s.vectors.search, q_vec, k) for s in self.shards]
        merged = [hit for f in futures for hit in f.result()]
        return sorted(merged, key=lambda x: -x[1])[:k]

    def sparse_search(self, query: str, k: int) -> list[tuple[int, float]]:
        # BM25 scores are comparable across shards only if idf statistics are
        # global. With hash routing, shards are statistically similar so local idf
        # is close; Elasticsearch offers dfs_query_then_fetch for the exact version.
        futures = [self.pool.submit(s.bm25.search, query, k) for s in self.shards]
        merged = [hit for f in futures for hit in f.result()]
        return sorted(merged, key=lambda x: -x[1])[:k]
