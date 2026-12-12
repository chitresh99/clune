"""The RAG pipeline: ingest(), delete(), retrieve(), query(), save and reload."""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from ._faiss import HAS_FAISS
from .chunking import chunk_document
from .config import Config
from .embedding import Embedder, make_embedder
from .generation import Generator, make_generator
from .index.sharded import ShardedIndex
from .index.vector import VectorShard
from .retrieval.context import assemble_context, build_prompt
from .retrieval.fusion import reciprocal_rank_fusion
from .retrieval.rerank import IdentityReranker, Reranker
from .store import DocStore
from .types import Chunk, Document
from .utils import Timer, shard_for


@dataclass
class QueryResult:
    question: str
    answer: str
    sources: list[dict]
    timings_ms: dict[str, float]
    debug: dict


class RAG:
    def __init__(
        self,
        data_dir: str | Path,
        cfg: Config | None = None,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        generator: Generator | None = None,
    ) -> None:
        self.dir = Path(data_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        cfg_path = self.dir / "config.json"
        if cfg is None and cfg_path.exists():
            cfg = Config(**json.loads(cfg_path.read_text()))
        self.cfg = cfg or Config()
        self.embedder = embedder or make_embedder(self.cfg)
        self.reranker = reranker or IdentityReranker()
        self.generator = generator or make_generator(self.cfg)
        self.store = DocStore(self.dir / "store.sqlite")
        self._check_embedder_version()
        self.index = ShardedIndex(self.cfg)
        self._load_or_rebuild()

    # safety: never mix vectors from two embedding models 
    def _check_embedder_version(self) -> None:
        stored = self.store.get_meta("embedder")
        if stored is None:
            self.store.set_meta("embedder", self.embedder.name)
        elif stored != self.embedder.name:
            raise RuntimeError(
                f"index was built with embedder {stored!r} but {self.embedder.name!r} is loaded. "
                "Vectors from different models are not comparable: re-embed into a new index "
                "(blue/green) instead of mixing."
            )

    # persistence 
    def save(self) -> None:
        (self.dir / "config.json").write_text(self.cfg.to_json())
        for s in self.index.shards:
            s.vectors.save(self.dir / f"shard{s.shard_id}.faiss")

    def _load_or_rebuild(self) -> None:
        flags = [s.vectors.load(self.dir / f"shard{s.shard_id}.faiss") for s in self.index.shards]
        loaded_vectors = all(flags)
        if not loaded_vectors:  # partial files: start every shard clean, never double-insert
            cfg = self.cfg
            for s in self.index.shards:
                s.vectors = VectorShard(cfg.dim, cfg.index_factory, cfg.nprobe, cfg.train_size)
        # BM25 is always rebuilt from the store on startup (cheap here, and it
        # proves the store-is-source-of-truth rule). Vectors are rebuilt only if
        # their files are missing, because re-embedding is the expensive part.
        for batch in self.store.iter_chunks():
            for chunk_id, _doc, _ord, shard, text in batch:
                self.index.shards[shard].bm25.add(chunk_id, text)
            if not loaded_vectors:
                by_shard: dict[int, list[tuple[int, str]]] = defaultdict(list)
                for chunk_id, _doc, _ord, shard, text in batch:
                    by_shard[shard].append((chunk_id, text))
                for shard, items in by_shard.items():
                    vecs = self.embedder.embed([t for _, t in items])
                    self.index.shards[shard].vectors.add(np.array([i for i, _ in items]), vecs)

    # ingestion
    def ingest(self, docs: Iterable[Document]) -> dict[str, int]:
        """
        Idempotent upsert. For each document:
          1. hash content; skip if unchanged (re-running a crawl costs nothing)
          2. chunk
          3. embed in batches
          4. write store (one transaction), then indexes
          5. remove the old version's chunk ids from the indexes
        """
        stats = Counter()
        batch_chunks: list[tuple[int, Chunk]] = []

        def flush_batch() -> None:
            if not batch_chunks:
                return
            vecs = self._embed_batched([c.text for _, c in batch_chunks])
            by_shard: dict[int, list[int]] = defaultdict(list)
            for row, (shard, c) in enumerate(batch_chunks):
                by_shard[shard].append(row)
                self.index.shards[shard].bm25.add(c.chunk_id, c.text)
            for shard, rows in by_shard.items():
                ids = np.array([batch_chunks[r][1].chunk_id for r in rows], dtype=np.int64)
                self.index.shards[shard].vectors.add(ids, vecs[rows])
            stats["chunks"] += len(batch_chunks)
            batch_chunks.clear()

        for doc in docs:
            chash = hashlib.sha256(doc.text.encode()).hexdigest()
            if self.store.content_hash(doc.doc_id) == chash:
                stats["skipped_unchanged"] += 1
                continue
            shard = shard_for(doc.doc_id, self.cfg.n_shards)
            old_ids = self.store.chunk_ids_for(doc.doc_id)
            if old_ids:
                self.index.shards[shard].vectors.remove(old_ids)
                self.index.shards[shard].bm25.remove(old_ids)
                stats["updated"] += 1
            else:
                stats["inserted"] += 1
            chunks = chunk_document(doc, self.cfg.chunk_tokens, self.cfg.chunk_overlap)
            self.store.upsert(doc, chash, chunks, shard)
            batch_chunks.extend((shard, c) for c in chunks)
            if len(batch_chunks) >= self.cfg.embed_batch * 8:
                flush_batch()
        flush_batch()
        return dict(stats)

    def delete(self, doc_id: str) -> None:
        shard = shard_for(doc_id, self.cfg.n_shards)
        ids = self.store.chunk_ids_for(doc_id)
        self.index.shards[shard].vectors.remove(ids)
        self.index.shards[shard].bm25.remove(ids)
        self.store.delete(doc_id)

    def _embed_batched(self, texts: list[str]) -> np.ndarray:
        out = [self.embedder.embed(texts[i : i + self.cfg.embed_batch]) for i in range(0, len(texts), self.cfg.embed_batch)]
        return np.vstack(out) if out else np.empty((0, self.cfg.dim), dtype=np.float32)

    # retrieval
    def retrieve(self, question: str, filters: dict | None = None, timer: Timer | None = None) -> tuple[list[dict], dict]:
        cfg = self.cfg
        timer = timer or Timer()
        with timer.stage("embed_query"):
            q_vec = self.embedder.embed([question])[0]
        with timer.stage("dense_search"):
            dense = self.index.dense_search(q_vec, cfg.k_dense)
        with timer.stage("sparse_search"):
            sparse = self.index.sparse_search(question, cfg.k_sparse)
        with timer.stage("fusion"):
            fused = reciprocal_rank_fusion([[i for i, _ in dense], [i for i, _ in sparse]], k=cfg.rrf_k)
        with timer.stage("hydrate"):
            # over-fetch when filtering, because post-filtering throws candidates away
            take = cfg.k_rerank * (4 if filters else 1)
            ids = [cid for cid, _ in fused[:take]]
            rows = self.store.fetch_chunks(ids)
            dense_rank = {cid: r for r, (cid, _) in enumerate(dense, 1)}
            sparse_rank = {cid: r for r, (cid, _) in enumerate(sparse, 1)}
            cands = []
            for cid, score in fused[:take]:
                row = rows.get(cid)
                if row is None:  # deleted between index read and store read
                    continue
                if filters and any(row["metadata"].get(k) != v for k, v in filters.items()):
                    continue
                row.update(rrf=score, dense_rank=dense_rank.get(cid), sparse_rank=sparse_rank.get(cid))
                cands.append(row)
            cands = cands[: cfg.k_rerank]
        with timer.stage("rerank"):
            cands = self.reranker.rerank(question, cands)
        debug = {"n_dense": len(dense), "n_sparse": len(sparse), "n_fused": len(fused), "reranker": self.reranker.name}
        return cands, debug

    def query(self, question: str, filters: dict | None = None) -> QueryResult:
        timer = Timer()
        t0 = time.perf_counter()
        cands, debug = self.retrieve(question, filters, timer)
        with timer.stage("assemble"):
            context = assemble_context(cands, self.cfg)
            prompt = build_prompt(question, context)
        with timer.stage("generate"):
            answer = self.generator.generate(question, context, prompt) if context else "I do not know based on the indexed sources."
        timer.stages["total"] = (time.perf_counter() - t0) * 1000.0
        debug["generator"] = self.generator.name
        sources = [
            {k: c.get(k) for k in ("cite", "doc_id", "chunk_id", "rrf", "dense_rank", "sparse_rank", "rerank_score")}
            | {"preview": c["text"][:160]}
            for c in context
        ]
        return QueryResult(question, answer, sources, {k: round(v, 3) for k, v in timer.stages.items()}, debug)

    def stats(self) -> dict:
        d, c = self.store.counts()
        return {
            "documents": d,
            "chunks": c,
            "shards": [{"id": s.shard_id, "vectors": len(s.vectors), "bm25": len(s.bm25)} for s in self.index.shards],
            "embedder": self.embedder.name,
            "index_factory": self.cfg.index_factory,
            "faiss": HAS_FAISS,
        }
