"""Every tunable knob in one place. Persisted as config.json next to the index."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass


@dataclass
class Config:
    # chunking
    chunk_tokens: int = 256  # target chunk size (whitespace tokens here; use the model tokenizer in prod)
    chunk_overlap: int = 32  # overlap so a fact split across a boundary still lands whole in one chunk

    # embedding
    embedder: str = "hashing"  # "hashing" (no download) or a sentence-transformers model name
    dim: int = 384  # must match the embedder; checked on load
    embed_batch: int = 64

    # vector index
    n_shards: int = 4
    index_factory: str = "Flat"  # e.g. "IVF4096,PQ64" at scale; "Flat" = exact search
    nprobe: int = 16  # IVF lists scanned per query; the main recall/latency knob
    train_size: int = 50_000  # vectors buffered before an IVF index is trained

    # retrieval
    k_dense: int = 50  # candidates from the vector index (per query, after merging shards)
    k_sparse: int = 50  # candidates from BM25
    rrf_k: int = 60  # Cormack et al. 2009 constant
    k_rerank: int = 20  # how many fused candidates go to the reranker
    k_final: int = 5  # chunks that go into the prompt
    max_chunks_per_doc: int = 2  # diversity: stop one long doc from filling the context
    context_token_budget: int = 2000

    # bm25 (Robertson/Lucene defaults)
    bm25_k1: float = 1.2
    bm25_b: float = 0.75

    # generation
    llm_model: str = "meta/muse-ember-1.1:free"  # any OpenRouter model id; CLUNE_LLM_MODEL overrides
    max_answer_tokens: int = 2000  # reasoning shares this budget with the visible answer
    reasoning_effort: str = "medium"  # "low" / "medium" / "high", or "" to not send it

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)
