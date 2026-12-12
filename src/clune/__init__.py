"""
clune: a production-shaped Retrieval-Augmented Generation (RAG) system.

A request flows through the modules in this order:

    config.py            every tunable knob
    chunking.py          document -> overlapping chunks
    embedding.py         chunk text -> unit-norm vector
    store.py             SQLite source of truth for text + metadata
    index/vector.py      FAISS approximate nearest neighbour search
    index/bm25.py        BM25 keyword search
    index/sharded.py     scatter-gather over shards
    retrieval/fusion.py  Reciprocal Rank Fusion
    retrieval/rerank.py  optional cross-encoder
    retrieval/context.py pick, dedupe, budget, cite
    generation.py        LLM call or extractive fallback
    pipeline.py          RAG: ingest() and query()
"""

from .config import Config
from .pipeline import RAG, QueryResult
from .types import Chunk, Document

__all__ = ["Config", "RAG", "QueryResult", "Chunk", "Document"]
__version__ = "0.1.0"
