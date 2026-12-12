"""Command line interface: demo, ingest, query, eval, capacity, bench-ann."""

from __future__ import annotations

import argparse
import json
import logging
import tempfile
from dataclasses import asdict
from typing import Iterator, Sequence

from dotenv import find_dotenv, load_dotenv

from .config import Config
from .eval.demo_data import DEMO_CORPUS, DEMO_QUERIES
from .eval.metrics import evaluate
from .pipeline import RAG
from .retrieval.rerank import DEFAULT_CE_MODEL, make_reranker
from .scale.bench_ann import bench_ann
from .scale.capacity import capacity_plan
from .types import Document


def _read_jsonl(path: str) -> Iterator[Document]:
    with open(path) as f:
        for line in f:
            if line.strip():
                o = json.loads(line)
                yield Document(str(o["id"]), o["text"], o.get("metadata", {}))


def _print(obj) -> None:
    print(json.dumps(obj, indent=2, default=str))


def _add_rerank_args(s: argparse.ArgumentParser) -> None:
    s.add_argument("--rerank", action="store_true", help="rescore the top candidates with a cross-encoder")
    s.add_argument("--rerank-model", default=DEFAULT_CE_MODEL, help="any sentence-transformers CrossEncoder")


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="clune", description="Single-file RAG with hybrid retrieval.")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("demo", help="ingest a built-in corpus and run sample queries")
    _add_rerank_args(s)
    s = sub.add_parser("ingest", help="ingest a JSONL file of {id, text, metadata}")
    s.add_argument("path")
    s.add_argument("--data", default="./clune_data")
    s.add_argument("--embedder", default="hashing")
    s.add_argument("--index", default="Flat")
    s = sub.add_parser("query")
    s.add_argument("question")
    s.add_argument("--data", default="./clune_data")
    s.add_argument("--filter", default=None, help='JSON metadata filter, e.g. \'{"lang": "en"}\'')
    _add_rerank_args(s)
    s = sub.add_parser("eval", help="recall@k / MRR on the built-in labelled queries")
    _add_rerank_args(s)
    s = sub.add_parser("capacity", help="sizing for a large corpus")
    s.add_argument("--docs", type=int, default=100_000_000)
    s.add_argument("--chunks-per-doc", type=float, default=5.0)
    s.add_argument("--dim", type=int, default=768)
    s.add_argument("--pq-m", type=int, default=64)
    s.add_argument("--shards", type=int, default=16)
    s.add_argument("--replicas", type=int, default=2)
    s.add_argument("--gpus", type=int, default=8)
    s.add_argument("--embed-rate", type=float, default=1000.0, help="chunks/sec/GPU, measure yours")
    s = sub.add_parser("bench-ann", help="measure Flat vs IVF-PQ recall and latency")
    s.add_argument("--n", type=int, default=200_000)
    s.add_argument("--dim", type=int, default=128)
    s.add_argument("--nq", type=int, default=1000)

    a = p.parse_args(argv)
    # Load .env from the current directory (or the nearest parent). Real environment
    # variables win over the file, so CI and deployment settings are never overridden.
    load_dotenv(find_dotenv(usecwd=True), override=False)
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    if a.cmd in ("demo", "eval"):
        with tempfile.TemporaryDirectory() as tmp:
            reranker = make_reranker(a.rerank, a.rerank_model)
            rag = RAG(tmp, Config(n_shards=4, chunk_tokens=64, chunk_overlap=8), reranker=reranker)
            stats = rag.ingest(Document(d, t, {"topic": d}) for d, t in DEMO_CORPUS)
            again = rag.ingest(Document(d, t, {"topic": d}) for d, t in DEMO_CORPUS)
            if a.cmd == "eval":
                _print({"ingest": stats, "reingest": again, "reranker": reranker.name, "metrics": evaluate(rag, DEMO_QUERIES)})
                return
            _print({"ingest": stats, "reingest_same_docs": again, "stats": rag.stats()})
            for q in ("what does nprobe control", "error code E1043", "why use reciprocal rank fusion"):
                r = rag.query(q)
                _print({"question": r.question, "answer": r.answer, "sources": r.sources, "timings_ms": r.timings_ms})
    elif a.cmd == "ingest":
        rag = RAG(a.data, Config(embedder=a.embedder, index_factory=a.index))
        _print(rag.ingest(_read_jsonl(a.path)))
        rag.save()
        _print(rag.stats())
    elif a.cmd == "query":
        rag = RAG(a.data, reranker=make_reranker(a.rerank, a.rerank_model))
        r = rag.query(a.question, json.loads(a.filter) if a.filter else None)
        _print(asdict(r))
    elif a.cmd == "capacity":
        _print(capacity_plan(a.docs, a.chunks_per_doc, a.dim, a.pq_m, 32, a.shards, a.replicas, a.embed_rate, a.gpus))
    elif a.cmd == "bench-ann":
        _print(bench_ann(a.n, a.dim, a.nq))