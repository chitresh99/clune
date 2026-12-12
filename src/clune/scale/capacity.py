"""Back-of-envelope sizing for large corpora (the 100M document question)."""

from __future__ import annotations

import math


def _fmt_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB", "PB"):
        if abs(n) < 1000:
            return f"{n:,.1f} {unit}"
        n /= 1000
    return f"{n:,.1f} EB"


def capacity_plan(
    docs: int = 100_000_000,
    chunks_per_doc: float = 5.0,
    dim: int = 768,
    pq_m: int = 64,
    hnsw_m: int = 32,
    shards: int = 16,
    replicas: int = 2,
    embed_chunks_per_sec_per_gpu: float = 1000.0,
    gpus: int = 8,
    avg_chunk_chars: int = 1500,
) -> dict:
    """
    Back-of-envelope sizing. Every number is arithmetic on the stated inputs;
    the inputs are assumptions you should replace with measurements.
    Memory formulas follow the FAISS wiki ("Guidelines to choose an index").
    """
    n = int(docs * chunks_per_doc)
    id_bytes = 8  # int64 id stored per vector by IVF / IDMap
    raw = {
        "float32": n * dim * 4,
        "float16": n * dim * 2,
        "int8 (SQ8)": n * dim * 1,
        f"PQ{pq_m} codes + ids": n * (pq_m + id_bytes),
        f"HNSW{hnsw_m} (d*4 + M*2*4)": n * (dim * 4 + hnsw_m * 2 * 4),
    }
    per_vec_pq = pq_m + id_bytes
    per_shard_vectors = math.ceil(n / shards)
    # FAISS wiki: 1M-10M -> 2^16 lists, 10M-100M -> 2^18, 100M-1B -> 2^20
    if per_shard_vectors < 10_000_000:
        nlist = 65_536
    elif per_shard_vectors < 100_000_000:
        nlist = 262_144
    else:
        nlist = 1_048_576
    embed_hours = n / (embed_chunks_per_sec_per_gpu * gpus) / 3600
    return {
        "inputs": {
            "documents": docs, "chunks_per_doc": chunks_per_doc, "dim": dim, "pq_m": pq_m, "hnsw_m": hnsw_m,
            "shards": shards, "replicas": replicas, "embed_chunks_per_sec_per_gpu": embed_chunks_per_sec_per_gpu,
            "gpus": gpus, "avg_chunk_chars": avg_chunk_chars,
        },
        "total_vectors": n,
        "vector_memory_whole_corpus": {k: _fmt_bytes(v) for k, v in raw.items()},
        "per_shard": {
            "vectors": per_shard_vectors,
            "ivfpq_ram": _fmt_bytes(per_shard_vectors * per_vec_pq),
            "suggested_nlist": nlist,
            "train_vectors_range (30K..256K)": [30 * nlist, 256 * nlist],
            "centroid_table": _fmt_bytes(nlist * dim * 4),
        },
        "cluster_ivfpq_ram_with_replicas": _fmt_bytes(n * per_vec_pq * replicas),
        "fp16_refine_vectors_on_ssd": _fmt_bytes(raw["float16"]),
        "raw_chunk_text": _fmt_bytes(n * avg_chunk_chars),
        "embedding_job_hours": round(embed_hours, 1),
    }
