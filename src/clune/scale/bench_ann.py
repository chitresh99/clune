"""Measured Flat vs IVF-PQ recall and latency on synthetic data."""

from __future__ import annotations

import time

import numpy as np

from .._faiss import HAS_FAISS, faiss


def bench_ann(n: int = 200_000, dim: int = 128, nq: int = 1000, k: int = 10, nlist: int = 1024, pq_m: int = 32, seed: int = 0) -> dict:
    """
    Measure the recall/latency trade-off on synthetic clustered data, so the claims
    in the README about IVF-PQ and nprobe are checked, not asserted.
    Ground truth = exact inner-product search (IndexFlatIP).
    """
    if not HAS_FAISS:
        raise SystemExit("bench-ann needs faiss-cpu: pip install faiss-cpu")
    rng = np.random.default_rng(seed)
    # Real embeddings have low intrinsic dimension; isotropic noise is a worst case
    # where all neighbours are nearly equidistant. So: a random 24-d subspace + small noise.
    basis = rng.standard_normal((24, dim)).astype(np.float32)

    def gen(count: int) -> np.ndarray:
        z = rng.standard_normal((count, 24)).astype(np.float32)
        return z @ basis + 0.1 * rng.standard_normal((count, dim)).astype(np.float32)

    xb, xq = gen(n), gen(nq)
    faiss.normalize_L2(xb)
    faiss.normalize_L2(xq)

    flat = faiss.IndexFlatIP(dim)
    flat.add(xb)
    t0 = time.perf_counter()
    _, gt = flat.search(xq, k)
    flat_ms = (time.perf_counter() - t0) * 1000 / nq

    def recall(I: np.ndarray) -> float:
        return float(np.mean([len(set(I[i]) & set(gt[i])) / k for i in range(nq)]))

    out = {
        "n": n, "dim": dim, "k": k,
        "flat": {"bytes_per_vector": dim * 4, "ms_per_query": round(flat_ms, 3), "recall@10": 1.0},
        "ivfpq": [],
    }
    ivf = faiss.index_factory(dim, f"IVF{nlist},PQ{pq_m}", faiss.METRIC_INNER_PRODUCT)
    ivf.train(xb[: min(n, 100 * nlist)])
    refine = faiss.IndexRefineFlat(ivf)  # re-score PQ candidates with exact vectors
    refine.add(xb)  # adds PQ codes to ivf and full vectors to the refine store
    for nprobe in (1, 8, 32, 128):
        faiss.extract_index_ivf(ivf).nprobe = nprobe
        t0 = time.perf_counter()
        _, I = ivf.search(xq, k)
        ms = (time.perf_counter() - t0) * 1000 / nq
        refine.k_factor = 10  # fetch 10*k PQ candidates, re-score them exactly
        t0 = time.perf_counter()
        _, Ir = refine.search(xq, k)
        ms_r = (time.perf_counter() - t0) * 1000 / nq
        out["ivfpq"].append({
            "nprobe": nprobe, "code_bytes": pq_m, "ms_per_query": round(ms, 3), "recall@10": round(recall(I), 3),
            "refine_ms_per_query": round(ms_r, 3), "refine_recall@10": round(recall(Ir), 3),
        })
    return out
