"""FAISS vector index for one shard, with buffering until IVF training."""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Iterable

import numpy as np

from .._faiss import HAS_FAISS, faiss

log = logging.getLogger(__name__)


class VectorShard:
    """
    Wraps a FAISS index behind add / remove / search with stable int64 ids.

    - Vectors are unit-norm and we use inner product, so score == cosine similarity.
    - IVF indexes must be trained (k-means on a sample) before vectors can be added.
      Until then vectors sit in a buffer and are searched exactly, so the shard is
      queryable from the first insert.
    - Falls back to exact NumPy search if FAISS is not installed.
    """

    def __init__(self, dim: int, factory: str, nprobe: int, train_size: int) -> None:
        self.dim, self.factory, self.nprobe, self.train_size = dim, factory, nprobe, train_size
        self.lock = threading.RLock()
        self._pending_ids: list[np.ndarray] = []
        self._pending_vecs: list[np.ndarray] = []
        if HAS_FAISS:
            base = faiss.index_factory(dim, factory, faiss.METRIC_INNER_PRODUCT)
            # IVF indexes carry their own ids; Flat needs an IDMap wrapper.
            self.index = base if factory.startswith("IVF") else faiss.IndexIDMap2(base)
            self._apply_nprobe()
        else:
            self.index = None
            self._np_ids = np.empty(0, dtype=np.int64)
            self._np_vecs = np.empty((0, dim), dtype=np.float32)

    # -- training -------------------------------------------------------------
    def _apply_nprobe(self) -> None:
        if HAS_FAISS and self.factory.startswith("IVF"):
            faiss.extract_index_ivf(self.index).nprobe = self.nprobe

    @property
    def trained(self) -> bool:
        return (not HAS_FAISS) or self.index.is_trained

    def _pending_count(self) -> int:
        return sum(len(i) for i in self._pending_ids)

    def flush(self, force: bool = False) -> None:
        """Train the IVF index on buffered vectors once there are enough (or when forced)."""
        with self.lock:
            if self.trained or not self._pending_ids:
                return
            if not force and self._pending_count() < self.train_size:
                return
            ids = np.concatenate(self._pending_ids)
            vecs = np.concatenate(self._pending_vecs)
            log.info("training %s on %d vectors", self.factory, len(vecs))
            self.index.train(vecs)
            self.index.add_with_ids(vecs, ids)
            self._pending_ids.clear()
            self._pending_vecs.clear()

    # -- writes ---------------------------------------------------------------
    def add(self, ids: np.ndarray, vecs: np.ndarray) -> None:
        ids = np.ascontiguousarray(ids, dtype=np.int64)
        vecs = np.ascontiguousarray(vecs, dtype=np.float32)
        with self.lock:
            if not HAS_FAISS:
                self._np_ids = np.concatenate([self._np_ids, ids])
                self._np_vecs = np.vstack([self._np_vecs, vecs])
            elif self.trained:
                self.index.add_with_ids(vecs, ids)
            else:
                self._pending_ids.append(ids)
                self._pending_vecs.append(vecs)
                self.flush()

    def remove(self, ids: Iterable[int]) -> None:
        ids = np.fromiter(ids, dtype=np.int64)
        if ids.size == 0:
            return
        with self.lock:
            if not HAS_FAISS:
                keep = ~np.isin(self._np_ids, ids)
                self._np_ids, self._np_vecs = self._np_ids[keep], self._np_vecs[keep]
                return
            self.index.remove_ids(faiss.IDSelectorArray(ids))
            for j, (pi, pv) in enumerate(zip(self._pending_ids, self._pending_vecs)):
                keep = ~np.isin(pi, ids)
                self._pending_ids[j], self._pending_vecs[j] = pi[keep], pv[keep]

    # -- reads ----------------------------------------------------------------
    def search(self, q: np.ndarray, k: int) -> list[tuple[int, float]]:
        with self.lock:
            hits: list[tuple[int, float]] = []
            if not HAS_FAISS:
                if len(self._np_ids):
                    s = self._np_vecs @ q
                    top = np.argsort(-s)[:k]
                    hits = [(int(self._np_ids[i]), float(s[i])) for i in top]
                return hits
            if self.index.ntotal:
                D, I = self.index.search(q.reshape(1, -1), k)
                hits = [(int(i), float(d)) for i, d in zip(I[0], D[0]) if i != -1]
            if self._pending_ids:  # exact search over not-yet-indexed vectors
                pv = np.concatenate(self._pending_vecs)
                pi = np.concatenate(self._pending_ids)
                s = pv @ q
                top = np.argsort(-s)[:k]
                hits += [(int(pi[i]), float(s[i])) for i in top]
            hits.sort(key=lambda x: -x[1])
            return hits[:k]

    def __len__(self) -> int:
        if not HAS_FAISS:
            return len(self._np_ids)
        return int(self.index.ntotal) + self._pending_count()

    def save(self, path: Path) -> None:
        if not HAS_FAISS:
            return
        try:
            self.flush(force=True)
        except RuntimeError as e:  # e.g. fewer vectors than IVF lists: rebuild from store on next load
            log.warning("not saving untrained shard %s: %s", path.name, e)
            path.unlink(missing_ok=True)
            return
        faiss.write_index(self.index, str(path))

    def load(self, path: Path) -> bool:
        if HAS_FAISS and path.exists():
            self.index = faiss.read_index(str(path))
            self._apply_nprobe()
            return True
        return False
