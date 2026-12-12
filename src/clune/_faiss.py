"""Optional FAISS import. Everything else checks HAS_FAISS and falls back to NumPy."""

try:
    import faiss  # type: ignore

    HAS_FAISS = True
except ImportError:  # pragma: no cover
    faiss = None
    HAS_FAISS = False
