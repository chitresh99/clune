"""Document -> overlapping, sentence-aware chunks with deterministic ids."""

from __future__ import annotations

import re

from .types import Chunk, Document
from .utils import chunk_id_for


_PARA_SPLIT = re.compile(r"\n\s*\n")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def chunk_document(doc: Document, chunk_tokens: int, overlap: int) -> list[Chunk]:
    """
    Structure-aware sliding window.

    1. Split into paragraphs, then sentences, so boundaries fall on natural breaks.
    2. Greedily pack sentences into windows of ~chunk_tokens.
    3. Start the next window `overlap` tokens back so boundary facts are not lost.
    A sentence longer than the window is hard-split by tokens.
    """
    if overlap >= chunk_tokens:
        raise ValueError("chunk_overlap must be smaller than chunk_tokens")

    units: list[list[str]] = []
    for para in _PARA_SPLIT.split(doc.text):
        for sent in _SENT_SPLIT.split(para.strip()):
            words = sent.split()
            for i in range(0, len(words), chunk_tokens):  # hard-split monster sentences
                if words[i : i + chunk_tokens]:
                    units.append(words[i : i + chunk_tokens])

    chunks: list[Chunk] = []
    window: list[str] = []
    for unit in units:
        if window and len(window) + len(unit) > chunk_tokens:
            chunks.append(Chunk(chunk_id_for(doc.doc_id, len(chunks)), doc.doc_id, len(chunks), " ".join(window)))
            window = window[-overlap:] if overlap else []
        window.extend(unit)
    if window:
        chunks.append(Chunk(chunk_id_for(doc.doc_id, len(chunks)), doc.doc_id, len(chunks), " ".join(window)))
    return chunks
