"""SQLite document store: the source of truth every index is rebuilt from."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Iterator, Sequence

from .types import Chunk, Document


class DocStore:
    """
    SQLite holds text, metadata, content hashes and the chunk -> shard map.

    Design rule: the store is the source of truth; every index is derived and
    can be rebuilt from it. At 100M docs this role moves to Postgres / Cassandra /
    object storage, but the rule stays the same.
    """

    SCHEMA = """
    PRAGMA journal_mode=WAL;
    CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS documents (
        doc_id TEXT PRIMARY KEY,
        content_hash TEXT NOT NULL,
        metadata TEXT NOT NULL,
        updated_at REAL NOT NULL
    );
    CREATE TABLE IF NOT EXISTS chunks (
        chunk_id INTEGER PRIMARY KEY,
        doc_id TEXT NOT NULL REFERENCES documents(doc_id),
        ordinal INTEGER NOT NULL,
        shard INTEGER NOT NULL,
        text TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
    """

    def __init__(self, path: str | Path) -> None:
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.lock = threading.Lock()
        with self.lock:
            self.conn.executescript(self.SCHEMA)

    def get_meta(self, key: str) -> str | None:
        with self.lock:
            row = self.conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return row[0] if row else None

    def set_meta(self, key: str, value: str) -> None:
        with self.lock, self.conn:
            self.conn.execute("INSERT OR REPLACE INTO meta VALUES (?, ?)", (key, value))

    def content_hash(self, doc_id: str) -> str | None:
        with self.lock:
            row = self.conn.execute("SELECT content_hash FROM documents WHERE doc_id=?", (doc_id,)).fetchone()
        return row[0] if row else None

    def chunk_ids_for(self, doc_id: str) -> list[int]:
        with self.lock:
            return [r[0] for r in self.conn.execute("SELECT chunk_id FROM chunks WHERE doc_id=?", (doc_id,))]

    def upsert(self, doc: Document, chash: str, chunks: list[Chunk], shard: int) -> None:
        with self.lock, self.conn:  # one transaction per document: never half-written
            self.conn.execute("DELETE FROM chunks WHERE doc_id=?", (doc.doc_id,))
            self.conn.execute(
                "INSERT OR REPLACE INTO documents VALUES (?, ?, ?, ?)",
                (doc.doc_id, chash, json.dumps(doc.metadata), time.time()),
            )
            self.conn.executemany(
                "INSERT INTO chunks VALUES (?, ?, ?, ?, ?)",
                [(c.chunk_id, c.doc_id, c.ordinal, shard, c.text) for c in chunks],
            )

    def delete(self, doc_id: str) -> None:
        with self.lock, self.conn:
            self.conn.execute("DELETE FROM chunks WHERE doc_id=?", (doc_id,))
            self.conn.execute("DELETE FROM documents WHERE doc_id=?", (doc_id,))

    def fetch_chunks(self, chunk_ids: Sequence[int]) -> dict[int, dict]:
        if not chunk_ids:
            return {}
        q = ",".join("?" * len(chunk_ids))
        sql = (
            "SELECT c.chunk_id, c.doc_id, c.ordinal, c.text, d.metadata FROM chunks c "
            f"JOIN documents d ON d.doc_id = c.doc_id WHERE c.chunk_id IN ({q})"
        )
        with self.lock:
            rows = self.conn.execute(sql, list(map(int, chunk_ids))).fetchall()
        return {
            r[0]: {"chunk_id": r[0], "doc_id": r[1], "ordinal": r[2], "text": r[3], "metadata": json.loads(r[4])}
            for r in rows
        }

    def iter_chunks(self, shard: int | None = None, batch: int = 10_000) -> Iterator[list[tuple]]:
        sql = "SELECT chunk_id, doc_id, ordinal, shard, text FROM chunks"
        args: tuple = ()
        if shard is not None:
            sql += " WHERE shard=?"
            args = (shard,)
        with self.lock:
            rows = self.conn.execute(sql, args).fetchall()
        for i in range(0, len(rows), batch):
            yield rows[i : i + batch]

    def counts(self) -> tuple[int, int]:
        with self.lock:
            d = self.conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            c = self.conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        return d, c
