"""Download PDFs and e-print sources for resolved manifest papers.

Layout (all under data/raw/, gitignored):
  pdf/{id}.pdf              the PDF for the pinned version
  src/{id}.eprint           the raw e-print bytes as served by arXiv
  src/{id}/                 the extracted source tree
  download_log.jsonl        one JSON record per attempt; the latest ok/no_source
                            record per id doubles as the cache

Downloaded archives are untrusted: extraction never follows links, rejects
absolute or parent-relative paths, and caps file count and total size.
"""

import gzip
import hashlib
import io
import json
import re
import shutil
import tarfile
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Literal

import httpx
from pydantic import BaseModel

from clune.ingest.manifest import ResolvedPaper

BASE_URL = "https://export.arxiv.org"
USER_AGENT = "clune/0.1 (research corpus builder)"
MIN_INTERVAL_S = 3.0
RETRY_STATUSES = {429, 500, 502, 503, 504}
MAX_ATTEMPTS = 4
MAX_TOTAL_BYTES = 500 * 1024 * 1024
MAX_FILES = 5000
MAIN_NAME_HINTS = ("main", "ms", "paper", "arxiv", "root")

SourceFormat = Literal["tar", "tar.gz", "tex.gz", "tex", "pdf", "unknown"]
Status = Literal["ok", "no_source", "failed"]


class FileInfo(BaseModel):
    path: str
    sha256: str
    bytes: int


class SourceInfo(BaseModel):
    format: SourceFormat
    archive: FileInfo | None = None
    dir: str | None = None
    n_files: int = 0
    main_tex: str | None = None
    main_tex_reason: str | None = None
    main_tex_candidates: list[str] = []


class LogRecord(BaseModel):
    arxiv_id: str
    version: str
    status: Status
    pdf: FileInfo | None = None
    source: SourceInfo | None = None
    warnings: list[str] = []
    error: str | None = None
    timestamp: datetime


class DownloadError(Exception):
    pass


class UnsafeArchiveError(DownloadError):
    pass


# --------------------------------------------------------------------------- http


@dataclass
class RateLimitedClient:
    """httpx wrapper enforcing a minimum gap between requests, with retries."""

    client: httpx.Client
    min_interval: float = MIN_INTERVAL_S
    sleep: Callable[[float], None] = time.sleep
    clock: Callable[[], float] = time.monotonic
    _last: float | None = field(default=None, init=False)

    def get(self, url: str) -> httpx.Response:
        last_exc: Exception | None = None
        for attempt in range(MAX_ATTEMPTS):
            if self._last is not None:
                wait = self.min_interval - (self.clock() - self._last)
                if wait > 0:
                    self.sleep(wait)
            self._last = self.clock()
            try:
                resp = self.client.get(url)
            except httpx.TransportError as e:
                last_exc = e
            else:
                if resp.status_code not in RETRY_STATUSES:
                    resp.raise_for_status()
                    return resp
                last_exc = DownloadError(f"HTTP {resp.status_code} for {url}")
            if attempt < MAX_ATTEMPTS - 1:
                self.sleep(self.min_interval * 3**attempt)
        raise DownloadError(f"giving up on {url}: {last_exc}")


def make_client() -> RateLimitedClient:
    return RateLimitedClient(
        httpx.Client(headers={"User-Agent": USER_AGENT}, follow_redirects=True, timeout=60.0)
    )


# ---------------------------------------------------------------- format detection


def _is_tar(data: bytes) -> bool:
    return len(data) > 262 and data[257:262] == b"ustar"


def _looks_like_tex(data: bytes) -> bool:
    head = data[:200_000]
    return b"\\documentclass" in head or b"\\begin{document}" in head or b"\\input" in head


def detect_source(data: bytes) -> tuple[SourceFormat, bytes]:
    """Classify e-print bytes by content. Returns (format, payload) where payload is
    the decompressed bytes for gzip formats and the input otherwise."""
    if data.startswith(b"%PDF"):
        return "pdf", data
    if data[:2] == b"\x1f\x8b":
        try:
            with gzip.GzipFile(fileobj=io.BytesIO(data)) as gz:
                inner = gz.read(MAX_TOTAL_BYTES + 1)
        except (OSError, EOFError) as e:
            raise DownloadError(f"corrupt gzip: {e}") from e
        if len(inner) > MAX_TOTAL_BYTES:
            raise UnsafeArchiveError("decompressed source exceeds size cap")
        if _is_tar(inner):
            return "tar.gz", inner
        if _looks_like_tex(inner):
            return "tex.gz", inner
        return "unknown", inner
    if _is_tar(data):
        return "tar", data
    if _looks_like_tex(data):
        return "tex", data
    return "unknown", data


# ------------------------------------------------------------------ safe extraction


def _safe_member_path(name: str) -> PurePosixPath:
    p = PurePosixPath(name)
    if p.is_absolute() or name.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:", name):
        raise UnsafeArchiveError(f"absolute path in archive: {name!r}")
    if any(part == ".." for part in p.parts):
        raise UnsafeArchiveError(f"parent traversal in archive: {name!r}")
    parts = [part for part in p.parts if part not in ("", ".")]
    if not parts:
        raise UnsafeArchiveError(f"empty member name: {name!r}")
    return PurePosixPath(*parts)


def extract_tar(payload: bytes, dest: Path) -> tuple[int, list[str]]:
    """Extract a tar into dest (which must not exist). Regular files and dirs only.

    Path traversal aborts the whole extraction; links and special files are
    skipped with a warning. Returns (file count, warnings)."""
    if dest.exists():
        raise DownloadError(f"extraction target already exists: {dest}")
    warnings: list[str] = []
    try:
        tf = tarfile.open(fileobj=io.BytesIO(payload), mode="r:")  # noqa: SIM115 (closed by `with tf` below)
    except tarfile.TarError as e:
        raise DownloadError(f"corrupt tar: {e}") from e
    with tf:
        members = tf.getmembers()
        if len(members) > MAX_FILES:
            raise UnsafeArchiveError(f"archive has {len(members)} members (cap {MAX_FILES})")
        planned: list[tuple[tarfile.TarInfo, PurePosixPath]] = []
        total = 0
        for m in members:
            rel = _safe_member_path(m.name)  # raises on traversal, even for links
            if m.isdir():
                continue
            if not m.isfile():
                warnings.append(f"skipped non-regular member {m.name!r} (type {m.type!r})")
                continue
            total += m.size
            if total > MAX_TOTAL_BYTES:
                raise UnsafeArchiveError("archive contents exceed size cap")
            planned.append((m, rel))
        tmp = dest.with_name(dest.name + ".partial")
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True)
        try:
            for m, rel in planned:
                target = tmp.joinpath(*rel.parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                src = tf.extractfile(m)
                if src is None:
                    continue
                with src, target.open("wb") as out:
                    shutil.copyfileobj(src, out)
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        tmp.rename(dest)
    return len(planned), warnings


def write_single_tex(payload: bytes, dest: Path) -> None:
    if dest.exists():
        raise DownloadError(f"extraction target already exists: {dest}")
    dest.mkdir(parents=True)
    (dest / "main.tex").write_bytes(payload)


# ----------------------------------------------------------------- main tex finder

_COMMENT_RE = re.compile(r"(?<!\\)%.*")


def _strip_comments(text: str) -> str:
    return "\n".join(_COMMENT_RE.sub("", line) for line in text.splitlines())


def _readme_main(src_dir: Path) -> str | None:
    """Honor arXiv's 00README.json / legacy 00README.XXX toplevel hints."""
    j = src_dir / "00README.json"
    if j.is_file():
        try:
            data = json.loads(j.read_text(encoding="utf-8", errors="replace"))
            for s in data.get("sources", []):
                if s.get("usage") == "toplevel" and str(s.get("filename", "")).endswith(".tex"):
                    return str(s["filename"])
        except (json.JSONDecodeError, AttributeError):
            pass
    x = src_dir / "00README.XXX"
    if x.is_file():
        for line in x.read_text(encoding="utf-8", errors="replace").splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[1] == "toplevelfile" and parts[0].endswith(".tex"):
                return parts[0]
    return None


def find_main_tex(src_dir: Path) -> tuple[str | None, str, list[str]]:
    """Return (relative path of main .tex or None, reason, all candidates)."""
    hinted = _readme_main(src_dir)
    if hinted and (src_dir / hinted).is_file():
        return hinted, "00README toplevel", [hinted]

    candidates: list[tuple[str, int]] = []
    for p in sorted(src_dir.rglob("*.tex")):
        if not p.is_file():
            continue
        text = _strip_comments(p.read_text(encoding="utf-8", errors="replace"))
        if "\\documentclass" in text and "\\begin{document}" in text:
            candidates.append((p.relative_to(src_dir).as_posix(), p.stat().st_size))
    names = [c[0] for c in candidates]
    if not candidates:
        return None, "no .tex file with \\documentclass and \\begin{document}", []
    if len(candidates) == 1:
        return names[0], "only candidate", names

    def rank(c: tuple[str, int]) -> tuple[int, int, int]:
        path, size = c
        stem = PurePosixPath(path).stem.lower()
        hint = 0 if stem in MAIN_NAME_HINTS else 1
        depth = path.count("/")
        return (hint, depth, -size)

    best = min(candidates, key=rank)
    stem = PurePosixPath(best[0]).stem.lower()
    reason = "name hint" if stem in MAIN_NAME_HINTS else "shallowest, then largest"
    return best[0], f"{len(candidates)} candidates; picked by {reason}", names


# ------------------------------------------------------------------------ logging


def read_log(path: Path) -> list[LogRecord]:
    if not path.exists():
        return []
    out: list[LogRecord] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(LogRecord.model_validate_json(line))
    return out


def latest_by_id(records: Iterable[LogRecord]) -> dict[str, LogRecord]:
    latest: dict[str, LogRecord] = {}
    for r in records:
        latest[r.arxiv_id] = r
    return latest


def append_log(path: Path, record: LogRecord) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(record.model_dump_json() + "\n")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file_info(path: Path, data: bytes, root: Path) -> FileInfo:
    return FileInfo(path=path.relative_to(root).as_posix(), sha256=_sha256(data), bytes=len(data))


def _verify_file(info: FileInfo | None, root: Path) -> bool:
    if info is None:
        return False
    p = root / info.path
    return p.is_file() and p.stat().st_size == info.bytes and _sha256(p.read_bytes()) == info.sha256


def is_cached(rec: LogRecord | None, paper: ResolvedPaper, data_root: Path) -> bool:
    """A paper is cached if its latest record is for the same version, finished
    (ok or no_source), and the files on disk still match the recorded hashes."""
    if rec is None or rec.version != paper.version or rec.status == "failed":
        return False
    if not _verify_file(rec.pdf, data_root):
        return False
    if rec.status == "no_source":
        return True
    src = rec.source
    return (
        src is not None
        and _verify_file(src.archive, data_root)
        and src.dir is not None
        and (data_root / src.dir).is_dir()
    )


# ------------------------------------------------------------------------- driver


def download_paper(
    paper: ResolvedPaper,
    http: RateLimitedClient,
    data_root: Path,
    force: bool = False,
) -> LogRecord:
    """Fetch PDF and e-print for one paper. Never raises; failures are recorded."""
    pid, ver = paper.arxiv_id, paper.version
    pdf_dir = data_root / "raw" / "pdf"
    src_root = data_root / "raw" / "src"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    src_root.mkdir(parents=True, exist_ok=True)
    warnings: list[str] = []
    now = lambda: datetime.now(UTC)

    pdf_info: FileInfo | None = None
    try:
        pdf_bytes = http.get(f"{BASE_URL}/pdf/{pid}{ver}").content
        if not pdf_bytes.startswith(b"%PDF"):
            raise DownloadError("PDF endpoint did not return a PDF")
        pdf_path = pdf_dir / f"{pid}.pdf"
        pdf_path.write_bytes(pdf_bytes)
        pdf_info = _file_info(pdf_path, pdf_bytes, data_root)

        raw = http.get(f"{BASE_URL}/e-print/{pid}{ver}").content
        fmt, payload = detect_source(raw)
        if fmt == "pdf":
            return LogRecord(
                arxiv_id=pid, version=ver, status="no_source", pdf=pdf_info,
                source=SourceInfo(format="pdf"), warnings=["e-print is a PDF; no LaTeX source"],
                timestamp=now(),
            )
        if fmt == "unknown":
            raise DownloadError("e-print is neither tar, gzip nor TeX")

        archive_path = src_root / f"{pid}.eprint"
        archive_path.write_bytes(raw)
        dest = src_root / pid
        if dest.exists():
            if not force:
                warnings.append("replaced stale extraction directory")
            shutil.rmtree(dest)
        if fmt in ("tar", "tar.gz"):
            n_files, w = extract_tar(payload, dest)
            warnings.extend(w)
        else:
            write_single_tex(payload, dest)
            n_files = 1
        main, reason, cands = find_main_tex(dest)
        source = SourceInfo(
            format=fmt,
            archive=_file_info(archive_path, raw, data_root),
            dir=dest.relative_to(data_root).as_posix(),
            n_files=n_files,
            main_tex=main,
            main_tex_reason=reason,
            main_tex_candidates=cands,
        )
        if main is None:
            return LogRecord(
                arxiv_id=pid, version=ver, status="failed", pdf=pdf_info, source=source,
                warnings=warnings, error=f"no main .tex: {reason}", timestamp=now(),
            )
        return LogRecord(
            arxiv_id=pid, version=ver, status="ok", pdf=pdf_info, source=source,
            warnings=warnings, timestamp=now(),
        )
    except (DownloadError, httpx.HTTPError, OSError) as e:
        return LogRecord(
            arxiv_id=pid, version=ver, status="failed", pdf=pdf_info, warnings=warnings,
            error=f"{type(e).__name__}: {e}", timestamp=now(),
        )


def download_all(
    papers: Iterable[ResolvedPaper],
    data_root: Path,
    http: RateLimitedClient | None = None,
    force: bool = False,
    on_record: Callable[[LogRecord, bool], None] | None = None,
) -> list[LogRecord]:
    """Download every paper not already cached. on_record(record, was_cached)."""
    log_path = data_root / "raw" / "download_log.jsonl"
    latest = latest_by_id(read_log(log_path))
    results: list[LogRecord] = []
    for paper in papers:
        prev = latest.get(paper.arxiv_id)
        if not force and prev is not None and is_cached(prev, paper, data_root):
            results.append(prev)
            if on_record:
                on_record(prev, True)
            continue
        if http is None:
            http = make_client()
        rec = download_paper(paper, http, data_root, force=force)
        append_log(log_path, rec)
        results.append(rec)
        if on_record:
            on_record(rec, False)
    return results
