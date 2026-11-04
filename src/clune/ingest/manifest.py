"""Read the hand-edited manifest CSV and verify every ID against the arXiv API.

`data/manifest.csv` holds short human names (e.g. "PPO"), so title checking uses
both fuzzy token matching and an acronym check. Anything that still does not
match is flagged and must be accepted explicitly after a human looks at it.
"""

import csv
import json
import re
from collections.abc import Callable, Iterable, Sequence
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel
from rapidfuzz import fuzz

ID_RE = re.compile(r"^\d{4}\.\d{4,5}$")
TITLE_MATCH_THRESHOLD = 70.0


class ManifestRow(BaseModel):
    arxiv_id: str
    title: str
    reason: str


class ArxivMetadata(BaseModel):
    """The subset of arXiv API metadata we keep."""

    arxiv_id: str
    version: str  # e.g. "v3"
    title: str
    authors: list[str]
    primary_category: str
    published: datetime
    updated: datetime


class ResolvedPaper(BaseModel):
    arxiv_id: str
    version: str
    title: str
    short_name: str
    authors: list[str]
    primary_category: str
    published: datetime
    updated: datetime
    reason: str
    title_score: float
    title_check: str  # "match" | "accepted"


class ResolvedManifest(BaseModel):
    papers: list[ResolvedPaper]

    def by_id(self) -> dict[str, ResolvedPaper]:
        return {p.arxiv_id: p for p in self.papers}


class ManifestError(Exception):
    pass


MetadataFetcher = Callable[[Sequence[str]], list[ArxivMetadata]]


def read_manifest(path: Path) -> list[ManifestRow]:
    with path.open(newline="", encoding="utf-8") as f:
        rows = [ManifestRow(**{k: (v or "").strip() for k, v in r.items()}) for r in csv.DictReader(f)]
    seen: set[str] = set()
    for row in rows:
        if not ID_RE.match(row.arxiv_id):
            raise ManifestError(f"malformed arXiv id {row.arxiv_id!r} (expected new-style YYMM.NNNNN, no version)")
        if row.arxiv_id in seen:
            raise ManifestError(f"duplicate arXiv id {row.arxiv_id}")
        seen.add(row.arxiv_id)
    return rows


def _initials(title: str) -> str:
    words = re.findall(r"[A-Za-z][A-Za-z0-9]*", title)
    return "".join(w[0] for w in words).lower()


def title_score(short_name: str, title: str) -> float:
    """How well a manifest short name matches the canonical arXiv title (0-100)."""
    a, b = short_name.lower(), title.lower()
    score = float(fuzz.token_set_ratio(a, b))
    # Short names are often an acronym or a leading token ("DPO", "KTO: ...").
    tokens = re.findall(r"[a-z0-9]+", a)
    title_tokens = set(re.findall(r"[a-z0-9]+", b))
    if tokens and all(t in title_tokens for t in tokens):
        score = max(score, 100.0)
    compact = re.sub(r"[^a-z0-9]", "", a)
    if len(compact) >= 2 and _initials(title).startswith(compact):
        score = max(score, 90.0)
    return score


def fetch_arxiv_metadata(ids: Sequence[str]) -> list[ArxivMetadata]:
    """Query the arXiv API for the latest version of each id."""
    import arxiv

    client = arxiv.Client(page_size=100, delay_seconds=3.0, num_retries=3)
    out: list[ArxivMetadata] = []
    for r in client.results(arxiv.Search(id_list=list(ids), max_results=len(ids))):
        short = r.get_short_id()  # "2305.18290v3"
        m = re.match(r"^(\d{4}\.\d{4,5})(v\d+)$", short)
        if not m:
            raise ManifestError(f"unexpected id from arXiv API: {short}")
        out.append(
            ArxivMetadata(
                arxiv_id=m.group(1),
                version=m.group(2),
                title=" ".join(r.title.split()),
                authors=[a.name for a in r.authors],
                primary_category=r.primary_category,
                published=r.published,
                updated=r.updated,
            )
        )
    return out


def resolve(
    rows: Sequence[ManifestRow],
    fetch: MetadataFetcher = fetch_arxiv_metadata,
    accept: Iterable[str] = (),
) -> tuple[ResolvedManifest, list[str]]:
    """Return the resolved manifest plus a list of problems (empty means OK)."""
    accepted = set(accept)
    meta = {m.arxiv_id: m for m in fetch([r.arxiv_id for r in rows])}
    papers: list[ResolvedPaper] = []
    problems: list[str] = []
    for row in rows:
        m = meta.get(row.arxiv_id)
        if m is None:
            problems.append(f"{row.arxiv_id}: not found on arXiv")
            continue
        score = title_score(row.title, m.title)
        if score >= TITLE_MATCH_THRESHOLD:
            check = "match"
        elif row.arxiv_id in accepted:
            check = "accepted"
        else:
            problems.append(
                f"{row.arxiv_id}: manifest name {row.title!r} vs arXiv title {m.title!r} "
                f"(score {score:.0f}); rerun with --accept {row.arxiv_id} if this is right"
            )
            continue
        papers.append(
            ResolvedPaper(
                arxiv_id=m.arxiv_id,
                version=m.version,
                title=m.title,
                short_name=row.title,
                authors=m.authors,
                primary_category=m.primary_category,
                published=m.published,
                updated=m.updated,
                reason=row.reason,
                title_score=round(score, 1),
                title_check=check,
            )
        )
    return ResolvedManifest(papers=papers), problems


def write_resolved(manifest: ResolvedManifest, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8")


def load_resolved(path: Path) -> ResolvedManifest:
    if not path.exists():
        raise ManifestError(f"{path} not found; run `clune manifest verify` first")
    return ResolvedManifest.model_validate_json(path.read_text(encoding="utf-8"))
