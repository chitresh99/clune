"""Map parsed LaTeX objects to pages (and approximate bboxes) in the arXiv PDF.

Anchors, strongest first:
  number_anchor   numbered equations: a "(N)" span alone at the right edge of
                  its text column ("Eq. (7)" in prose fails the test)
  caption_anchor  floats: a row starting "Figure N" / "Table N" using the
                  printed kind and number, confirmed by fuzzy caption text
  heading_anchor  sections: a row "3.1 Title" (number + fuzzy title)
  fuzzy_text      unnumbered equations and uncaptioned floats: the prose just
                  before/after the object (or table cells) fuzzy-matched per page
  neighbors       no candidate, but located neighbours pin the page

Pages are 1-based physical page indices. bboxes are PDF points [x0, y0, x1, y1]
with the origin at the top left (pymupdf convention); they are approximate.

Resolution uses document order: strong flow anchors (sections, equations)
must have non-decreasing pages. The longest non-decreasing subsequence of them
is trusted; every other object is constrained by its nearest trusted
neighbours. Floats only get a lower bound, since they can drift forward.
"""

import bisect
import logging
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import pymupdf
from pydantic import BaseModel
from rapidfuzz import fuzz

from clune.ingest.latex_parse import ParsedPaper, WarningSink, expand

LOCATOR_VERSION = "2"  # 2: latex_to_plain keeps word boundaries
HIGH_CONFIDENCE = 0.8
MAX_CANDIDATES = 5
ROW_Y_TOL = 3.0  # lines whose vertical centres differ less than this share a row
ROW_X_GAP = 30.0  # ...unless separated horizontally by more than this
PROSE_CHARS = 60  # rows at least this long are treated as running text

Method = Literal[
    "number_anchor",
    "caption_anchor",
    "heading_anchor",
    "fuzzy_text",
    "neighbors",
    "none",
]
ObjKind = Literal["equation", "figure", "table", "section"]
BBox = tuple[float, float, float, float]


# ------------------------------------------------------------------- models


class Candidate(BaseModel):
    page: int
    score: float
    method: Method
    bbox: list[float] | None = None


class Located(BaseModel):
    kind: ObjKind
    label: str  # human-readable, e.g. "eq (7)", "Figure 3", "§3.1 Preliminaries"
    page: int | None
    bbox: list[float] | None
    method: Method
    confidence: float
    candidates: list[Candidate]  # filled when confidence < HIGH_CONFIDENCE


class LocateStats(BaseModel):
    n_objects: int
    high_confidence: int
    unlocated: int
    order_violations: int  # strong flow anchors dropped for going backwards
    by_method: dict[str, int]
    by_kind: dict[str, list[int]]  # kind -> [high-confidence, total]


class LocatedPaper(BaseModel):
    arxiv_id: str
    version: str
    locator_version: str = LOCATOR_VERSION
    parser_version: str
    source_sha256: str | None
    pdf_sha256: str | None
    n_pages: int
    objects: dict[str, Located]
    stats: LocateStats


# ---------------------------------------------------------------- PDF model


def normalize(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)
    s = re.sub(r"-\n(?=[a-z])", "", s)
    return " ".join(s.split()).lower()


@dataclass
class Line:
    bbox: BBox
    text: str
    spans: list[tuple[str, BBox]]
    block: BBox


@dataclass
class Row:
    bbox: BBox
    lines: list[Line]
    text: str = ""
    offset: int = 0  # start of this row in Page.text

    @property
    def prose(self) -> bool:
        return len(self.text) >= PROSE_CHARS


@dataclass
class Page:
    number: int
    width: float
    height: float
    lines: list[Line]
    rows: list[Row]
    text: str  # normalized row texts joined by "\n", for fuzzy matching
    graphics: list[BBox]
    long_lines: list[Line] = field(default_factory=list)
    math_sig: str = ""
    text_ns: str = ""  # text without whitespace
    toc: bool = False  # table-of-contents page (dot leaders + page numbers)


def _union(boxes: list[BBox]) -> BBox:
    return (
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    )


def _hoverlap(a: BBox, b: BBox) -> bool:
    return a[2] > b[0] and a[0] < b[2]


def _build_rows(lines: list[Line]) -> list[Row]:
    rows: list[Row] = []
    for ln in lines:
        cy = (ln.bbox[1] + ln.bbox[3]) / 2
        for row in rows:
            rcy = (row.bbox[1] + row.bbox[3]) / 2
            near_x = (
                ln.bbox[0] - row.bbox[2] <= ROW_X_GAP
                and row.bbox[0] - ln.bbox[2] <= ROW_X_GAP
            )
            # same text block only: keeps a wrapfigure caption apart from the prose beside it
            same_block = ln.block == row.lines[0].block
            if abs(rcy - cy) <= ROW_Y_TOL and near_x and same_block:
                row.lines.append(ln)
                row.bbox = _union([row.bbox, ln.bbox])
                break
        else:
            rows.append(Row(ln.bbox, [ln]))
    for row in rows:
        row.lines.sort(key=lambda x: x.bbox[0])
        row.text = " ".join(x.text for x in row.lines).strip()
    return rows


_TOC_ROW = re.compile(r"(\.\s*){5,}\d+\s*$")


def load_pdf(path: Path) -> list[Page]:
    pymupdf.TOOLS.mupdf_display_errors(False)
    pages: list[Page] = []
    with pymupdf.open(path) as doc:
        for i, pg in enumerate(doc):
            lines: list[Line] = []
            for b in pg.get_text("dict")["blocks"]:
                for ln in b.get("lines", []):
                    spans = [
                        (s["text"], tuple(s["bbox"]))
                        for s in ln["spans"]
                        if s["text"].strip()
                    ]
                    if not spans:
                        continue
                    text = unicodedata.normalize(
                        "NFKC", "".join(s[0] for s in spans)
                    ).strip()
                    lines.append(Line(tuple(ln["bbox"]), text, spans, tuple(b["bbox"])))  # type: ignore[arg-type]
            rows = _build_rows(lines)
            parts: list[str] = []
            off = 0
            for row in rows:
                row.offset = off
                t = normalize(row.text)
                parts.append(t)
                off += len(t) + 1
            area = pg.rect.width * pg.rect.height
            graphics: list[BBox] = []
            for info in pg.get_image_info():
                graphics.append(tuple(info["bbox"]))  # type: ignore[arg-type]
            for d in pg.get_drawings():
                r = d["rect"]
                if (
                    r.width >= 20 or r.height >= 20
                ) and r.width * r.height < 0.9 * area:
                    graphics.append((r.x0, r.y0, r.x1, r.y1))
            page = Page(
                i + 1,
                pg.rect.width,
                pg.rect.height,
                lines,
                rows,
                "\n".join(parts),
                graphics,
            )
            page.long_lines = [x for x in lines if len(x.text) >= 40]
            page.math_sig = _math_sig(page.text)
            page.text_ns = _nospace(page.text)
            page.toc = sum(bool(_TOC_ROW.search(r.text)) for r in rows) >= 3
            pages.append(page)
    return pages


# ------------------------------------------------------------ LaTeX -> plain

_DROP_CMDS = re.compile(
    r"\\(?:cite[a-z]*|ref|eqref|autoref|cref|Cref|label|footnote|url|href)\*?"
    r"(?:\[[^\]]*\])*\{[^{}]*\}"
)
# Commands that render as a space (or nothing) between words. pylatexenc turns
# unknown ones into "" and eats the space after them, fusing "did\xspace the".
_SPACE_CMDS = re.compile(
    r"\\(?:xspace|newline|linebreak|par|noindent|quad|qquad|hfill|vfill|"
    r"smallskip|medskip|bigskip|hspace\*?\{[^{}]*\}|vspace\*?\{[^{}]*\})(?![a-zA-Z])(?:\{\})?"
)
# A control word glued to the previous word ("and\log", "\text{and}\log"), or
# followed by a space and a word ("\log of", where TeX and pylatexenc eat the
# space), is a word boundary once rendered. The boundary is written as "~":
# pylatexenc ignores plain spaces in math mode but renders "~" as a no-break
# space, which normalize() turns back into a space. Single-letter control words
# are accents (\H{o}, \v{s}) or letters (\o, \l) and stay attached.
_GLUED_CS = re.compile(r"(?<=[A-Za-z0-9}])\\(?=[a-zA-Z]{2})")
_CS_THEN_WORD = re.compile(r"(\\[a-zA-Z]{2,}) +(?=[A-Za-z])")
_plain = None


def latex_to_plain(s: str) -> str:
    r"""Approximate rendered text for a LaTeX snippet (for fuzzy matching only).

    Word boundaries are kept: a control word never fuses the words around it.
    `strict_latex_spaces=False` keeps the space after a control word, which
    TeX drops in text but which separates tokens in math ("\log p")."""
    global _plain
    s = _DROP_CMDS.sub(" ", s)
    s = _SPACE_CMDS.sub(" ", s)
    s = _GLUED_CS.sub(r"~\\", s)
    s = _CS_THEN_WORD.sub(r"\1~", s)
    try:
        if _plain is None:
            from pylatexenc.latex2text import LatexNodes2Text

            logging.getLogger("pylatexenc").setLevel(logging.ERROR)
            _plain = LatexNodes2Text(math_mode="text", strict_latex_spaces=False)
        out = _plain.latex_to_text(s)
    except Exception:  # noqa: BLE001 - pylatexenc chokes on odd input; fall back to regex
        out = re.sub(r"\\[a-zA-Z@]+\*?|[{}$^_&~]", " ", s)
    return normalize(out)


# ------------------------------------------------------------ anchor finders


def _right_aligned(page: Page, bbox: BBox) -> bool:
    return any(
        abs(ln.bbox[2] - bbox[2]) <= 15 and ln.bbox[0] < bbox[0] - 100
        for ln in page.long_lines
    )


def find_equation_number(
    pages: list[Page], number: str
) -> list[tuple[int, BBox, float]]:
    """(page, bbox of "(N)", score) for spans that look like a printed equation number."""
    target = "(" + re.sub(r"[$\s]", "", number) + ")"
    out = []
    for page in pages:
        for ln in page.lines:
            text, bbox = ln.spans[-1]
            if text.strip() != target:
                continue
            if len(ln.spans) > 1:
                prev_text, prev_box = ln.spans[-2]
                # glued to words ("Eq. (7)") is a reference; glued to the "." or ","
                # that ends a display (IPO) is fine
                last_token = prev_text.split()[-1] if prev_text.split() else ""
                if bbox[0] - prev_box[2] < 20 and re.search(r"[A-Za-z0-9]", last_token):
                    continue
            out.append((page.number, bbox, 1.0 if _right_aligned(page, bbox) else 0.7))
    return out


def _equation_bbox(page: Page, anchor: BBox) -> BBox:
    """Grow a band around the number over adjacent non-prose lines in its column."""
    same_col = [ln for ln in page.long_lines if abs(ln.bbox[2] - anchor[2]) <= 15]
    col_left = min((ln.bbox[0] for ln in same_col), default=0.0)
    y0, y1 = anchor[1] - 3, anchor[3] + 3
    included: list[BBox] = [anchor]
    for _ in range(4):
        grew = False
        for ln in page.lines:
            b = ln.bbox
            if b in included or len(ln.text) >= PROSE_CHARS:
                continue
            if b[0] < col_left - 5 or b[2] > anchor[2] + 5:
                continue
            if b[3] > y0 and b[1] < y1 and max(y1, b[3]) - min(y0, b[1]) <= 150:
                included.append(b)
                y0, y1 = min(y0, b[1]), max(y1, b[3])
                grew = True
        if not grew:
            break
    u = _union(included)
    return (u[0], y0, u[2], y1)


# "Figure 3:", "Table 2.", "Figure 1 |" (DeepSeek), "Figure 1 We show" (CAI, no punctuation)
_CAPTION_ROW = re.compile(
    r"^(figure|fig\.|table)\s*([a-z]?\d+(?:\.\d+)?)(?![\d])\s*([:.|])?", re.IGNORECASE
)


@dataclass
class CaptionRow:
    kind: str  # printed kind: "figure" | "table"
    number: str
    page: Page
    row: Row
    head: str  # matched "Figure 3:" prefix
    punct: bool  # followed by ":" / "." / "|"


def caption_rows(pages: list[Page]) -> list[CaptionRow]:
    """Rows that start a printed caption. Without ":" / "." / "|" the "Figure N"
    must stand alone as a line or span (CAI); otherwise it is prose like
    "Table 5 shows"."""
    out = []
    for page in pages:
        for row in page.rows:
            m = _CAPTION_ROW.match(row.text)
            if not m:
                continue
            if not m.group(3):
                first = row.lines[0]
                alone = {first.text.strip(), first.spans[0][0].strip()}
                if not any(_CAPTION_ROW.fullmatch(x) for x in alone):
                    continue
            kind = "table" if m.group(1).lower() == "table" else "figure"
            out.append(
                CaptionRow(kind, m.group(2), page, row, m.group(0), bool(m.group(3)))
            )
    return out


def find_caption(
    captions: list[CaptionRow], printed_kind: str, number: str, caption_plain: str
) -> list[tuple[int, Row, float]]:
    out = []
    want = caption_plain[:100]
    for c in captions:
        if c.kind != printed_kind or c.number.lower() != number.lower():
            continue
        after = c.page.text[c.row.offset + len(normalize(c.head)) :][: len(want) + 200]
        sim = fuzz.partial_ratio(want, after) / 100 if len(want) >= 10 else 0.5
        base = 0.5 if c.punct else 0.4
        out.append((c.page.number, c.row, round(min(1.0, base + 0.5 * sim), 3)))
    return out


def _float_bbox(page: Page, cap: Row) -> BBox:
    """Caption block plus the graphics/non-prose rows on its closer side."""
    cap_box = cap.lines[0].block
    items: list[BBox] = [
        r.bbox for r in page.rows if not r.prose and r.bbox[1] >= 0
    ] + list(page.graphics)
    items = [
        b
        for b in items
        if _hoverlap(b, cap_box) and not (b[1] >= cap_box[1] and b[3] <= cap_box[3])
    ]
    prose = [r.bbox for r in page.rows if r.prose and _hoverlap(r.bbox, cap_box)]
    top = max((b[3] for b in prose if b[3] <= cap_box[1] + 1), default=0.0)
    bottom = min((b[1] for b in prose if b[1] >= cap_box[3] - 1), default=page.height)
    above = [b for b in items if b[1] >= top - 1 and b[3] <= cap_box[1] + 2]
    below = [b for b in items if b[1] >= cap_box[3] - 2 and b[3] <= bottom + 1]
    gap_above = min((cap_box[1] - b[3] for b in above), default=float("inf"))
    gap_below = min((b[1] - cap_box[3] for b in below), default=float("inf"))
    side = above if gap_above <= gap_below else below
    return _union([cap_box, *side])


def _nospace(s: str) -> str:
    return re.sub(r"\s+", "", s)


def find_heading(
    pages: list[Page], number: str | None, title: str
) -> list[tuple[int, Row, float]]:
    want = latex_to_plain(title)
    if len(want) < 3:
        return []
    # some PDFs drop inter-word spaces ("Existenceanduniqueness", IPO): compare without them
    want_ns = _nospace(want)
    out = []
    for page in pages:
        for k, row in enumerate(page.rows):
            t = normalize(row.text)
            if number:
                # "3 Preliminaries", "3.1 ...", "1.Introduction" (DeepSeek), "Appendix A ..."
                m = re.match(
                    rf"^(?:appendix\s+)?{re.escape(number.lower())}(?![\d.]\d)\.?\s*(.*)$",
                    t,
                )
                if not m:
                    continue
                rest = _nospace(m.group(1))
                sim = fuzz.ratio(rest[: len(want_ns) + 3], want_ns)
                if sim < 75 and k + 1 < len(
                    page.rows
                ):  # title wrapped onto the next row
                    rest2 = rest + _nospace(normalize(page.rows[k + 1].text))
                    sim = max(sim, fuzz.ratio(rest2[: len(want_ns) + 3], want_ns))
                if sim >= 75:
                    toc = 0.5 if page.toc else 1.0
                    out.append((page.number, row, round(toc * sim / 100, 3)))
            else:
                sim = fuzz.ratio(_nospace(t), want_ns)
                if sim >= 85:
                    toc = 0.5 if page.toc else 1.0
                    out.append((page.number, row, round(toc * 0.9 * sim / 100, 3)))
    return out


def _math_sig(s: str) -> str:
    """Letters, digits and Greek only: survives PDF math extraction's spacing."""
    return re.sub(r"[^0-9a-zα-ω]", "", s.lower())


def fuzzy_pages(
    pages: list[Page], needles: list[str], cap: float = 0.9
) -> list[Candidate]:
    """Score each page by the best partial match of any needle (>= 25 chars).
    Spaces are ignored on both sides: some PDFs lose inter-word spaces (IPO)."""
    needles = [_nospace(n) for n in needles]
    needles = [n for n in needles if len(n) >= 25]
    if not needles:
        return []
    out = []
    for page in pages:
        best = max(fuzz.partial_ratio(n, page.text_ns) for n in needles) / 100
        if best >= 0.6:
            out.append(
                Candidate(
                    page=page.number, score=round(cap * best, 3), method="fuzzy_text"
                )
            )
    return sorted(out, key=lambda c: -c.score)[:MAX_CANDIDATES]


# ------------------------------------------------------------------ objects


@dataclass
class _Obj:
    id: str
    kind: ObjKind
    label: str
    offset: int
    flow: bool  # sections and equations follow text order; floats may drift
    cands: list[Candidate]
    float_order: tuple[str, int] | None = (
        None  # (printed kind, number) for numbered floats
    )


def _best_per_page(cands: list[Candidate]) -> list[Candidate]:
    by_page: dict[int, Candidate] = {}
    for c in cands:
        if c.page not in by_page or c.score > by_page[c.page].score:
            by_page[c.page] = c
    return sorted(by_page.values(), key=lambda c: (-c.score, c.page))


def _equation_obj(eq, pages: list[Page]) -> _Obj:  # type: ignore[no-untyped-def]
    cands: list[Candidate] = []
    if eq.numbers:
        hits: dict[int, list[tuple[BBox, float]]] = {}
        for n in eq.numbers:
            for page_no, bbox, score in find_equation_number(pages, n.number):
                hits.setdefault(page_no, []).append((bbox, score))
        for page_no, hs in hits.items():
            page = pages[page_no - 1]
            box = _union([_equation_bbox(page, b) for b, _ in hs])
            cands.append(
                Candidate(
                    page=page_no,
                    score=max(s for _, s in hs),
                    method="number_anchor",
                    bbox=[round(x, 1) for x in box],
                )
            )
    if not cands:
        before = latex_to_plain(eq.context_before)[-120:]
        after = latex_to_plain(eq.context_after)[:120]
        cands = fuzzy_pages(pages, [before, after])
        sig = _math_sig(latex_to_plain(eq.latex_expanded))[:80]
        if len(sig) >= 20 and cands:
            # The prose around an equation often straddles a page break; the
            # equation's own symbols decide between the pages.
            for c in cands:
                m = fuzz.partial_ratio(sig, pages[c.page - 1].math_sig) / 100
                c.score = round(0.9 * (0.5 * c.score / 0.9 + 0.5 * m), 3)
            cands.sort(key=lambda c: -c.score)
    label = f"eq ({eq.number})" if eq.number else f"{eq.id} {eq.env} (unnumbered)"
    return _Obj(eq.id, "equation", label, eq.offset, True, _best_per_page(cands))


def _float_obj(f, kind: ObjKind, pages: list[Page], captions: list[CaptionRow]) -> _Obj:  # type: ignore[no-untyped-def]
    cands: list[Candidate] = []
    cap_plain = latex_to_plain(f.caption_expanded or "")
    if f.printed_kind and f.number:
        for page_no, row, score in find_caption(
            captions, f.printed_kind, f.number, cap_plain
        ):
            box = _float_bbox(pages[page_no - 1], row)
            cands.append(
                Candidate(
                    page=page_no,
                    score=score,
                    method="caption_anchor",
                    bbox=[round(x, 1) for x in box],
                )
            )
    if not cands:
        needles = [cap_plain[:150]]
        if kind == "table":
            raw = getattr(f, "latex_raw", "")
            if f.env.startswith(
                "longtable"
            ):  # drop the {p{.2\textwidth} ...} column spec
                raw = re.sub(r"^\s*\{(?:[^{}]|\{[^{}]*\})*\}", "", raw)
            needles.append(latex_to_plain(raw)[:150])
        cands = fuzzy_pages(pages, needles, cap=0.8)
    if f.printed_kind and f.number:
        label = f"{f.printed_kind.capitalize()} {f.number}"
        if f.printed_kind != kind:
            label += f" (stored as {kind})"
    else:
        label = f"{f.id} uncaptioned {f.env}"
    flow = f.env.startswith(
        "longtable"
    )  # longtable breaks across pages in the text flow
    obj = _Obj(f.id, kind, label, f.offset, flow, _best_per_page(cands))
    if f.printed_kind and f.number and f.number.isdigit() and not flow:
        obj.float_order = (f.printed_kind, int(f.number))
    return obj


def _section_obj(sec, pages: list[Page], macros) -> _Obj:  # type: ignore[no-untyped-def]
    title = expand(sec.title, macros, WarningSink())
    cands = [
        Candidate(
            page=p,
            score=s,
            method="heading_anchor",
            bbox=[round(x, 1) for x in row.bbox],
        )
        for p, row, s in find_heading(pages, sec.number, title)
    ]
    label = f"§{sec.number + ' ' if sec.number else ''}{latex_to_plain(title)}"[:60]
    return _Obj(sec.id, "section", label, sec.offset, True, _best_per_page(cands))


# --------------------------------------------------------------- resolution


def _scores(o: _Obj) -> dict[int, float]:
    return {c.page: c.score for c in o.cands}


def _order_dp(flow: list[_Obj], n_pages: int) -> list[tuple[int | None, float, float]]:
    """Jointly place flow objects so pages never decrease, maximising total score.

    Returns per object (page or None if skipped, best total, best alternative
    total). Uses forward/backward max-marginals: F[i][p] is the best score of
    objects before i with last page <= p, B[i][p] of objects from i on with first
    page >= p. The alternative is the best total with this object on another page
    or skipped, so (best - alternative) measures how much order supports the pick.
    """
    n, pages = len(flow), range(1, n_pages + 1)
    sc = [_scores(o) for o in flow]
    fwd = [[0.0] * (n_pages + 2) for _ in range(n + 1)]
    for i in range(n):
        row = fwd[i][:]
        for q, v in sc[i].items():
            row[q] = max(row[q], fwd[i][q] + v)
        for p in pages:  # prefix max: "last page <= p"
            row[p] = max(row[p], row[p - 1])
        fwd[i + 1] = row
    bwd = [[0.0] * (n_pages + 2) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        row = bwd[i + 1][:]
        for q, v in sc[i].items():
            row[q] = max(row[q], bwd[i + 1][q] + v)
        for p in range(n_pages, 0, -1):  # suffix max: "first page >= p"
            row[p] = max(row[p], row[p + 1])
        bwd[i] = row
    out: list[tuple[int | None, float, float]] = []
    for i in range(n):
        skip = max(fwd[i][p] + bwd[i + 1][p] for p in pages)
        options = sorted(
            ((fwd[i][q] + v + bwd[i + 1][q], q) for q, v in sc[i].items()), reverse=True
        )
        if not options or options[0][0] <= skip + 1e-9:
            out.append((None, skip, options[0][0] if options else skip))
            continue
        best, page = options[0]
        alt = max([skip] + [t for t, q in options[1:] if q != page])
        out.append((page, best, alt))
    return out


def _split_repeated_headings(objs: list[_Obj]) -> None:
    """Sections with the same title (Christiano's two "giving feedback" blocks)
    all match the same rows; when there are exactly as many rows as sections,
    hand them out in document order."""
    groups: dict[tuple[str, tuple[int, ...]], list[_Obj]] = {}
    for o in objs:
        if o.kind == "section" and len(o.cands) > 1:
            key = (o.label, tuple(sorted(c.page for c in o.cands)))
            groups.setdefault(key, []).append(o)
    for (_, pages), group in groups.items():
        if len(group) == len(pages) > 1:
            for o, page in zip(group, pages, strict=True):
                o.cands = [c for c in o.cands if c.page == page]


def _conf(score: float, best: float, alt: float) -> float:
    """Candidate score, discounted unless order-consistent alternatives are worse
    by at least 0.3 (in summed-score units)."""
    return score * max(0.0, min(1.0, (best - alt) / 0.3))


def resolve(objs: list[_Obj], n_pages: int) -> tuple[dict[str, Located], int]:
    objs = sorted(objs, key=lambda o: o.offset)
    _split_repeated_headings(objs)
    flow = [o for o in objs if o.flow]
    placed = dict(zip((o.id for o in flow), _order_dp(flow, n_pages), strict=True))
    violations = sum(
        1
        for o in flow
        if placed[o.id][0] is None and o.cands and o.cands[0].score >= 0.9
    )
    fixed = [(o.offset, placed[o.id][0]) for o in flow if placed[o.id][0] is not None]
    f_offsets = [x for x, _ in fixed]
    f_pages = [p for _, p in fixed]

    def bounds(o: _Obj) -> tuple[int, int]:
        k = bisect.bisect_left(f_offsets, o.offset)
        lo = f_pages[k - 1] if k > 0 else 1
        nxt = k + 1 if k < len(f_offsets) and f_offsets[k] == o.offset else k
        return lo, f_pages[nxt] if nxt < len(f_pages) else n_pages

    # Numbered floats: never before the text that precedes them, and within one
    # printed kind, pages follow the printed numbers. Same DP as the flow.
    float_placed: dict[str, tuple[int | None, float, float]] = {}
    for kind in ("figure", "table"):
        seq = sorted(
            (o for o in objs if o.float_order and o.float_order[0] == kind),
            key=lambda o: o.float_order,  # type: ignore[arg-type,return-value]
        )
        for o in seq:
            lo = bounds(o)[0]
            o.cands = [c for c in o.cands if c.page >= lo] or o.cands
        float_placed.update(
            zip((o.id for o in seq), _order_dp(seq, n_pages), strict=True)
        )

    out: dict[str, Located] = {}
    for o in objs:
        k = bisect.bisect_left(f_offsets, o.offset)
        lo = f_pages[k - 1] if k > 0 else 1
        nxt = k + 1 if k < len(f_offsets) and f_offsets[k] == o.offset else k
        hi = f_pages[nxt] if nxt < len(f_pages) else n_pages
        base = {"kind": o.kind, "label": o.label}
        by_page = {c.page: c for c in o.cands}

        dp = placed.get(o.id) or float_placed.get(o.id)
        unique_caption = (
            not o.flow
            and len(o.cands) == 1
            and o.cands[0].method == "caption_anchor"
            and o.cands[0].score >= 0.9
        )
        if unique_caption:
            # one strong caption match is decisive even if printed order looks off
            # (SimPO prints Table 8 on p18, before Table 7 on p19)
            c = o.cands[0]
            conf, page, bbox, method = c.score, c.page, c.bbox, c.method
        elif dp is not None and dp[0] is not None:
            page, best, alt = dp
            c = by_page[page]
            conf = _conf(c.score, best, alt)
            page, bbox, method = c.page, c.bbox, c.method
        elif not o.flow and (in_range := [c for c in o.cands if c.page >= lo]):
            # floats: only a lower bound (they drift forward, never backward)
            best_c = in_range[0]
            second = max(
                (c.score for c in o.cands if c.page != best_c.page), default=0.0
            )
            conf = _conf(best_c.score, best_c.score, second)
            page, bbox, method = best_c.page, best_c.bbox, best_c.method
        elif o.cands:  # candidates exist but contradict document order
            c = o.cands[0]
            conf, page, bbox, method = c.score * 0.3, c.page, c.bbox, c.method
        elif o.flow and lo == hi:
            conf, page, bbox, method = 0.6, lo, None, "neighbors"
        else:
            conf, page, bbox, method = 0.0, None, None, "none"
        conf = round(conf, 3)
        cands = o.cands[:MAX_CANDIDATES]
        if not cands and conf < HIGH_CONFIDENCE:
            span = range(lo, min(hi, lo + MAX_CANDIDATES - 1) + 1)
            cands = [Candidate(page=p, score=0.0, method="neighbors") for p in span]
        out[o.id] = Located(
            **base,
            page=page,
            bbox=bbox,
            method=method,
            confidence=conf,
            candidates=cands if conf < HIGH_CONFIDENCE else [],
        )
    return out, violations


def locate_paper(
    parsed: ParsedPaper, pdf_path: Path, pdf_sha256: str | None
) -> LocatedPaper:
    return locate_pages(parsed, load_pdf(pdf_path), pdf_sha256)


def locate_pages(
    parsed: ParsedPaper, pages: list[Page], pdf_sha256: str | None
) -> LocatedPaper:
    objs = [_equation_obj(e, pages) for e in parsed.equations]
    captions = caption_rows(pages)
    objs += [_float_obj(f, "figure", pages, captions) for f in parsed.figures]
    objs += [_float_obj(t, "table", pages, captions) for t in parsed.tables]
    objs += [_section_obj(s, pages, parsed.macros) for s in parsed.sections]
    located, violations = resolve(objs, len(pages))

    by_method: dict[str, int] = {}
    by_kind: dict[str, list[int]] = {}
    for loc in located.values():
        by_method[loc.method] = by_method.get(loc.method, 0) + 1
        hk = by_kind.setdefault(loc.kind, [0, 0])
        hk[1] += 1
        hk[0] += loc.confidence >= HIGH_CONFIDENCE
    stats = LocateStats(
        n_objects=len(located),
        high_confidence=sum(x.confidence >= HIGH_CONFIDENCE for x in located.values()),
        unlocated=sum(x.page is None for x in located.values()),
        order_violations=violations,
        by_method=dict(sorted(by_method.items())),
        by_kind=by_kind,
    )
    return LocatedPaper(
        arxiv_id=parsed.arxiv_id,
        version=parsed.version,
        parser_version=parsed.parser_version,
        source_sha256=parsed.source_sha256,
        pdf_sha256=pdf_sha256,
        n_pages=len(pages),
        objects=located,
        stats=stats,
    )
