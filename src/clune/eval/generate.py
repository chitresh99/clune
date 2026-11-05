"""Eval question generation from parsed LaTeX (build step 4).

Pipeline per paper:
  1. collect gold *sources*: located objects with confidence >= GOLD_MIN_CONFIDENCE
     (equations, figures, tables) and section paragraphs whose PDF page we can
     pin by fuzzy matching (text questions);
  2. sample a few per question type (deterministic, seeded);
  3. one Gemini call per source writes {question, answer}; responses are cached;
  4. leakage rules and near-duplicate removal run in code (eval/leakage.py);
  5. equation questions get `gold_alternatives`: the same equation in other
     papers (eval/equivalence.py), since retrieving any of them is correct.

Outputs (data/eval/{run}/): questions.jsonl, rejected.jsonl, summary.json.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel
from rapidfuzz import fuzz

from clune import config
from clune.eval import leakage
from clune.eval.equivalence import Match
from clune.eval.llm import GeminiJSON, QuotaExhausted
from clune.ingest.latex_parse import Equation, Figure, ParsedPaper, Table
from clune.ingest.locate import LocatedPaper, Page, _nospace, latex_to_plain
from clune.ingest.manifest import ResolvedPaper

QType = Literal["equation", "paraphrased-math", "figure", "table", "text"]
QTYPES: tuple[QType, ...] = ("equation", "paraphrased-math", "figure", "table", "text")
GEN_VERSION = "2"  # bump when prompts or source selection change

MIN_EQ_CHARS = 30  # skip trivial displays like "x = y"
TEXT_PARA_CHARS = (350, 1600)  # plain-text length of usable paragraphs
TEXT_ANCHOR_CHARS = 120
TEXT_MIN_MATCH = 0.85
SKIP_SECTIONS = re.compile(
    r"acknowledg|author contribution|contributions|broader impact|ethic|reproducib|limitation",
    re.IGNORECASE,
)
# Qualitative examples (sample model outputs, judge verdicts, prompt and
# instruction listings) make poor gold: they are long free text, not values,
# and look alike across papers. Detected from captions and section titles.
QUALITATIVE_CAPTION = re.compile(
    r"^\W*(?:\\textbf\{)?\s*(?:samples?|examples?|an example|illustrative|qualitative|a case study|"
    r"an? [\w-]+ (?:\d+ )?generations? from|unlikelihood samples|sample generations)\b"
    r"|\bsample (?:responses|summaries|generations|outputs|completions)\b"
    r"|\bexamples? (?:of )?(?:responses|outputs|generations|completions|summaries|evaluations|"
    r"comparison|samples|post)\b"
    r"|\bqualitative examples\b|\bcase study\b|\brationales produced\b"
    r"|\b(?:chooses|prefers) \S+ over\b",
    re.IGNORECASE,
)
QUALITATIVE_SECTION = re.compile(
    r"\bsamples\b|\bsample (?:responses|critiques)|\bqualitative\b|\bexample comparison|"
    r"\billustrative (?:user )?prompts\b|\bjudg(?:e)?ments?$|\bprompts?$",
    re.IGNORECASE,
)
# ...but a section that measures judgments ("Validating GPT-4 judgments with
# human judgments") is quantitative.
QUANTITATIVE_SECTION = re.compile(r"validat|agreement|correlat|accuracy", re.IGNORECASE)
MIN_TABLE_DIGIT_DENSITY = 0.01  # digits per character of table LaTeX; below = prose/prompt listing
ANSWER_IN_CAPTION_MIN = 0.7  # share of the answer's content words found in the caption
_STOP = frozenset(
    ["the", "a", "an", "of", "to", "in", "on", "for", "and", "or", "with", "by", "is", "are", "was", "were", "be", "been", "that", "this", "these", "those", "it", "its", "as", "at", "from", "than", "then", "into", "over", "under", "between", "across", "while", "when", "which", "what", "how", "does", "do", "did", "not", "no", "more", "less", "most", "least", "both", "each", "all", "any", "per", "vs", "versus"]
)


def is_qualitative(caption: str | None, section_title: str | None) -> bool:
    title = section_title or ""
    return bool(
        QUALITATIVE_CAPTION.search(caption or "")
        or (QUALITATIVE_SECTION.search(title) and not QUANTITATIVE_SECTION.search(title))
    )


def caption_overlap(answer: str, caption: str) -> float:
    """Share of the answer's content words (crudely de-pluralized) present in the caption."""

    def words(t: str) -> set[str]:
        ws = re.findall(r"[a-z0-9][a-z0-9.\-]*[a-z0-9]|[a-z0-9]", t.lower())
        return {w.rstrip("s") if len(w) > 3 else w for w in ws if w not in _STOP}

    a = words(answer)
    if not a:
        return 0.0
    return round(len(a & words(caption)) / len(a), 3)


class GoldAlt(BaseModel):
    """Another object that answers an equation question equally well."""

    paper_id: str
    object_id: str
    page: int | None  # None if locate could not place it
    confidence: float  # its locate confidence
    match: str  # "exact" | "fuzzy" (see eval/equivalence.py)


class Question(BaseModel):
    id: str
    type: QType
    question: str
    answer: str  # short gold answer
    paper_id: str
    page: int  # 1-based physical PDF page
    object_id: str  # "eq-0007", "fig-003", "tab-002", or "sec-004" for text
    object_label: str  # what the PDF prints, e.g. "eq (4)", "Figure 3", "§4 ..."
    answer_latex: str | None = None  # equation types: the gold equation
    bbox: list[float] | None = None
    locate_method: str
    locate_confidence: float
    paragraph: int | None = None  # text questions: paragraph index in the section
    # equation types: the same equation elsewhere in the corpus (other papers, and
    # restatements in the same paper)
    gold_alternatives: list[GoldAlt] = []
    # figure questions: is the gold answer readable from the caption alone?
    answer_in_caption: bool | None = None
    answer_caption_overlap: float | None = None
    model: str
    gen_version: str
    cache_key: str


@dataclass
class Source:
    qtype: QType
    paper_id: str
    object_id: str
    label: str
    page: int
    bbox: list[float] | None
    method: str
    confidence: float
    fields: dict[str, str]  # prompt inputs, already masked
    answer_latex: str | None = None
    paragraph: int | None = None
    caption_plain: str | None = None  # figures: unmasked caption text, for answer_in_caption
    alternatives: list[Match] = field(default_factory=list)


@dataclass
class Rejection:
    source: str  # paper#object/type
    question: str
    answer: str
    reasons: list[str]
    detail: str = ""


@dataclass
class RunReport:
    sources_available: dict[str, dict[str, int]] = field(default_factory=dict)
    attempted: Counter[str] = field(default_factory=Counter)
    accepted: Counter[str] = field(default_factory=Counter)
    rejected_by_rule: Counter[str] = field(default_factory=Counter)
    rejected_by_type: Counter[str] = field(default_factory=Counter)
    rejected_total: int = 0
    skipped_sources: dict[str, Counter[str]] = field(default_factory=dict)
    alternatives: dict[str, dict[str, int]] = field(default_factory=dict)
    not_generated: int = 0  # sources left when the API quota ran out


# ------------------------------------------------------------------ helpers


def _mask(s: str | None, names: list[str]) -> str:
    """Replace the paper's own method names with a neutral placeholder."""
    s = s or ""
    for n in sorted(names, key=len, reverse=True):
        s = leakage.name_pattern(n).sub(leakage.MASK, s)
    return s


def _clip(s: str, n: int) -> str:
    return s if len(s) <= n else s[:n] + " ..."


_REF = re.compile(r"\\[a-zA-Z]*ref\*?\{([^}]*)\}")


def _paragraphs(text: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]


def _ref_context(parsed: ParsedPaper, labels: list[str], limit: int = 2) -> str:
    """Paragraphs that \\ref one of these labels (how the paper discusses a float)."""
    want = set(labels)
    if not want:
        return ""
    out: list[str] = []
    for sec in parsed.sections:
        for para in _paragraphs(sec.text):
            refs = {x.strip() for m in _REF.finditer(para) for x in m.group(1).split(",")}
            if refs & want and "\\begin{" not in para[:20]:
                out.append(_clip(para, 900))
                if len(out) >= limit:
                    return "\n\n".join(out)
    return "\n\n".join(out)


def _gold(located: LocatedPaper, oid: str) -> tuple[int, list[float] | None, str, float] | None:
    o = located.objects.get(oid)
    if o is None or o.page is None or o.confidence < config.GOLD_MIN_CONFIDENCE:
        return None
    return o.page, o.bbox, o.method, o.confidence


def _float_label(f: Figure | Table) -> str:
    if f.printed_kind and f.number:
        return f"{f.printed_kind.capitalize()} {f.number}"
    return f"uncaptioned {f.printed_kind or 'float'}"


# ------------------------------------------------------------------ sources


def equation_sources(parsed: ParsedPaper, located: LocatedPaper, own: list[str]) -> list[Source]:
    out = []
    for eq in parsed.equations:
        if eq.labels and not eq.numbers:  # label on a starred env: unreliable gold
            continue
        if len(eq.latex_expanded) < MIN_EQ_CHARS:
            continue
        g = _gold(located, eq.id)
        if g is None:
            continue
        out.append(_eq_source(parsed, eq, g, own))
    return out


def _eq_source(parsed: ParsedPaper, eq: Equation, g: Any, own: list[str]) -> Source:
    page, bbox, method, conf = g
    return Source(
        qtype="equation",
        paper_id=parsed.arxiv_id,
        object_id=eq.id,
        label=f"eq ({eq.number})" if eq.number else "unnumbered equation",
        page=page,
        bbox=bbox,
        method=method,
        confidence=conf,
        fields={
            "section": _mask(eq.section_title, own),
            "context_before": _mask(eq.context_before[-700:], own),
            "equation": _mask(eq.latex_expanded, own),
            "context_after": _mask(eq.context_after[:500], own),
        },
        answer_latex=eq.latex_expanded,
    )


def figure_sources(parsed: ParsedPaper, located: LocatedPaper, own: list[str]) -> list[Source]:
    out = []
    for f in parsed.figures:
        if not f.graphics and not f.has_tikz and not f.subfigures:  # text-only box
            continue
        if not f.caption_expanded:
            continue
        g = _gold(located, f.id)
        if g is None:
            continue
        subs = "\n".join(
            f"- {s.caption_expanded}" for s in f.subfigures if s.caption_expanded
        )
        page, bbox, method, conf = g
        caption_plain = latex_to_plain(f.caption_expanded + " " + subs)
        out.append(
            Source(
                "figure",
                parsed.arxiv_id,
                f.id,
                _float_label(f),
                page,
                bbox,
                method,
                conf,
                {
                    "section": _mask(f.section_title, own),
                    "caption": _mask(f.caption_expanded, own),
                    "subfigure_captions": _mask(subs, own),
                    "discussion": _mask(_ref_context(parsed, f.labels), own),
                },
                caption_plain=caption_plain,
            )
        )
    return out


def table_sources(
    parsed: ParsedPaper, located: LocatedPaper, own: list[str], skipped: Counter[str]
) -> list[Source]:
    out = []
    for t in parsed.tables:
        if is_qualitative(t.caption_expanded, t.section_title):
            skipped["qualitative_table"] += 1
            continue
        digits = len(re.findall(r"\d", t.latex_raw))
        if digits < 6 or digits / max(1, len(t.latex_raw)) < MIN_TABLE_DIGIT_DENSITY:
            skipped["non_numeric_table"] += 1  # prompts, instructions, prose cells
            continue
        g = _gold(located, t.id)
        if g is None:
            continue
        page, bbox, method, conf = g
        out.append(
            Source(
                "table",
                parsed.arxiv_id,
                t.id,
                _float_label(t),
                page,
                bbox,
                method,
                conf,
                {
                    "section": _mask(t.section_title, own),
                    "caption": _mask(t.caption_expanded, own),
                    "table_latex": _mask(_clip(t.latex_raw, 3500), own),
                    "discussion": _mask(_ref_context(parsed, t.labels, limit=1), own),
                },
            )
        )
    return out


def _page_of(pages: list[Page], lo: int, hi: int, plain: str) -> tuple[int, float] | None:
    """Pin a paragraph to one page: its start and end must both match on the
    same page, clearly better than any other page in [lo, hi]."""
    ns = _nospace(plain)
    if len(ns) < 2 * TEXT_ANCHOR_CHARS:
        return None
    heads, tails = ns[:TEXT_ANCHOR_CHARS], ns[-TEXT_ANCHOR_CHARS:]
    scores = []
    for p in pages[lo - 1 : hi]:
        s = min(fuzz.partial_ratio(heads, p.text_ns), fuzz.partial_ratio(tails, p.text_ns)) / 100
        scores.append((s, p.number))
    if not scores:
        return None
    scores.sort(reverse=True)
    best, page = scores[0]
    second = scores[1][0] if len(scores) > 1 else 0.0
    if best < TEXT_MIN_MATCH or best - second < 0.1:
        return None
    return page, round(best, 3)


def text_sources(
    parsed: ParsedPaper,
    located: LocatedPaper,
    pages: list[Page],
    own: list[str],
    skipped: Counter[str],
) -> list[Source]:
    out = []
    secs = parsed.sections
    for i, sec in enumerate(secs):
        if SKIP_SECTIONS.search(sec.title):
            continue
        if is_qualitative(None, sec.title):
            skipped["qualitative_section"] += 1
            continue
        g = _gold(located, sec.id)
        if g is None:
            continue
        lo = g[0]
        hi = len(pages)
        for nxt in secs[i + 1 :]:
            gn = _gold(located, nxt.id)
            if gn is not None:
                hi = max(lo, gn[0])
                break
        for k, para in enumerate(_paragraphs(sec.text)):
            if para.startswith("\\begin") or para.count("$") > 12 or "\\item" in para:
                continue
            plain = latex_to_plain(para)
            if not TEXT_PARA_CHARS[0] <= len(plain) <= TEXT_PARA_CHARS[1]:
                continue
            hit = _page_of(pages, lo, hi, plain)
            if hit is None:
                continue
            page, conf = hit
            out.append(
                Source(
                    "text",
                    parsed.arxiv_id,
                    sec.id,
                    f"§{sec.number or ''} {sec.title}".strip(),
                    page,
                    None,
                    "fuzzy_text",
                    conf,
                    {"section": _mask(sec.title, own), "paragraph": _mask(para, own)},
                    paragraph=k,
                )
            )
    return out


def collect_sources(
    parsed: ParsedPaper,
    located: LocatedPaper,
    pages: list[Page],
    own: list[str],
    equivalents: dict[tuple[str, str], list[Match]] | None = None,
    skipped: Counter[str] | None = None,
) -> dict[QType, list[Source]]:
    skipped = Counter() if skipped is None else skipped
    eqs = equation_sources(parsed, located, own)
    for e in eqs:
        e.alternatives = list((equivalents or {}).get((e.paper_id, e.object_id), []))
    return {
        "equation": eqs,
        "paraphrased-math": eqs,  # same pool; sampling keeps the two types disjoint
        "figure": figure_sources(parsed, located, own),
        "table": table_sources(parsed, located, own, skipped),
        "text": text_sources(parsed, located, pages, own, skipped),
    }


def other_papers(src: Source) -> int:
    """How many other papers contain an equivalent of this equation."""
    return len({m.other.paper_id for m in src.alternatives} - {src.paper_id})


def sample(pools: dict[QType, list[Source]], per_type: int, seed: int, paper: str) -> list[Source]:
    """Deterministic per-type sample. Equation types are weighted toward equations
    unique to one paper (weight 1 / (1 + other papers that share it)), using
    Efraimidis-Spirakis keys u^(1/w); other types are a plain seeded shuffle."""
    chosen: list[Source] = []
    used_eq: set[str] = set()
    for qt in QTYPES:
        pool = list(pools[qt])
        rng = random.Random(f"{seed}:{paper}:{qt}")
        if qt in ("equation", "paraphrased-math"):
            keys = {id(s): rng.random() ** (1 + other_papers(s)) for s in pool}
            pool.sort(key=lambda s: -keys[id(s)])
        else:
            rng.shuffle(pool)
        if qt == "paraphrased-math":
            pool = [s for s in pool if s.object_id not in used_eq]
        picked = pool[:per_type]
        if qt == "equation":
            used_eq = {s.object_id for s in picked}
        chosen += [replace(s, qtype=qt) for s in picked]
    return chosen


# ------------------------------------------------------------------ prompts

SYSTEM = f"""You write retrieval benchmark questions over a corpus of ~50-80 research papers on \
LLM preference optimization and RLHF (reward modeling, PPO-style RL, DPO-style offline methods, \
AI feedback, ...). A question is shown to a retrieval system that must find the ONE source \
object you are given (an equation, figure, table, or paragraph) somewhere in that corpus.

Rules for every question:
- It must be answerable from the given object, and specific enough to single it out among many \
papers that use similar notation and terminology. Include distinguishing details.
- Never name the paper, its title, its authors, its arXiv id, or any method/model name the paper \
coins. The source text shows the paper's own method as {leakage.MASK}; never write {leakage.MASK} \
or guess the name. Do not name other named methods (PPO, DPO, KTO, IPO, ORPO, SimPO, GRPO, RLAIF, \
InstructGPT, Constitutional AI, ...) either; describe them generically ("a PPO-free offline \
method" is not allowed, "an RL-based fine-tuning baseline" is fine).
- Never cite printed numbers: no "Equation 3", "Figure 2", "Table 1", "Section 4", "(5)", \
"Appendix B". Avoid "this paper", "the authors", "the figure": the reader does not know \
which paper or object you saw.
- Write it like a researcher searching the literature: one sentence, natural, under 45 words.
- "answer" is short: a value, a phrase, or one sentence.
- If the object cannot support a good question of the requested type, set "usable" to false.
Reply with JSON only."""

TYPE_INSTRUCTIONS: dict[QType, str] = {
    "equation": (
        "Write a question asking for this equation by describing what it computes or defines "
        "and the role it plays (e.g. which objective, gradient, bound or closed form, and under "
        "what assumptions). You may refer to quantities in words (\"the reference policy\", "
        "\"the KL coefficient\"). Do not copy LaTeX. The answer is a one-sentence description "
        "of what the equation states."
    ),
    "paraphrased-math": (
        "Write a question that describes the mathematical STRUCTURE of this equation purely in "
        "words, as if you remembered its shape but not its source: the operations involved "
        "(log-sigmoid of a scaled difference of log-ratios, an expectation over pairs, a "
        "normalizing sum, a clipped ratio, ...). Use no symbols, no LaTeX, no Greek letters, "
        "no '=' and no variable names. The answer is a one-sentence plain-language statement "
        "of what the equation says."
    ),
    "figure": (
        "Write a question about what this figure shows: a trend, comparison, or relationship "
        "visible in the plot (or what a diagram depicts), answerable by looking at it. Base it "
        "only on the caption and discussion given. The answer states the finding briefly."
    ),
    "table": (
        "Write a question asking for one specific value in this table, or a specific "
        "comparison between rows/columns (which setting is best, how much higher, ...). "
        "Name the setting precisely (dataset, metric, model size) without naming methods. "
        "The answer is the value(s) or the comparison result, taken from the table."
    ),
    "text": (
        "Write a question answered by a specific claim, finding, definition or detail stated "
        "in this paragraph (not a generic fact found in every paper). The answer is short."
    ),
}

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "usable": {"type": "boolean"},
        "question": {"type": "string"},
        "answer": {"type": "string"},
    },
    "required": ["usable", "question", "answer"],
}


def build_prompt(src: Source) -> str:
    parts = [f"Question type: {src.qtype}", TYPE_INSTRUCTIONS[src.qtype], ""]
    for k, v in src.fields.items():
        if v:
            parts.append(f"<{k}>\n{v}\n</{k}>")
    return "\n".join(parts)


# --------------------------------------------------------------------- run


def paper_facts(paper: ResolvedPaper, all_ids: list[str]) -> leakage.PaperFacts:
    own = list(config.METHOD_NAMES.get(paper.arxiv_id, []))
    other: list[str] = []
    if config.REJECT_OTHER_PAPER_METHODS:
        for pid, names in config.METHOD_NAMES.items():
            if pid != paper.arxiv_id:
                other += [n for n in names if n not in own]
    return leakage.PaperFacts(paper.arxiv_id, paper.title, paper.authors, own, other)


def _qid(src: Source) -> str:
    key = f"{src.paper_id}#{src.object_id}#{src.paragraph}#{src.qtype}"
    return "q-" + hashlib.sha1(key.encode()).hexdigest()[:10]


def generate(
    papers: list[tuple[ResolvedPaper, ParsedPaper, LocatedPaper, list[Page]]],
    llm: GeminiJSON,
    per_type: int,
    seed: int,
    all_ids: list[str],
    equivalents: dict[tuple[str, str], list[Match]] | None = None,
    on_progress: Any = None,
) -> tuple[list[Question], list[Rejection], RunReport]:
    """`equivalents` comes from eval/equivalence.find_equivalents over every LaTeX
    paper in the corpus (not just `papers`), so alternatives can be in any paper."""
    report = RunReport()
    accepted: list[Question] = []
    rejected: list[Rejection] = []
    quota_hit = False
    for paper, parsed, located, pages in papers:
        facts = paper_facts(paper, all_ids)
        skipped: Counter[str] = Counter()
        pools = collect_sources(parsed, located, pages, facts.own_methods, equivalents, skipped)
        report.skipped_sources[paper.arxiv_id] = skipped
        report.sources_available[paper.arxiv_id] = {
            qt: len({(s.object_id, s.paragraph) for s in v}) for qt, v in pools.items()
        }
        eqs = pools["equation"]
        report.alternatives[paper.arxiv_id] = {
            "gold_equations": len(eqs),
            "with_cross_paper_alternative": sum(other_papers(e) > 0 for e in eqs),
            "with_same_paper_restatement_only": sum(
                bool(e.alternatives) and other_papers(e) == 0 for e in eqs
            ),
            "alternative_links": sum(len(e.alternatives) for e in eqs),
        }
        for src in sample(pools, per_type, seed, paper.arxiv_id):
            if quota_hit:
                report.not_generated += 1
                continue
            report.attempted[src.qtype] += 1
            tag = f"{src.paper_id}#{src.object_id}/{src.qtype}"
            try:
                res = llm.call(SYSTEM, build_prompt(src), SCHEMA)
            except QuotaExhausted as e:
                # Stop calling; everything cached so far is kept and a rerun resumes.
                llm.stats.errors.append(str(e))
                quota_hit = True
                report.attempted[src.qtype] -= 1
                report.not_generated += 1
                continue
            if on_progress:
                on_progress(tag, res.cached)
            d = res.data or {}
            q = str(d.get("question") or "").strip()
            a = str(d.get("answer") or "").strip()
            reasons: list[str] = []
            if res.data is None:
                reasons = ["bad_json"]
            elif not d.get("usable", True) or not q:
                reasons = ["unusable"]
            else:
                reasons = leakage.check(q, src.qtype, facts) + leakage.check_answer(a)
            if reasons:
                rejected.append(Rejection(tag, q, a, reasons))
                continue
            in_cap: bool | None = None
            overlap: float | None = None
            if src.qtype == "figure":
                overlap = caption_overlap(a, src.caption_plain or "")
                in_cap = overlap >= ANSWER_IN_CAPTION_MIN
            alts = (
                [
                    GoldAlt(
                        paper_id=m.other.paper_id,
                        object_id=m.other.object_id,
                        page=m.other.page,
                        confidence=m.other.confidence,
                        match=m.method,
                    )
                    for m in src.alternatives
                ]
                if src.qtype in ("equation", "paraphrased-math")
                else []
            )
            accepted.append(
                Question(
                    id=_qid(src),
                    type=src.qtype,
                    question=q,
                    answer=a,
                    paper_id=src.paper_id,
                    page=src.page,
                    object_id=src.object_id,
                    object_label=src.label,
                    answer_latex=src.answer_latex if src.qtype in ("equation", "paraphrased-math") else None,
                    bbox=src.bbox,
                    locate_method=src.method,
                    locate_confidence=src.confidence,
                    paragraph=src.paragraph,
                    gold_alternatives=alts,
                    answer_in_caption=in_cap,
                    answer_caption_overlap=overlap,
                    model=llm.model,
                    gen_version=GEN_VERSION,
                    cache_key=res.key,
                )
            )
    # Near-duplicates across the whole set: keep the first.
    dups = leakage.find_duplicates([q.question for q in accepted])
    keep = []
    for i, q in enumerate(accepted):
        if i in dups:
            j = accepted[dups[i]]
            rejected.append(
                Rejection(
                    f"{q.paper_id}#{q.object_id}/{q.type}", q.question, q.answer,
                    ["duplicate"], detail=f"near-duplicate of {j.id}",
                )
            )
        else:
            keep.append(q)
    for q in keep:
        report.accepted[q.type] += 1
    for r in rejected:
        report.rejected_total += 1
        report.rejected_by_type[r.source.rsplit("/", 1)[1]] += 1
        for reason in r.reasons:
            report.rejected_by_rule[reason] += 1
    return keep, rejected, report


def write_outputs(
    out_dir: Path,
    questions: list[Question],
    rejected: list[Rejection],
    report: RunReport,
    extra: dict[str, Any],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "questions.jsonl").open("w") as f:
        for q in questions:
            f.write(q.model_dump_json() + "\n")
    with (out_dir / "rejected.jsonl").open("w") as f:
        for r in rejected:
            f.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")
    summary = {
        **extra,
        "gen_version": GEN_VERSION,
        "sources_available": report.sources_available,
        "attempted": dict(report.attempted),
        "accepted": dict(report.accepted),
        "rejected_total": report.rejected_total,
        "rejected_by_type": dict(report.rejected_by_type),
        "rejected_by_rule": {
            r: report.rejected_by_rule.get(r, 0) for r in (*leakage.RULES, "unusable", "bad_json")
        },
        "skipped_sources": {k: dict(v) for k, v in report.skipped_sources.items()},
        "equation_alternatives": report.alternatives,
        "figure_answer_in_caption": {
            "yes": sum(q.answer_in_caption is True for q in questions),
            "no": sum(q.answer_in_caption is False for q in questions),
        },
        "not_generated": report.not_generated,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
