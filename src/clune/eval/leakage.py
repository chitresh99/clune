"""Post-generation filters for eval questions.

Prompts ask the LLM not to leak the answer's identity, but these checks are
what actually enforces it. Each rule returns a reason string or None; a
question is rejected if any rule fires, and every rule that fires is counted.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass

from rapidfuzz import fuzz

MASK = "[METHOD]"  # placeholder for the paper's own method names in LLM input

RULES = (
    "title",
    "own_method",
    "other_method",
    "author",
    "arxiv_id",
    "printed_number",
    "math_notation",  # paraphrased-math only
    "no_answer",  # the gold answer says the object does not contain one
    "duplicate",
)
_NO_ANSWER = re.compile(
    r"\bnot (?:reported|provided|available|given|specified|stated|mentioned|shown|included)\b"
    r"|^\W*(?:n/?a|none|unknown|-+)\W*$|\bdenoted (?:as|by) ['\"]?-",
    re.IGNORECASE,
)

_ARXIV_ID = re.compile(r"(?<!\d)(?:\d{4}\.\d{4,5}|[a-z\-]+/\d{7})(?:v\d+)?(?!\d)", re.IGNORECASE)
_PRINTED_NUMBER = re.compile(
    r"\b(?:eq(?:uation|n)?s?|fig(?:ure)?s?|tab(?:le)?s?|sec(?:tion)?s?|§|appendix|appendices|"
    r"lemma|theorem|thm|prop(?:osition)?|corollary|definition|algorithm|alg)\.?\s*"
    r"\(?\s*(?:[A-Z]\.?\d|\d)"
    r"|\\(?:eq|auto|c|C)?ref\b|\\label\b"
    r"|(?:^|[\s,;])\(\d+[a-z]?\)",
    re.IGNORECASE,
)
_APPENDIX_LETTER = re.compile(r"\bAppendix\s+[A-Z]\b")
_MATH = re.compile(r"[$\\^_=]|[Ͱ-Ͽ∀-⋿]")
_WORD = re.compile(r"[a-z0-9]+")


def _norm(s: str) -> str:
    return unicodedata.normalize("NFKC", s)


def _words(s: str) -> list[str]:
    return _WORD.findall(_norm(s).lower())


def name_pattern(name: str) -> re.Pattern[str]:
    """Match a method name as a whole word, case-insensitive, allowing
    possessives and hyphenated suffixes ("DPO's", "SimPO-trained")."""
    body = r"\s*".join(re.escape(p) for p in name.split())
    return re.compile(rf"(?<![A-Za-z0-9]){body}(?![a-z0-9])", re.IGNORECASE)


@dataclass
class PaperFacts:
    """What may not appear in a question about this paper."""

    arxiv_id: str
    title: str
    authors: list[str]
    own_methods: list[str]
    other_methods: list[str]  # coined by other corpus papers

    def __post_init__(self) -> None:
        self._own = [name_pattern(n) for n in self.own_methods if n]
        self._other = [(n, name_pattern(n)) for n in self.other_methods if n]
        self._title_words = _words(self.title)
        surnames: set[str] = set()
        for a in self.authors:
            parts = [p for p in re.split(r"[\s.]+", _norm(a)) if p]
            if parts and len(parts[-1]) >= 3:
                surnames.add(parts[-1])
        self._authors = [
            re.compile(rf"(?<![A-Za-z]){re.escape(s)}(?![a-z])") for s in sorted(surnames)
        ]


def title_hit(question: str, title_words: list[str]) -> bool:
    """True if the question contains a run of min(4, len(title)) consecutive
    title words (titles of one word are left to the method-name rules)."""
    n = min(4, len(title_words))
    if n < 2:
        return False
    q = " " + " ".join(_words(question)) + " "
    return any(
        f" {' '.join(title_words[i : i + n])} " in q for i in range(len(title_words) - n + 1)
    )


def check(question: str, qtype: str, facts: PaperFacts) -> list[str]:
    """Return every leakage rule the question violates (empty = accepted)."""
    q = _norm(question)
    out: list[str] = []
    if title_hit(q, facts._title_words):
        out.append("title")
    if MASK.lower() in q.lower() or any(p.search(q) for p in facts._own):
        out.append("own_method")
    if any(p.search(q) for _, p in facts._other):
        out.append("other_method")
    if any(p.search(q) for p in facts._authors) or re.search(r"\bet al\b", q):
        out.append("author")
    if _ARXIV_ID.search(q) or "arxiv" in q.lower():
        out.append("arxiv_id")
    if _PRINTED_NUMBER.search(q) or _APPENDIX_LETTER.search(q):
        out.append("printed_number")
    if qtype == "paraphrased-math" and _MATH.search(q):
        out.append("math_notation")
    return out


def dedup_key(question: str) -> str:
    return " ".join(_words(question))


def find_duplicates(questions: Iterable[str], threshold: float = 90.0) -> dict[int, int]:
    """Map index -> index of an earlier near-identical question."""
    keys: list[str] = []
    dup: dict[int, int] = {}
    for i, q in enumerate(questions):
        k = dedup_key(q)
        for j, prev in enumerate(keys):
            if prev and fuzz.token_sort_ratio(k, prev) >= threshold:
                dup[i] = j
                break
        keys.append("" if i in dup else k)
    return dup


def check_answer(answer: str) -> list[str]:
    """Reject gold answers that are a non-answer ("not reported", "-")."""
    return ["no_answer"] if _NO_ANSWER.search(answer) else []
