"""Find the same equation written in several corpus papers.

The KL-regularized RL objective, the Bradley-Terry model and the closed-form
optimal policy appear in many papers. A question about one of them has several
correct answers, so each equation question stores the equivalents found here
as `gold_alternatives`.

Two equations are equivalent when their canonical token strings are equal
("exact"), or when their right-hand sides use the same multiset of math tokens
(brackets and commas ignored) in a similar order ("fuzzy"). A character-level
fuzzy ratio alone is not enough: DPO's loss and "DPO with a margin" differ by
one gamma and score above 90.

Canonicalization drops layout (spacing, sizing, alignment, fonts, braces) and
expectation subscripts (E_{x~D, y~pi} vs E_{x,y}), and renames notation that
varies between papers without changing meaning: policies (pi_theta, pi^*, pi_r
-> PI; pi_ref -> PIREF; pi_SFT stays distinct), reward models (r_phi, r^* -> R),
preferred and dispreferred responses (y_w, y_1, y^+ -> YW; y_l, y_2, y^- -> YL),
and KL divergence spellings. For the KL-regularized objective it also drops a
leading max_pi, plain (y|x) / (x,y) arguments of policies and rewards, and
treats the coefficient in front of KL (beta in most papers, tau in IPO) as one
symbol.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from rapidfuzz import fuzz

FUZZY_MIN = 80.0  # order similarity on top of equal token multisets
MIN_CANON_CHARS = 25  # shorter equations are too generic to call "the same"

_DROP_CS = re.compile(
    r"\\(?:label|tag)\*?\{[^{}]*\}"
    r"|\\(?:nonumber|notag|displaystyle|textstyle|scriptstyle|limits|nolimits|mathop|"
    r"left|right|middle|bigl|bigr|Bigl|Bigr|biggl|biggr|Biggl|Biggr|bigg|Bigg|big|Big|"
    r"quad|qquad|cdot|underbrace|overbrace|nolinebreak)(?![a-zA-Z])"
    r"|\\begin\{[a-zA-Z*]+\}(?:\{[^{}]*\})?|\\end\{[a-zA-Z*]+\}"
    r"|\\[,;:!> ]|\\\\|[~&]"
)
_FONT = re.compile(
    r"\\(?:text|textrm|textit|textbf|texttt|textsf|mathrm|mathit|mathbf|mathsf|mathtt|"
    r"mathbb|mathcal|mathscr|mathfrak|boldsymbol|bm|operatorname\*?|rm|it|bf|sf|tt)(?![a-zA-Z])"
)
_TOKEN = re.compile(r"\\[a-zA-Z]+|\\.|[A-Za-z]+|\d+|\S")

_POLICY_SUB = r"(?:\\theta|\\phi|\\psi|r|\*|\\star|\\ast)"
_REF = r"(?:ref|\\text\{ref\})"
_SUBS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\\\|"), "| |"),
    (re.compile(r"\\(?:mid|vert|lvert|rvert)\b"), "|"),
    (re.compile(r"\bD (?:_ )?KL\b"), "KL"),
    (re.compile(rf"\\pi [_^] {_REF}\b"), "PIREF"),
    (re.compile(rf"\\pi (?:[_^] {_POLICY_SUB}(?= |$))?"), "PI "),
    (re.compile(rf"(?<![\\\w])r (?:[_^] {_POLICY_SUB}(?= |$))?"), "R "),
    (re.compile(r"(?<![\\\w])y [_^] (?:w|1|c|\+|chosen|win)(?= |$)"), "YW"),
    (re.compile(r"(?<![\\\w])y [_^] (?:l|2|-|rejected|lose)(?= |$)"), "YL"),
    # the objective's optimization prefix, plain arguments, and the KL coefficient
    (re.compile(r"^\\(?:arg ?)?max _ (?:PI|\\theta) "), ""),
    (re.compile(r"\b(PIREF|PI|R) \( (?:[xy.|,] )*?[xy.|,] \)"), r"\1"),
    (re.compile(r"\\(?:beta|tau) KL\b"), "COEF KL"),
]


_EXPECT = re.compile(r"\\mathbb\s*\{\s*E\s*\}\}?|\\mathbb\s*E(?![a-zA-Z])|\\E(?![a-zA-Z])")


def _skip_group(s: str, i: int) -> int:
    """Index after the {group} or single token starting at s[i] (after spaces)."""
    while i < len(s) and s[i] == " ":
        i += 1
    if i < len(s) and s[i] == "{":
        depth = 0
        for j in range(i, len(s)):
            if s[j] == "{" and (j == 0 or s[j - 1] != "\\"):
                depth += 1
            elif s[j] == "}" and s[j - 1] != "\\":
                depth -= 1
                if depth == 0:
                    return j + 1
        return len(s)
    m = re.match(r"\\[a-zA-Z]+|.", s[i:])
    return i + (m.end() if m else 0)


def _drop_expectation_subscripts(s: str) -> str:
    out, i = [], 0
    for m in _EXPECT.finditer(s):
        if m.start() < i:
            continue
        out.append(s[i : m.start()] + " E ")
        j = m.end()
        k = j
        while k < len(s) and s[k] == " ":
            k += 1
        i = _skip_group(s, k + 1) if k < len(s) and s[k] == "_" else j
    out.append(s[i:])
    return "".join(out)


def canonical(latex: str) -> str:
    """Space-separated canonical tokens of an equation."""
    s = _drop_expectation_subscripts(latex)
    s = _DROP_CS.sub(" ", s)
    s = _FONT.sub(" ", s)
    s = s.replace("{", " ").replace("}", " ")
    toks = _TOKEN.findall(s)
    while toks and toks[-1] in {",", ".", ";"}:
        toks.pop()
    out = " ".join(toks)
    for pat, rep in _SUBS:
        out = " ".join(pat.sub(rep, out).split())
    return out


@dataclass(frozen=True)
class EqRef:
    paper_id: str
    object_id: str
    page: int | None
    confidence: float
    canon: str


@dataclass(frozen=True)
class Match:
    other: EqRef
    method: str  # "exact" | "fuzzy"
    score: float


_IGNORE = {"(", ")", "[", "]", ",", "|", "."}


def _rhs(canon: str) -> list[str]:
    toks = canon.split()
    if "=" in toks:
        toks = toks[toks.index("=") + 1 :]
    return [t for t in toks if t not in _IGNORE]


def compare(a: str, b: str) -> tuple[str, float] | None:
    """("exact" | "fuzzy", score) if the canonical forms are equivalent."""
    if a == b:
        return "exact", 100.0
    ra, rb = _rhs(a), _rhs(b)
    if sorted(ra) != sorted(rb):
        return None
    score = fuzz.ratio(" ".join(ra), " ".join(rb))
    return ("fuzzy", round(score, 1)) if score >= FUZZY_MIN else None


def find_equivalents(eqs: list[EqRef]) -> dict[tuple[str, str], list[Match]]:
    """For every equation, the equivalent equations elsewhere (any paper, any object)."""
    usable = [e for e in eqs if len(e.canon) >= MIN_CANON_CHARS]
    out: dict[tuple[str, str], list[Match]] = {(e.paper_id, e.object_id): [] for e in eqs}
    for i, a in enumerate(usable):
        for b in usable[i + 1 :]:
            hit = compare(a.canon, b.canon)
            if hit is None:
                continue
            m, score = hit
            out[(a.paper_id, a.object_id)].append(Match(b, m, score))
            out[(b.paper_id, b.object_id)].append(Match(a, m, score))
    return out
