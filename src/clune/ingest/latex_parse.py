"""Parse an arXiv LaTeX source tree into structured JSON.

Stages, all string-level (no TeX engine):
  1. flatten: read the main file, strip comments and \\iffalse / comment blocks,
     inline \\input / \\include recursively. Every flattened line remembers its
     (file, line) origin so later stages (synctex page mapping) can point back.
  2. collect_macros: \\newcommand family, \\def with undelimited params,
     \\DeclareMathOperator, \\let.
  3. extract objects from the document body: display equations, figures (with
     subfigures and resolved graphics), tables, sections, abstract.
  4. expand: equations and captions get a macro-expanded copy next to the raw one.

Anything the parser cannot handle is recorded as a warning with a stable code
instead of raising, so a run over the whole corpus always produces output.

Source trees are untrusted: \\input paths are confined to the source root and
total inlined size is capped.
"""

import bisect
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

PARSER_VERSION = "4"

MAX_INPUT_DEPTH = 20
MAX_TOTAL_CHARS = 20_000_000
MAX_EXPANSIONS = 5000
CONTEXT_BEFORE = 700
CONTEXT_AFTER = 500

MATH_ENVS = {
    f"{base}{star}"
    for base in (
        "equation",
        "align",
        "alignat",
        "flalign",
        "gather",
        "multline",
        "eqnarray",
    )
    for star in ("", "*")
} | {"displaymath"}
FIGURE_ENVS = {
    "figure",
    "figure*",
    "wrapfigure",
    "wrapfigure*",
    "SCfigure",
    "SCfigure*",
}
TABLE_ENVS = {
    "table",
    "table*",
    "wraptable",
    "wraptable*",
    "SCtable",
    "SCtable*",
    "longtable",
    "longtable*",
}
SUBFIGURE_ENVS = {"subfigure", "subfigure*"}
VERBATIM_ENVS = {"verbatim", "verbatim*", "lstlisting", "minted", "Verbatim"}
GRAPHIC_EXTS = ("", ".pdf", ".png", ".jpg", ".jpeg", ".eps", ".PDF", ".PNG", ".JPG")
SECTION_LEVELS = {"section": 1, "subsection": 2, "subsubsection": 3}
# Redefinitions of these would change document structure, not content; never expand them.
PROTECTED_MACROS = {
    "begin",
    "end",
    "label",
    "ref",
    "eqref",
    "cite",
    "citep",
    "citet",
    "caption",
    "captionof",
    "section",
    "subsection",
    "subsubsection",
    "paragraph",
    "subparagraph",
    "includegraphics",
    "item",
    "footnote",
    "url",
    "href",
    "input",
    "include",
    "appendix",
    "tag",
    "nonumber",
    "notag",
}


# ------------------------------------------------------------------- models


class ParseWarning(BaseModel):
    code: str
    message: str
    file: str | None = None
    line: int | None = None


class SourceLoc(BaseModel):
    file: str
    line_start: int
    line_end: int


class Macro(BaseModel):
    n_args: int = 0
    default: str | None = None  # default for optional first argument
    body: str
    kind: str
    left: str | None = None  # \DeclarePairedDelimiter only
    right: str | None = None


NumberSource = Literal["auto", "subequations", "tag"]


class EqNumber(BaseModel):
    """One printed equation number. Multi-row environments (align, gather,
    eqnarray) can print several; row is the 0-based row index."""

    number: str
    source: NumberSource
    label: str | None
    row: int


class Equation(BaseModel):
    id: str
    env: str
    labels: list[str]
    latex_raw: str  # body as written, minus \label, \nonumber, \notag
    latex_expanded: str  # macros expanded, also minus \tag, whitespace collapsed
    # Summary of `numbers`: the single number, or "a, b, ..." for multi-row envs.
    number: str | None
    # "none" when unnumbered, "mixed" when rows disagree.
    number_source: NumberSource | Literal["none", "mixed"]
    numbers: list[EqNumber]
    katex_ok: bool | None = None  # filled by a later KaTeX render check
    section_number: str | None
    section_title: str | None
    in_appendix: bool
    context_before: str
    context_after: str
    offset: int  # start in the flattened source; total document order
    loc: SourceLoc


class Graphic(BaseModel):
    path: str  # as written in \includegraphics
    file: str | None  # resolved path relative to source root, None if not found


class SubFigure(BaseModel):
    caption: str | None
    caption_expanded: str | None
    label: str | None
    graphics: list[Graphic]


KindSource = Literal["env", "label"]


class Figure(BaseModel):
    id: str
    env: str
    kind_source: KindSource  # "label" when a fig: label overrode a table env
    # What the PDF prints ("Figure 14"): env/\captionof based, independent of kind.
    printed_kind: Literal["figure", "table"] | None
    number: str | None
    labels: list[str]
    caption: str | None
    caption_expanded: str | None
    graphics: list[Graphic]
    subfigures: list[SubFigure]
    has_tikz: bool
    section_number: str | None
    section_title: str | None
    in_appendix: bool
    offset: int  # start in the flattened source; total document order
    loc: SourceLoc


class Table(BaseModel):
    id: str
    env: str
    kind_source: KindSource  # "label" when a tab: label overrode a figure env
    # What the PDF prints ("Figure 14"): env/\captionof based, independent of kind.
    printed_kind: Literal["figure", "table"] | None
    number: str | None
    labels: list[str]
    caption: str | None
    caption_expanded: str | None
    latex_raw: str
    section_number: str | None
    section_title: str | None
    in_appendix: bool
    offset: int  # start in the flattened source; total document order
    loc: SourceLoc


class Section(BaseModel):
    id: str  # "sec-001", document order
    number: str | None
    title: str
    level: int
    in_appendix: bool
    text: str
    offset: int
    loc: SourceLoc


class ParsedPaper(BaseModel):
    arxiv_id: str
    version: str
    parser_version: str = PARSER_VERSION
    source_sha256: str | None = None
    # "pdf_only": the e-print just wraps a PDF (\includepdf), nothing to extract.
    source_kind: Literal["latex", "pdf_only"] = "latex"
    main_tex: str
    files: list[str]
    abstract: str | None
    macros: dict[str, Macro]
    sections: list[Section]
    equations: list[Equation]
    figures: list[Figure]
    tables: list[Table]
    warnings: list[ParseWarning]

    def warning_counts(self) -> dict[str, int]:
        return dict(sorted(Counter(w.code for w in self.warnings).items()))


@dataclass
class WarningSink:
    items: list[ParseWarning] = field(default_factory=list)

    def add(
        self, code: str, message: str, file: str | None = None, line: int | None = None
    ) -> None:
        self.items.append(
            ParseWarning(code=code, message=message, file=file, line=line)
        )


# ------------------------------------------------------------ low-level scanning


_COMMENT = re.compile(r"(?<!\\)((?:\\\\)*)%.*$", re.MULTILINE)
_CS = re.compile(r"\\([a-zA-Z@]+|.)", re.DOTALL)


def strip_comments(text: str) -> str:
    """Remove % comments, keeping \\% and the line structure."""
    return _COMMENT.sub(r"\1", text)


def _blank_keep_lines(s: str) -> str:
    return "\n" * s.count("\n")


def read_group(s: str, i: int) -> tuple[str, int] | None:
    """If s[i] (after whitespace) opens a {group}, return (content, index after '}')."""
    i = skip_ws(s, i)
    if i >= len(s) or s[i] != "{":
        return None
    depth = 0
    j = i
    while j < len(s):
        c = s[j]
        if c == "\\":
            j += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return s[i + 1 : j], j + 1
        j += 1
    return None


def read_optional(s: str, i: int) -> tuple[str, int] | None:
    """If s[i] (after whitespace) opens a [bracket] argument, return (content, end)."""
    i = skip_ws(s, i)
    if i >= len(s) or s[i] != "[":
        return None
    depth = 0
    j = i + 1
    while j < len(s):
        c = s[j]
        if c == "\\":
            j += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
        elif c == "]" and depth == 0:
            return s[i + 1 : j], j + 1
        j += 1
    return None


def read_arg(s: str, i: int) -> tuple[str, int] | None:
    """Read one undelimited TeX argument: a {group} or a single token."""
    i = skip_ws(s, i)
    if i >= len(s) or s[i] in "}]":
        return None
    if s[i] == "{":
        return read_group(s, i)
    if s[i] == "\\":
        m = _CS.match(s, i)
        assert m
        return m.group(0), m.end()
    return s[i], i + 1


def skip_ws(s: str, i: int) -> int:
    while i < len(s) and s[i] in " \t\n\r":
        i += 1
    return i


def _escaped(s: str, i: int) -> bool:
    """True if s[i] is preceded by an odd number of backslashes."""
    n = 0
    while i - n - 1 >= 0 and s[i - n - 1] == "\\":
        n += 1
    return n % 2 == 1


# ------------------------------------------------------ disabled blocks, inputs

_IF_TOKEN = re.compile(r"\\(newif\s*)?\\?(if[a-zA-Z@]*|fi)(?![a-zA-Z@])")
_COMMENT_ENV = re.compile(r"\\begin\{comment\}.*?\\end\{comment\}", re.DOTALL)


def remove_disabled(text: str, sink: WarningSink, file: str | None = None) -> str:
    """Blank out \\iffalse...\\fi and comment environments, keeping line count."""
    text = _COMMENT_ENV.sub(lambda m: _blank_keep_lines(m.group(0)), text)
    out: list[str] = []
    pos = 0
    for m in re.finditer(r"\\iffalse(?![a-zA-Z@])", text):
        if m.start() < pos:
            continue
        depth = 1
        end = None
        for t in _IF_TOKEN.finditer(text, m.end()):
            if t.group(1):  # \newif\ifsomething declares, does not open
                continue
            if t.group(0).startswith("\\\\"):
                continue
            depth += -1 if t.group(2) == "fi" else 1
            if depth == 0:
                end = t.end()
                break
        if end is None:
            sink.add(
                "unterminated_iffalse",
                "\\iffalse without matching \\fi",
                file,
                text.count("\n", 0, m.start()) + 1,
            )
            break
        out.append(text[pos : m.start()])
        out.append(_blank_keep_lines(text[m.start() : end]))
        pos = end
    out.append(text[pos:])
    return "".join(out)


_INPUT = re.compile(r"\\(input|include|subfile)(?:\s*\{([^}]*)\}|\s+([^\s{}\\]+))")


@dataclass
class Flattened:
    text: str
    line_starts: list[int]
    origins: list[tuple[str, int]]
    files: list[str]

    def origin(self, offset: int) -> tuple[str, int]:
        return self.origins[bisect.bisect_right(self.line_starts, offset) - 1]

    def loc(self, start: int, end: int) -> SourceLoc:
        f, a = self.origin(start)
        f2, b = self.origin(max(start, end - 1))
        return SourceLoc(file=f, line_start=a, line_end=b if f2 == f else a)


def _resolve_input(root: Path, name: str) -> Path | None:
    for cand in (name, name + ".tex"):
        p = (root / cand).resolve()
        if p.is_file():
            return p
    return None


def flatten(root: Path, main: str, sink: WarningSink) -> Flattened:
    root = root.resolve()
    lines: list[str] = []
    origins: list[tuple[str, int]] = []
    files: list[str] = []
    total = 0

    def visit(path: Path, stack: tuple[Path, ...]) -> None:
        nonlocal total
        rel = path.relative_to(root).as_posix()
        if rel not in files:
            files.append(rel)
        raw = path.read_text(encoding="utf-8", errors="replace")
        total += len(raw)
        if total > MAX_TOTAL_CHARS:
            sink.add("source_too_large", f"stopped inlining at {rel}", rel)
            return
        text = remove_disabled(strip_comments(raw), sink, rel)
        for lineno, line in enumerate(text.split("\n"), start=1):
            pos = 0
            for m in _INPUT.finditer(line):
                name = (m.group(2) or m.group(3) or "").strip()
                child = _resolve_input(root, name) if name else None
                problem = None
                if child is None:
                    problem = ("missing_input", f"\\{m.group(1)}{{{name}}} not found")
                elif not child.is_relative_to(root):
                    problem = (
                        "input_outside_root",
                        f"\\{m.group(1)}{{{name}}} escapes source dir",
                    )
                elif child in stack or child == path:
                    problem = (
                        "input_cycle",
                        f"\\{m.group(1)}{{{name}}} includes itself",
                    )
                elif len(stack) >= MAX_INPUT_DEPTH:
                    problem = (
                        "input_too_deep",
                        f"\\{m.group(1)}{{{name}}} exceeds depth",
                    )
                if problem:
                    sink.add(problem[0], problem[1], rel, lineno)
                    continue
                assert child is not None
                lines.append(line[pos : m.start()])
                origins.append((rel, lineno))
                visit(child, (*stack, path))
                pos = m.end()
            lines.append(line[pos:])
            origins.append((rel, lineno))

    main_path = (root / main).resolve()
    visit(main_path, ())
    starts: list[int] = []
    off = 0
    for ln in lines:
        starts.append(off)
        off += len(ln) + 1
    return Flattened("\n".join(lines), starts, origins, files)


# ------------------------------------------------------------------- macros

_DEF_CMD = re.compile(
    r"\\(newcommand|renewcommand|providecommand|DeclareRobustCommand|def|gdef|edef|xdef"
    r"|DeclareMathOperator|DeclarePairedDelimiter|let)(?![a-zA-Z@])(\*?)"
)
_NAME = re.compile(r"\s*(?:\{\s*(\\(?:[a-zA-Z@]+|.))\s*\}|(\\(?:[a-zA-Z@]+|.)))")


def collect_macros(
    text: str, sink: WarningSink, flat: Flattened | None = None
) -> dict[str, Macro]:
    macros: dict[str, Macro] = {}

    def where(i: int) -> tuple[str | None, int | None]:
        return flat.origin(i) if flat else (None, None)

    def store(name: str, mac: Macro, cmd: str, at: int) -> None:
        if "@" in name or name in PROTECTED_MACROS:
            return
        if cmd == "providecommand" and name in macros:
            return
        old = macros.get(name)
        if old is not None and (old.body, old.n_args, old.default) != (
            mac.body,
            mac.n_args,
            mac.default,
        ):
            sink.add("macro_redefined", f"\\{name} redefined", *where(at))
        macros[name] = mac

    for m in _DEF_CMD.finditer(text):
        if _escaped(text, m.start()):
            continue
        cmd, star = m.group(1), m.group(2)
        nm = _NAME.match(text, m.end())
        if not nm:
            continue
        name = (nm.group(1) or nm.group(2))[1:]
        i = nm.end()
        if cmd == "let":
            j = skip_ws(text, i)
            if j < len(text) and text[j] == "=":
                j = skip_ws(text, j + 1)
            tgt = _CS.match(text, j)
            if not tgt:
                continue
            tname = tgt.group(1)
            if tname in macros:
                store(name, macros[tname].model_copy(), cmd, m.start())
            else:
                store(name, Macro(body=tgt.group(0), kind="let"), cmd, m.start())
            continue
        if cmd == "DeclareMathOperator":
            g = read_group(text, i)
            if g:
                op = "\\operatorname*" if star else "\\operatorname"
                store(
                    name, Macro(body=f"{op}{{{g[0]}}}", kind="operator"), cmd, m.start()
                )
            continue
        if cmd == "DeclarePairedDelimiter":
            lg = read_group(text, i)
            rg = read_group(text, lg[1]) if lg else None
            if lg and rg:
                store(
                    name,
                    Macro(n_args=1, body="", kind="paired", left=lg[0], right=rg[0]),
                    cmd,
                    m.start(),
                )
            continue
        if cmd in ("def", "gdef", "edef", "xdef"):
            brace = text.find("{", i)
            params = text[i:brace] if brace >= 0 else ""
            if brace < 0 or not re.fullmatch(r"(#[1-9])*", params.strip()):
                if "@" not in name:
                    sink.add(
                        "unsupported_def",
                        f"\\def\\{name} has delimited parameters",
                        *where(m.start()),
                    )
                continue
            g = read_group(text, brace)
            if g:
                store(
                    name,
                    Macro(n_args=params.count("#"), body=g[0], kind="def"),
                    cmd,
                    m.start(),
                )
            continue
        # \newcommand family: [n][default]{body}
        n_args = 0
        default = None
        opt = read_optional(text, i)
        if opt:
            try:
                n_args = int(opt[0].strip())
            except ValueError:
                continue
            i = opt[1]
            opt2 = read_optional(text, i)
            if opt2:
                default, i = opt2
        g = read_group(text, i)
        if g:
            store(
                name,
                Macro(n_args=n_args, default=default, body=g[0], kind="newcommand"),
                cmd,
                m.start(),
            )
    return macros


_PARAM = re.compile(r"#(#|[1-9])")
_TRAILING_CW = re.compile(r"\\[a-zA-Z@]+$")


def _substitute(body: str, args: list[str]) -> str:
    """Replace #1..#9 with args (missing ones become empty) and ## with #."""

    def sub(p: re.Match[str]) -> str:
        if p.group(1) == "#":
            return "#"
        k = int(p.group(1))
        return args[k - 1] if k <= len(args) else ""

    return _PARAM.sub(sub, body)


def expand(
    text: str,
    macros: dict[str, Macro],
    sink: WarningSink,
    where: tuple[str, int] | None = None,
) -> str:
    """Expand user macros in text. Unknown control sequences are kept verbatim."""
    s = text
    out: list[str] = []
    i = 0
    n = 0
    loc = where or (None, None)
    while i < len(s):
        j = s.find("\\", i)
        if j < 0:
            out.append(s[i:])
            break
        out.append(s[i:j])
        m = _CS.match(s, j)
        assert m
        name = m.group(1)
        mac = macros.get(name)
        if mac is None or not name[0].isalpha():
            out.append(m.group(0))
            i = m.end()
            continue
        n += 1
        if n > MAX_EXPANSIONS:
            sink.add("expansion_limit", f"stopped expanding at \\{name}", *loc)
            out.append(s[j:])
            break
        k = m.end()
        while k < len(s) and s[k] in " \t":
            k += 1
        if mac.kind == "paired":
            left, right = mac.left or "", mac.right or ""
            if s.startswith("*", k):
                k += 1
                left, right = f"\\left{left}", f"\\right{right}"
            elif (opt := read_optional(s, k)) is not None:
                size = opt[0].strip()
                left, right = f"{size}l{left}", f"{size}r{right}"
                k = opt[1]
            a = read_arg(s, k)
            if a is None:
                sink.add("macro_arg_missing", f"\\{name} expects 1 arg", *loc)
                out.append(m.group(0))
                i = m.end()
                continue
            arg = a[0]
            if _TRAILING_CW.search(left) and arg[:1].isalpha():
                arg = " " + arg
            rest = s[a[1] :]
            if _TRAILING_CW.search(right) and rest[:1].isalpha():
                rest = " " + rest
            s = f"{left}{arg}{right}" + rest
            i = 0
            continue
        args: list[str] = []
        need = mac.n_args
        if mac.default is not None and need > 0:
            opt = read_optional(s, k)
            if opt:
                args.append(opt[0])
                k = opt[1]
            else:
                args.append(mac.default)
            need -= 1
        missing = False
        for _ in range(need):
            a = read_arg(s, k)
            if a is None:
                missing = True
                break
            args.append(a[0])
            k = a[1]
        if missing:
            sink.add("macro_arg_missing", f"\\{name} expects {mac.n_args} args", *loc)
            out.append(m.group(0))
            i = m.end()
            continue
        body = _substitute(mac.body, args)
        prev = "".join(out[-3:])
        if body[:1].isalpha() and _TRAILING_CW.search(prev):
            body = " " + body
        if _TRAILING_CW.search(body) and k < len(s) and s[k].isalpha():
            body = body + " "
        s = body + s[k:]
        i = 0
    result = "".join(out)
    # \xspace re-inserts the space TeX swallowed after the macro, unless punctuation follows.
    result = re.sub(
        r"\\xspace(?![a-zA-Z@])\s*(?=([A-Za-z0-9(\\$]))?",
        lambda m: " " if m.group(1) else "",
        result,
    )
    result = re.sub(r"\\ensuremath(?![a-zA-Z@])\s*", "", result)
    return result


# ----------------------------------------------------------------- env tree

_BEGIN_END = re.compile(r"\\(begin|end)\s*\{([^}]+)\}")


@dataclass
class Env:
    name: str
    start: int  # index of \begin
    body_start: int  # index after \begin{name}
    body_end: int  # index of \end
    end: int  # index after \end{name}
    parent: "Env | None"

    def inside(self, names: set[str]) -> bool:
        p = self.parent
        while p is not None:
            if p.name in names:
                return True
            p = p.parent
        return False


def scan_envs(
    s: str, lo: int, hi: int, sink: WarningSink, flat: Flattened
) -> list[Env]:
    envs: list[Env] = []
    stack: list[tuple[str, int, int, Env | None]] = []
    parents: list[Env | None] = [None]
    pending: list[Env | None] = []
    for m in _BEGIN_END.finditer(s, lo, hi):
        if _escaped(s, m.start()):
            continue
        kind, name = m.group(1), m.group(2).strip()
        if (
            stack
            and stack[-1][0] in VERBATIM_ENVS
            and not (kind == "end" and name == stack[-1][0])
        ):
            continue
        if kind == "begin":
            node = Env(name, m.start(), m.end(), -1, -1, parents[-1])
            stack.append((name, m.start(), m.end(), parents[-1]))
            pending.append(node)
            parents.append(node)
            continue
        idx = next(
            (k for k in range(len(stack) - 1, -1, -1) if stack[k][0] == name), None
        )
        if idx is None:
            sink.add(
                "unbalanced_env",
                f"\\end{{{name}}} without \\begin",
                *flat.origin(m.start()),
            )
            continue
        while len(stack) > idx:
            stack.pop()
            parents.pop()
            node = pending.pop()
            assert node is not None
            if len(stack) == idx:
                node.body_end, node.end = m.start(), m.end()
                envs.append(node)
            else:
                sink.add(
                    "unbalanced_env",
                    f"\\begin{{{node.name}}} closed by \\end{{{name}}}",
                    *flat.origin(node.start),
                )
    for node in pending:
        assert node is not None
        sink.add(
            "unterminated_env",
            f"\\begin{{{node.name}}} never closed",
            *flat.origin(node.start),
        )
    envs.sort(key=lambda e: e.start)
    return envs


# ---------------------------------------------------------------- sections


@dataclass
class Heading:
    offset: int
    end: int
    number: str | None
    title: str
    level: int
    in_appendix: bool


_APPENDIX_START = re.compile(r"\\appendix(?![a-zA-Z@])|\\begin\s*\{appendi(?:x|ces)\}")
# \appendix, or the appendix package's \begin{appendix} / \begin{appendices} (IPO)
_HEADING = re.compile(
    r"\\(section|subsection|subsubsection|appendix)(?![a-zA-Z@])(\*?)"
    r"|\\begin\s*\{(appendix|appendices)\}"
)


def scan_headings(s: str, lo: int, hi: int) -> list[Heading]:
    out: list[Heading] = []
    counters = [0, 0, 0]
    appendix = False
    for m in _HEADING.finditer(s, lo, hi):
        if _escaped(s, m.start()):
            continue
        cmd, star = m.group(1) or "appendix", m.group(2) or ""
        if cmd == "appendix":
            appendix = True
            counters = [0, 0, 0]
            continue
        i = m.end()
        opt = read_optional(s, i)
        if opt:
            i = opt[1]
        g = read_group(s, i)
        if not g:
            continue
        level = SECTION_LEVELS[cmd]
        number = None
        if not star:
            counters[level - 1] += 1
            for k in range(level, 3):
                counters[k] = 0
            parts = [str(c) for c in counters[:level]]
            if appendix:
                c0 = counters[0]
                parts[0] = chr(ord("A") + c0 - 1) if 1 <= c0 <= 26 else str(c0)
            number = ".".join(parts)
        out.append(
            Heading(m.start(), g[1], number, " ".join(g[0].split()), level, appendix)
        )
    return out


# -------------------------------------------------------------- extraction

_LABEL = re.compile(r"\\label\s*\{([^}]*)\}")
_TAG = re.compile(r"\\tag\*?\s*\{")
_NONUM = re.compile(r"\\(nonumber|notag)(?![a-zA-Z@])")
_INCLUDEGRAPHICS = re.compile(r"\\includegraphics(?![a-zA-Z@])\*?")
_CAPTION = re.compile(r"\\(caption|captionof)(?![a-zA-Z@])\*?")
_SUBFLOAT = re.compile(r"\\(subfloat|subcaptionbox)(?![a-zA-Z@])\*?")


def _tags(s: str) -> list[str]:
    out = []
    for m in _TAG.finditer(s):
        g = read_group(s, m.end() - 1)
        if g:
            out.append(g[0])
    return out


def _strip_cmd_with_group(s: str, pat: re.Pattern[str]) -> str:
    while True:
        m = pat.search(s)
        if not m:
            return s
        g = read_group(s, m.end() - 1)
        s = s[: m.start()] + s[g[1] if g else m.end() :]


def _clean_expanded(s: str) -> str:
    s = _LABEL.sub("", s)
    s = _strip_cmd_with_group(s, _TAG)
    s = _NONUM.sub("", s)
    return " ".join(s.split())


def _top_level_rows(body: str) -> list[str]:
    """Split on \\\\ outside braces and nested environments."""
    rows: list[str] = []
    depth = 0
    env_depth = 0
    start = 0
    i = 0
    while i < len(body):
        c = body[i]
        if c == "\\":
            if body.startswith("\\begin", i):
                env_depth += 1
            elif body.startswith("\\end", i):
                env_depth -= 1
            elif body.startswith("\\\\", i) and depth == 0 and env_depth == 0:
                rows.append(body[start:i])
                i += 2
                opt = read_optional(body, i)
                if opt and body[i : opt[1]].lstrip().startswith("["):
                    i = opt[1]
                start = i
                continue
            i += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
        i += 1
    rows.append(body[start:])
    return rows


def _caption_at(s: str, m: re.Match[str]) -> tuple[str, int] | None:
    i = m.end()
    if m.group(1) == "captionof":
        g = read_group(s, i)
        if not g:
            return None
        i = g[1]
    opt = read_optional(s, i)
    if opt:
        i = opt[1]
    return read_group(s, i)


@dataclass
class Ctx:
    s: str
    flat: Flattened
    macros: dict[str, Macro]
    sink: WarningSink
    root: Path
    graphicspath: list[str]
    headings: list[Heading]
    heading_offsets: list[int]
    body_lo: int
    body_hi: int

    def section_at(self, off: int) -> Heading | None:
        k = bisect.bisect_right(self.heading_offsets, off) - 1
        return self.headings[k] if k >= 0 else None

    def section_fields(self, off: int) -> dict[str, object]:
        h = self.section_at(off)
        appendix = h.in_appendix if h else self._appendix_before(off)
        return {
            "section_number": h.number if h else None,
            "section_title": h.title if h else None,
            "in_appendix": appendix,
        }

    def _appendix_before(self, off: int) -> bool:
        return bool(_APPENDIX_START.search(self.s, self.body_lo, off))

    def expand(self, text: str, off: int) -> str:
        return _clean_expanded(
            expand(text, self.macros, self.sink, self.flat.origin(off))
        )

    def resolve_graphic(self, path: str) -> str | None:
        root = self.root.resolve()
        for prefix in ["", *self.graphicspath]:
            for ext in GRAPHIC_EXTS:
                p = (root / prefix / (path + ext)).resolve()
                if p.is_relative_to(root) and p.is_file():
                    return p.relative_to(root).as_posix()
        return None

    def graphics(
        self, lo: int, hi: int, exclude: list[tuple[int, int]] | None = None
    ) -> list[Graphic]:
        out = []
        for m in _INCLUDEGRAPHICS.finditer(self.s, lo, hi):
            if exclude and any(a <= m.start() < b for a, b in exclude):
                continue
            i = m.end()
            opt = read_optional(self.s, i)
            if opt:
                i = opt[1]
            g = read_group(self.s, i)
            if not g:
                continue
            path = g[0].strip()
            f = self.resolve_graphic(path)
            if f is None:
                self.sink.add(
                    "missing_graphic", f"{path} not found", *self.flat.origin(m.start())
                )
            out.append(Graphic(path=path, file=f))
        return out


def _context_before(ctx: Ctx, start: int) -> str:
    h = ctx.section_at(start)
    lo = max(ctx.body_lo, h.end if h else ctx.body_lo, start - CONTEXT_BEFORE)
    text = ctx.s[lo:start]
    if lo == start - CONTEXT_BEFORE:
        sp = text.find(" ")
        text = text[sp + 1 :] if sp >= 0 else text
    return text.strip()


def _context_after(ctx: Ctx, end: int) -> str:
    k = bisect.bisect_right(ctx.heading_offsets, end)
    hi = min(
        ctx.body_hi,
        end + CONTEXT_AFTER,
        ctx.heading_offsets[k] if k < len(ctx.headings) else ctx.body_hi,
    )
    text = ctx.s[end:hi]
    if hi == end + CONTEXT_AFTER:
        sp = text.rfind(" ")
        text = text[:sp] if sp > 0 else text
    return text.strip()


def _display_delims(s: str, lo: int, hi: int) -> list[tuple[str, int, int, int, int]]:
    """Find \\[...\\] and $$...$$ as (env, start, body_start, body_end, end)."""
    out = []
    i = lo
    while i < hi:
        a = s.find("\\[", i, hi)
        b = s.find("$$", i, hi)
        cands = [x for x in (a, b) if x >= 0]
        if not cands:
            break
        j = min(cands)
        if j == a:
            if _escaped(s, j):
                i = j + 2
                continue
            k = j + 2
            close = -1
            while True:
                close = s.find("\\]", k, hi)
                if close < 0 or not _escaped(s, close):
                    break
                k = close + 2
            if close < 0:
                i = j + 2
                continue
            out.append(("\\[", j, j + 2, close, close + 2))
            i = close + 2
        else:
            if _escaped(s, j):
                i = j + 2
                continue
            k = j + 2
            close = -1
            while True:
                close = s.find("$$", k, hi)
                if close < 0 or not _escaped(s, close):
                    break
                k = close + 2
            if close < 0:
                i = j + 2
                continue
            out.append(("$$", j, j + 2, close, close + 2))
            i = close + 2
    return out


SINGLE_ROW_ENVS = {
    "equation",
    "equation*",
    "multline",
    "multline*",
    "displaymath",
    "\\[",
    "$$",
}
UNNUMBERED_ENVS = {"displaymath", "\\[", "$$"}

_NUMBERWITHIN = re.compile(
    r"\\(?:numberwithin|counterwithin\*?)\s*\{equation\}\s*\{(section|subsection)\}"
    r"|\\@addtoreset\s*\{equation\}\s*\{(section|subsection)\}"
)
_COUNTERWITHOUT = re.compile(r"\\counterwithout\*?\s*\{equation\}")
_SETCOUNTER = re.compile(
    r"\\(setcounter|addtocounter)\s*\{equation\}\s*\{\s*(-?\d+)\s*\}"
)
_STEPCOUNTER = re.compile(r"\\(?:stepcounter|refstepcounter)\s*\{equation\}")
_THEEQUATION = re.compile(
    r"\\(?:renewcommand\*?|def)\s*(?:\{\s*\\theequation\s*\}|\\theequation(?![a-zA-Z@]))"
)


def _alph(k: int, upper: bool = False) -> str:
    if not 1 <= k <= 26:
        return str(k)
    return chr((ord("A") if upper else ord("a")) + k - 1)


def _roman(k: int) -> str:
    out = ""
    for v, r in (
        (1000, "m"),
        (900, "cm"),
        (500, "d"),
        (400, "cd"),
        (100, "c"),
        (90, "xc"),
        (50, "l"),
        (40, "xl"),
        (10, "x"),
        (9, "ix"),
        (5, "v"),
        (4, "iv"),
        (1, "i"),
    ):
        while k >= v:
            out += r
            k -= v
    return out


@dataclass
class Display:
    env: str
    start: int
    body_start: int
    body_end: int
    end: int
    emit: bool  # False inside floats/tabular/algorithm: counted, not extracted


@dataclass
class _EqCounter:
    """LaTeX's equation counter and \\theequation, replayed in document order."""

    sink: WarningSink
    flat: Flattened
    n: int = 0
    within: str | None = None  # "section" | "subsection" via \numberwithin
    template: str | None = None  # body of a user \renewcommand{\theequation}
    template_at: int = 0
    sec: int = 0
    sec_label: str = "0"
    subsec_label: str = "0.0"
    sub_parent: str | None = None  # inside subequations
    sub_letter: int = 0
    warned: bool = False

    def heading(self, h: Heading) -> None:
        assert h.number is not None
        if h.level == 1:
            self.sec_label = h.number
            head = h.number.split(".")[0]
            self.sec = int(head) if head.isdigit() else ord(head[0]) - ord("A") + 1
            self.subsec_label = f"{h.number}.0"
            if self.within in ("section", "subsection"):
                self.n = 0
        elif h.level == 2:
            self.subsec_label = h.number
            if self.within == "subsection":
                self.n = 0

    def format(self, n: int) -> str:
        if self.template is not None:
            reps = [
                (r"\\arabic\s*\{equation\}|\\@arabic\s*\\c@equation", str(n)),
                (r"\\alph\s*\{equation\}", _alph(n)),
                (r"\\Alph\s*\{equation\}", _alph(n, upper=True)),
                (r"\\roman\s*\{equation\}", _roman(n)),
                (r"\\thesubsection(?![a-zA-Z@])", self.subsec_label),
                (r"\\thesection(?![a-zA-Z@])", self.sec_label),
                (r"\\arabic\s*\{section\}", str(self.sec)),
                (r"\\Alph\s*\{section\}", _alph(self.sec, upper=True)),
            ]
            t = self.template
            for pat, val in reps:
                t = re.sub(pat, lambda _m, v=val: v, t)
            t = t.replace("{", "").replace("}", "").strip()
            if "\\" not in t:
                return t
            if not self.warned:
                self.warned = True
                self.sink.add(
                    "theequation_unsupported",
                    f"cannot evaluate \\theequation = {self.template!r}; using default",
                    *self.flat.origin(self.template_at),
                )
        prefix = {"section": self.sec_label, "subsection": self.subsec_label}.get(
            self.within or ""
        )
        return f"{prefix}.{n}" if prefix else str(n)

    def next_auto(self) -> tuple[str, NumberSource]:
        if self.sub_parent is not None:
            self.sub_letter += 1
            return self.sub_parent + _alph(self.sub_letter), "subequations"
        self.n += 1
        return self.format(self.n), "auto"


def number_displays(
    ctx: "Ctx", displays: list[Display], envs: list[Env]
) -> dict[int, list[EqNumber]]:
    """Compute printed equation numbers for every display, keyed by its start.

    Follows LaTeX/amsmath: one number per row of multi-row envs, \\nonumber and
    \\notag suppress, \\tag overrides without stepping the counter, starred envs
    are unnumbered, subequations number as 3a, 3b, \\numberwithin resets per
    section (so appendix equations become A.1), and \\setcounter / \\theequation
    redefinitions are honoured in document order.
    """
    s = ctx.s
    events: list[tuple[int, int, str, object]] = []
    for m in _NUMBERWITHIN.finditer(s, 0, ctx.body_hi):
        events.append((m.start(), 0, "within", m.group(1) or m.group(2)))
    for m in _COUNTERWITHOUT.finditer(s, 0, ctx.body_hi):
        events.append((m.start(), 0, "within", None))
    for m in _THEEQUATION.finditer(s, 0, ctx.body_hi):
        g = read_group(s, m.end())
        if g:
            events.append((m.start(), 0, "template", (g[0], m.start())))
    for m in _SETCOUNTER.finditer(s, ctx.body_lo, ctx.body_hi):
        events.append((m.start(), 0, m.group(1), int(m.group(2))))
    for m in _STEPCOUNTER.finditer(s, ctx.body_lo, ctx.body_hi):
        events.append((m.start(), 0, "addtocounter", 1))
    for h in ctx.headings:
        if h.number is not None:
            events.append((h.offset, 0, "heading", h))
    for e in envs:
        if e.name == "subequations":
            events.append((e.start, 0, "sub_begin", None))
            events.append((e.body_end, 0, "sub_end", None))
    for d in displays:
        events.append((d.start, 1, "display", d))
    events.sort(key=lambda t: (t[0], t[1]))

    c = _EqCounter(ctx.sink, ctx.flat)
    out: dict[int, list[EqNumber]] = {}
    for _, _, kind, val in events:
        if kind == "within":
            c.within = val  # type: ignore[assignment]
        elif kind == "template":
            c.template, c.template_at = val  # type: ignore[misc]
        elif kind == "setcounter":
            c.n = val  # type: ignore[assignment]
        elif kind == "addtocounter":
            c.n += val  # type: ignore[operator]
        elif kind == "heading":
            c.heading(val)  # type: ignore[arg-type]
        elif kind == "sub_begin":
            c.n += 1
            c.sub_parent, c.sub_letter = c.format(c.n), 0
        elif kind == "sub_end":
            c.sub_parent = None
        else:
            d: Display = val  # type: ignore[assignment]
            out[d.start] = _number_rows(c, d, s[d.body_start : d.body_end])
    return out


def _number_rows(c: _EqCounter, d: Display, body: str) -> list[EqNumber]:
    if d.env in SINGLE_ROW_ENVS:
        rows = [body]
    else:
        rows = _top_level_rows(body)
        # A \\ after the last row does not start a new numbered row in amsmath.
        if len(rows) > 1 and not _strip_markup(rows[-1]).strip():
            rows = rows[:-1]
    starred = d.env.endswith("*") or d.env in UNNUMBERED_ENVS
    nums: list[EqNumber] = []
    for r, row in enumerate(rows):
        labels = _LABEL.findall(row)
        label = labels[0] if labels else None
        tags = _tags(row)
        if tags:
            nums.append(
                EqNumber(number=tags[0].strip(), source="tag", label=label, row=r)
            )
            continue
        if starred or _NONUM.search(row):
            continue
        number, source = c.next_auto()
        nums.append(EqNumber(number=number, source=source, label=label, row=r))
    return nums


def _strip_markup(s: str) -> str:
    """Drop \\label, \\nonumber and \\notag (labels live in their own field)."""
    return _NONUM.sub("", _LABEL.sub("", s))


def collect_displays(ctx: "Ctx", envs: list[Env]) -> list[Display]:
    no_emit = FIGURE_ENVS | TABLE_ENVS | {"tabular", "algorithm", "algorithmic"}
    out: list[Display] = []
    blocked: list[tuple[int, int]] = []
    for e in envs:
        if e.name in MATH_ENVS:
            blocked.append((e.start, e.end))
            if not e.inside(MATH_ENVS):
                out.append(
                    Display(
                        e.name,
                        e.start,
                        e.body_start,
                        e.body_end,
                        e.end,
                        emit=not e.inside(no_emit),
                    )
                )
        elif e.name in FIGURE_ENVS | TABLE_ENVS | VERBATIM_ENVS:
            blocked.append((e.start, e.end))
    for env, a, bs, be, b in _display_delims(ctx.s, ctx.body_lo, ctx.body_hi):
        if not any(x <= a < y for x, y in blocked):
            out.append(Display(env, a, bs, be, b, emit=True))
    out.sort(key=lambda d: d.start)
    return out


def extract_equations(ctx: "Ctx", envs: list[Env]) -> list[Equation]:
    s = ctx.s
    displays = collect_displays(ctx, envs)
    numbering = number_displays(ctx, displays, envs)
    eqs: list[Equation] = []
    for d in displays:
        if not d.emit:
            continue
        body = s[d.body_start : d.body_end]
        nums = numbering.get(d.start, [])
        sources = {x.source for x in nums}
        eqs.append(
            Equation(
                id=f"eq-{len(eqs) + 1:04d}",
                env=d.env,
                labels=_LABEL.findall(body),
                latex_raw=_strip_markup(body).strip(),
                latex_expanded=ctx.expand(body, d.body_start),
                number=", ".join(x.number for x in nums) or None,
                number_source="none"
                if not nums
                else (nums[0].source if len(sources) == 1 else "mixed"),
                numbers=nums,
                context_before=_context_before(ctx, d.start),
                context_after=_context_after(ctx, d.end),
                offset=d.start,
                loc=ctx.flat.loc(d.start, d.end),
                **ctx.section_fields(d.start),  # type: ignore[arg-type]
            )
        )
    return eqs


@dataclass
class _Caption:
    text: str  # caption text with \label removed
    start: int
    end: int
    star: bool  # \caption* is unnumbered
    captype: Literal["figure", "table"] | None  # from \captionof{type}


def _captions(
    ctx: Ctx, lo: int, hi: int, exclude: list[tuple[int, int]]
) -> list[_Caption]:
    out = []
    for m in _CAPTION.finditer(ctx.s, lo, hi):
        if any(a <= m.start() < b for a, b in exclude):
            continue
        g = _caption_at(ctx.s, m)
        if not g:
            continue
        captype = None
        if m.group(1) == "captionof":
            t = read_group(ctx.s, m.end())
            name = t[0].strip() if t else ""
            captype = name if name in ("figure", "table") else None
        out.append(
            _Caption(
                _LABEL.sub("", g[0]).strip(),
                m.start(),
                g[1],
                m.group(0).endswith("*"),
                captype,
            )
        )
    return out


def _labels(s: str, lo: int, hi: int, exclude: list[tuple[int, int]]) -> list[str]:
    return [
        m.group(1)
        for m in _LABEL.finditer(s, lo, hi)
        if not any(a <= m.start() < b for a, b in exclude)
    ]


def _subfigures(
    ctx: Ctx, fig: Env, children: list[Env]
) -> tuple[list[SubFigure], list[tuple[int, int]]]:
    s = ctx.s
    subs: list[tuple[int, SubFigure]] = []
    spans: list[tuple[int, int]] = []
    for e in children:
        if e.name in SUBFIGURE_ENVS:
            caps = _captions(ctx, e.body_start, e.body_end, [])
            cap = caps[0].text if caps else None
            labels = _labels(s, e.body_start, e.body_end, [])
            subs.append(
                (
                    e.start,
                    SubFigure(
                        caption=cap,
                        caption_expanded=ctx.expand(cap, e.start)
                        if cap is not None
                        else None,
                        label=labels[0] if labels else None,
                        graphics=ctx.graphics(e.body_start, e.body_end),
                    ),
                )
            )
            spans.append((e.start, e.end))
    for m in _SUBFLOAT.finditer(s, fig.body_start, fig.body_end):
        if any(a <= m.start() < b for a, b in spans):
            continue
        i = m.end()
        cap: str | None = None
        if m.group(1) == "subfloat":
            opt = read_optional(s, i)
            if opt:
                cap, i = opt
        else:
            g = read_group(s, i)
            if g:
                cap, i = g
        content = read_group(s, i)
        if not content:
            continue
        cstart, cend = i, content[1]
        labels = _labels(s, cstart, cend, [])
        subs.append(
            (
                m.start(),
                SubFigure(
                    caption=cap,
                    caption_expanded=ctx.expand(cap, m.start())
                    if cap is not None
                    else None,
                    label=labels[0] if labels else None,
                    graphics=ctx.graphics(cstart, cend),
                ),
            )
        )
        spans.append((m.start(), cend))
    order = sorted(range(len(subs)), key=lambda k: subs[k][0])
    return [subs[k][1] for k in order], [spans[k] for k in order]


_FIG_LABEL = re.compile(r"^(?:fig|figure)s?[:_.\-]", re.IGNORECASE)
_TAB_LABEL = re.compile(r"^(?:tab|table|tbl)s?[:_.\-]", re.IGNORECASE)


@dataclass
class _Float:
    env: Env
    lo: int  # region holding this float's content (env body, or one box of it)
    hi: int
    caption: _Caption | None
    subs: list[SubFigure]
    sub_spans: list[tuple[int, int]]
    has_tikz: bool


def _float_kind(
    env_name: str, captype: str | None, labels: list[str]
) -> tuple[str, KindSource]:
    """Env (or \\captionof type) decides, unless the float's own labels
    unanimously say otherwise."""
    env_kind = captype or ("table" if env_name in TABLE_ENVS else "figure")
    is_fig = any(_FIG_LABEL.match(x) for x in labels)
    is_tab = any(_TAB_LABEL.match(x) for x in labels)
    if is_fig != is_tab:
        label_kind = "figure" if is_fig else "table"
        if label_kind != env_kind:
            return label_kind, "label"
    return env_kind, "env"


_PARBOX = re.compile(r"\\parbox(?![a-zA-Z@])")


def _boxes(s: str, e: Env, children: list[Env]) -> list[tuple[int, int]]:
    """Outermost minipage / \\parbox content spans inside a float."""
    spans = [(c.body_start, c.body_end) for c in children if c.name == "minipage"]
    for m in _PARBOX.finditer(s, e.body_start, e.body_end):
        i = m.end()
        while (opt := read_optional(s, i)) is not None:
            i = opt[1]
        width = read_group(s, i)
        content = read_group(s, width[1]) if width else None
        if width and content:
            spans.append((content[1] - 1 - len(content[0]), content[1] - 1))
    return [
        a
        for a in spans
        if not any(b != a and b[0] <= a[0] and a[1] <= b[1] for b in spans)
    ]


def _split_regions(
    ctx: Ctx, e: Env, caps: list[_Caption], boxes: list[tuple[int, int]]
) -> list[tuple[int, int]]:
    """One content region per caption for floats that hold several captions."""
    owners = [next((b for b in boxes if b[0] <= c.start < b[1]), None) for c in caps]
    if all(owners) and len(set(owners)) == len(caps):
        return owners  # type: ignore[return-value]
    ctx.sink.add(
        "multiple_captions",
        f"{len(caps)} captions in one {e.name} outside separate boxes; split by position",
        *ctx.flat.origin(e.start),
    )
    n = len(caps)
    if e.name in TABLE_ENVS:  # captions usually sit above their content
        cuts = [c.start for c in caps[1:]]
    else:  # captions usually sit below their content
        cuts = []
        for c in caps[:-1]:
            k = c.end  # keep a \label that directly follows the caption
            while m := re.compile(r"\s*\\label\s*\{[^}]*\}").match(ctx.s, k):
                k = m.end()
            cuts.append(k)
    bounds = [e.body_start, *cuts, e.body_end]
    return [(bounds[k], bounds[k + 1]) for k in range(n)]


_FLOAT_COUNTER = re.compile(
    r"\\(setcounter|addtocounter)\s*\{(figure|table)\}\s*\{\s*(-?\d+)\s*\}"
)
_FLOAT_RENUMBER = re.compile(
    r"\\(?:renewcommand\*?\s*\{?\s*\\the(?:figure|table)|numberwithin\s*\{(?:figure|table)\})"
)


def extract_floats(ctx: Ctx, envs: list[Env]) -> tuple[list[Figure], list[Table]]:
    s = ctx.s
    children_of: dict[int, list[Env]] = {}
    for e in envs:
        p = e.parent
        while p is not None:
            children_of.setdefault(id(p), []).append(e)
            p = p.parent

    cands: list[_Float] = []
    for e in envs:
        if e.name not in FIGURE_ENVS | TABLE_ENVS or e.inside(FIGURE_ENVS | TABLE_ENVS):
            continue
        children = children_of.get(id(e), [])
        subs, sub_spans = _subfigures(ctx, e, children)
        caps = _captions(ctx, e.body_start, e.body_end, sub_spans)
        has_tikz = any(c.name == "tikzpicture" for c in children)
        if len(caps) <= 1:
            cap = caps[0] if caps else None
            cands.append(
                _Float(e, e.body_start, e.body_end, cap, subs, sub_spans, has_tikz)
            )
            continue
        for (lo, hi), cap in zip(
            _split_regions(ctx, e, caps, _boxes(s, e, children)), caps, strict=True
        ):
            own = [k for k, sp in enumerate(sub_spans) if lo <= sp[0] < hi]
            cands.append(
                _Float(
                    e,
                    lo,
                    hi,
                    cap,
                    [subs[k] for k in own],
                    [sub_spans[k] for k in own],
                    has_tikz,
                )
            )

    # Printed numbers follow LaTeX's figure/table counters, i.e. the environment
    # (or \captionof type), not the label: a tab: label inside a figure env still
    # prints as "Figure N". \caption* is unnumbered.
    if m := _FLOAT_RENUMBER.search(s, 0, ctx.body_hi):
        ctx.sink.add(
            "float_numbering_custom",
            "\\thefigure/\\thetable or \\numberwithin changed; printed float numbers may be off",
            *ctx.flat.origin(m.start()),
        )
    counter_events = [
        (m.start(), m.group(1), m.group(2), int(m.group(3)))
        for m in _FLOAT_COUNTER.finditer(s, ctx.body_lo, ctx.body_hi)
    ]
    counters = {"figure": 0, "table": 0}

    figures: list[Figure] = []
    tables: list[Table] = []
    for c in cands:
        at = c.caption.start if c.caption else c.lo
        while counter_events and counter_events[0][0] < at:
            _, op, which, val = counter_events.pop(0)
            counters[which] = val if op == "setcounter" else counters[which] + val
        printed_kind: Literal["figure", "table"] | None = None
        number: str | None = None
        if c.env.name.startswith("longtable"):
            # longtable steps the table counter even when it has no \caption,
            # so an uncaptioned longtable silently uses up a table number.
            counters["table"] += 1
            if c.caption is not None and not c.caption.star:
                printed_kind, number = "table", str(counters["table"])
        elif c.caption is not None and not c.caption.star:
            printed_kind = c.caption.captype or (
                "table" if c.env.name in TABLE_ENVS else "figure"
            )
            counters[printed_kind] += 1
            number = str(counters[printed_kind])

        labels = _labels(s, c.lo, c.hi, c.sub_spans)
        kind, kind_source = _float_kind(
            c.env.name, c.caption.captype if c.caption else None, labels
        )
        split = (c.lo, c.hi) != (c.env.body_start, c.env.body_end)
        text = c.caption.text if c.caption else None
        common = {
            "env": c.env.name,
            "kind_source": kind_source,
            "printed_kind": printed_kind,
            "number": number,
            "labels": labels,
            "caption": text,
            "caption_expanded": ctx.expand(text, c.env.start)
            if text is not None
            else None,
            "offset": c.lo if split else c.env.start,
            "loc": ctx.flat.loc(c.lo, c.hi)
            if split
            else ctx.flat.loc(c.env.start, c.env.end),
            **ctx.section_fields(c.env.start),
        }
        if kind == "table":
            if c.caption is None:
                ctx.sink.add(
                    "table_no_caption",
                    f"{c.env.name} without \\caption",
                    *ctx.flat.origin(c.env.start),
                )
            tables.append(
                Table(
                    id=f"tab-{len(tables) + 1:03d}",
                    latex_raw=_strip_markup(s[c.lo : c.hi]).strip(),
                    **common,  # type: ignore[arg-type]
                )
            )
        else:
            if c.caption is None and not c.subs:
                ctx.sink.add(
                    "figure_no_caption",
                    f"{c.env.name} without \\caption",
                    *ctx.flat.origin(c.env.start),
                )
            figures.append(
                Figure(
                    id=f"fig-{len(figures) + 1:03d}",
                    graphics=ctx.graphics(c.lo, c.hi, c.sub_spans),
                    subfigures=c.subs,
                    has_tikz=c.has_tikz,
                    **common,  # type: ignore[arg-type]
                )
            )
    return figures, tables


def extract_sections(ctx: Ctx) -> list[Section]:
    out = []
    for k, h in enumerate(ctx.headings):
        hi = ctx.headings[k + 1].offset if k + 1 < len(ctx.headings) else ctx.body_hi
        out.append(
            Section(
                id=f"sec-{k + 1:03d}",
                offset=h.offset,
                number=h.number,
                title=h.title,
                level=h.level,
                in_appendix=h.in_appendix,
                text=ctx.s[h.end : hi].strip(),
                loc=ctx.flat.loc(h.offset, hi),
            )
        )
    return out


_GRAPHICSPATH = re.compile(r"\\graphicspath\s*\{")


def _graphicspath(s: str) -> list[str]:
    out: list[str] = []
    for m in _GRAPHICSPATH.finditer(s):
        g = read_group(s, m.end() - 1)
        if g:
            out += re.findall(r"\{([^{}]*)\}", g[0])
    return out


# ------------------------------------------------------------------- driver


def parse_tex(
    root: Path, main: str, arxiv_id: str, version: str, source_sha256: str | None = None
) -> ParsedPaper:
    sink = WarningSink()
    flat = flatten(root, main, sink)
    s = flat.text
    macros = collect_macros(s, sink, flat)

    b = re.search(r"\\begin\s*\{document\}", s)
    e = re.search(r"\\end\s*\{document\}", s)
    if b:
        lo = b.end()
        hi = e.start() if e and e.start() > lo else len(s)
    else:
        sink.add(
            "no_document_env", "no \\begin{document}; treating whole file as body", main
        )
        lo, hi = 0, len(s)

    # Macros that open a numbered math env (\newcommand{\be}{\begin{equation}}) hide
    # equations from both extraction and numbering; flag them if the body uses them.
    for name, mac in macros.items():
        envm = re.search(r"\\begin\s*\{([^}]+)\}", mac.body)
        if (
            envm
            and envm.group(1) in MATH_ENVS
            and re.search(rf"\\{re.escape(name)}(?![a-zA-Z@])", s[lo:hi])
        ):
            sink.add(
                "math_env_in_macro",
                f"\\{name} opens {envm.group(1)}; those equations are not extracted",
                main,
            )
    has_includepdf = bool(re.search(r"\\includepdf(?![a-zA-Z@])", s[lo:hi]))
    headings = scan_headings(s, lo, hi)
    ctx = Ctx(
        s=s,
        flat=flat,
        macros=macros,
        sink=sink,
        root=root,
        graphicspath=_graphicspath(s),
        headings=headings,
        heading_offsets=[h.offset for h in headings],
        body_lo=lo,
        body_hi=hi,
    )
    envs = scan_envs(s, lo, hi, sink, flat)
    equations = extract_equations(ctx, envs)
    figures, tables = extract_floats(ctx, envs)
    abstract = next(
        (
            " ".join(s[x.body_start : x.body_end].split())
            for x in envs
            if x.name == "abstract"
        ),
        None,
    )
    if abstract is None:
        m = re.search(r"\\abstract\s*\{", s[:hi])
        g = read_group(s, m.end() - 1) if m else None
        abstract = " ".join(g[0].split()) if g else None

    pdf_only = has_includepdf and not (headings or equations or figures or tables)
    if pdf_only:
        sink.add(
            "pdf_only",
            "source only wraps a PDF via \\includepdf; no LaTeX content",
            main,
        )
    elif has_includepdf:
        sink.add(
            "includepdf",
            "body embeds a PDF via \\includepdf; that part is not parsed",
            main,
        )

    return ParsedPaper(
        arxiv_id=arxiv_id,
        version=version,
        source_sha256=source_sha256,
        source_kind="pdf_only" if pdf_only else "latex",
        main_tex=main,
        files=flat.files,
        abstract=abstract,
        macros=macros,
        sections=extract_sections(ctx),
        equations=equations,
        figures=figures,
        tables=tables,
        warnings=sink.items,
    )
