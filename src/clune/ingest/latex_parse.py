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

from pydantic import BaseModel

PARSER_VERSION = "2"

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
TABLE_ENVS = {"table", "table*", "wraptable", "wraptable*", "SCtable", "SCtable*"}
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


class Equation(BaseModel):
    id: str
    env: str
    labels: list[str]
    latex_raw: str
    latex_expanded: str
    n_numbered: int
    tags: list[str]
    section_number: str | None
    section_title: str | None
    in_appendix: bool
    context_before: str
    context_after: str
    loc: SourceLoc


class Graphic(BaseModel):
    path: str  # as written in \includegraphics
    file: str | None  # resolved path relative to source root, None if not found


class SubFigure(BaseModel):
    caption: str | None
    caption_expanded: str | None
    label: str | None
    graphics: list[Graphic]


class Figure(BaseModel):
    id: str
    env: str
    labels: list[str]
    caption: str | None
    caption_expanded: str | None
    graphics: list[Graphic]
    subfigures: list[SubFigure]
    has_tikz: bool
    section_number: str | None
    section_title: str | None
    in_appendix: bool
    loc: SourceLoc


class Table(BaseModel):
    id: str
    env: str
    labels: list[str]
    caption: str | None
    caption_expanded: str | None
    latex_raw: str
    section_number: str | None
    section_title: str | None
    in_appendix: bool
    loc: SourceLoc


class Section(BaseModel):
    number: str | None
    title: str
    level: int
    in_appendix: bool
    text: str
    loc: SourceLoc


class ParsedPaper(BaseModel):
    arxiv_id: str
    version: str
    parser_version: str = PARSER_VERSION
    source_sha256: str | None = None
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


_HEADING = re.compile(
    r"\\(section|subsection|subsubsection|appendix)(?![a-zA-Z@])(\*?)"
)


def scan_headings(s: str, lo: int, hi: int) -> list[Heading]:
    out: list[Heading] = []
    counters = [0, 0, 0]
    appendix = False
    for m in _HEADING.finditer(s, lo, hi):
        if _escaped(s, m.start()):
            continue
        cmd, star = m.group(1), m.group(2)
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


def count_numbered(env: str, body: str) -> int:
    if env.endswith("*") or env in ("displaymath", "\\[", "$$"):
        return 0
    if env in ("equation", "multline"):
        return (
            0 if (_NONUM.search(body) or _TAG.search(body)) and env == "equation" else 1
        )
    n = 0
    for row in _top_level_rows(body):
        if not row.strip() or _NONUM.search(row):
            continue
        n += 1
    return n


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
        k = self.s.rfind("\\appendix", self.body_lo, off)
        return k >= 0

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


def extract_equations(ctx: Ctx, envs: list[Env]) -> list[Equation]:
    s = ctx.s
    found: list[tuple[str, int, int, int, int]] = []
    blocked: list[tuple[int, int]] = []
    skip_parents = (
        MATH_ENVS
        | FIGURE_ENVS
        | TABLE_ENVS
        | VERBATIM_ENVS
        | {"tabular", "algorithm", "algorithmic"}
    )
    for e in envs:
        if e.name in MATH_ENVS:
            blocked.append((e.start, e.end))
            if not e.inside(skip_parents):
                found.append((e.name, e.start, e.body_start, e.body_end, e.end))
        elif e.name in FIGURE_ENVS | TABLE_ENVS | VERBATIM_ENVS:
            blocked.append((e.start, e.end))
    for d in _display_delims(s, ctx.body_lo, ctx.body_hi):
        if not any(a <= d[1] < b for a, b in blocked):
            found.append(d)
    found.sort(key=lambda t: t[1])

    eqs = []
    for n, (env, start, bs, be, end) in enumerate(found, start=1):
        body = s[bs:be]
        eqs.append(
            Equation(
                id=f"eq-{n:04d}",
                env=env,
                labels=_LABEL.findall(body),
                latex_raw=body.strip("\n"),
                latex_expanded=ctx.expand(body, bs),
                n_numbered=count_numbered(env, body),
                tags=_tags(body),
                context_before=_context_before(ctx, start),
                context_after=_context_after(ctx, end),
                loc=ctx.flat.loc(start, end),
                **ctx.section_fields(start),  # type: ignore[arg-type]
            )
        )
    return eqs


def _captions(
    ctx: Ctx, lo: int, hi: int, exclude: list[tuple[int, int]]
) -> list[tuple[str, int, int]]:
    out = []
    for m in _CAPTION.finditer(ctx.s, lo, hi):
        if any(a <= m.start() < b for a, b in exclude):
            continue
        g = _caption_at(ctx.s, m)
        if g:
            out.append((g[0], m.start(), g[1]))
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
            cap = caps[0][0] if caps else None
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
    subs.sort(key=lambda t: t[0])
    return [x for _, x in subs], spans


def extract_floats(ctx: Ctx, envs: list[Env]) -> tuple[list[Figure], list[Table]]:
    s = ctx.s
    figures: list[Figure] = []
    tables: list[Table] = []
    children_of: dict[int, list[Env]] = {}
    for e in envs:
        p = e.parent
        while p is not None:
            children_of.setdefault(id(p), []).append(e)
            p = p.parent

    for e in envs:
        if e.name not in FIGURE_ENVS | TABLE_ENVS or e.inside(FIGURE_ENVS | TABLE_ENVS):
            continue
        children = children_of.get(id(e), [])
        if e.name in TABLE_ENVS:
            caps = _captions(ctx, e.body_start, e.body_end, [])
            cap = caps[0][0] if caps else None
            if cap is None:
                ctx.sink.add(
                    "table_no_caption",
                    "table without \\caption",
                    *ctx.flat.origin(e.start),
                )
            tables.append(
                Table(
                    id=f"tab-{len(tables) + 1:03d}",
                    env=e.name,
                    labels=_labels(s, e.body_start, e.body_end, []),
                    caption=cap,
                    caption_expanded=ctx.expand(cap, e.start)
                    if cap is not None
                    else None,
                    latex_raw=s[e.body_start : e.body_end].strip(),
                    loc=ctx.flat.loc(e.start, e.end),
                    **ctx.section_fields(e.start),  # type: ignore[arg-type]
                )
            )
            continue

        subs, sub_spans = _subfigures(ctx, e, children)
        caps = _captions(ctx, e.body_start, e.body_end, sub_spans)
        has_tikz = any(c.name == "tikzpicture" for c in children)

        # Side-by-side figures: several captions, each in its own minipage.
        minis = [
            c for c in children if c.name == "minipage" and not c.inside({"minipage"})
        ]
        if (
            len(caps) > 1
            and len(minis) == len(caps)
            and all(
                any(mp.body_start <= c[1] < mp.body_end for mp in minis) for c in caps
            )
        ):
            for mp, cap in zip(minis, caps, strict=True):
                figures.append(
                    _figure(
                        ctx,
                        e,
                        cap[0],
                        mp.body_start,
                        mp.body_end,
                        [],
                        [],
                        has_tikz,
                        len(figures),
                    )
                )
            continue
        if len(caps) > 1:
            ctx.sink.add(
                "multiple_captions",
                f"{len(caps)} captions in one {e.name}; using the last",
                *ctx.flat.origin(e.start),
            )
        cap = caps[-1][0] if caps else None
        figures.append(
            _figure(
                ctx,
                e,
                cap,
                e.body_start,
                e.body_end,
                subs,
                sub_spans,
                has_tikz,
                len(figures),
            )
        )
    return figures, tables


def _figure(
    ctx: Ctx,
    e: Env,
    cap: str | None,
    lo: int,
    hi: int,
    subs: list[SubFigure],
    sub_spans: list[tuple[int, int]],
    has_tikz: bool,
    n: int,
) -> Figure:
    if cap is None and not subs:
        ctx.sink.add(
            "figure_no_caption",
            f"{e.name} without \\caption",
            *ctx.flat.origin(e.start),
        )
    own = ctx.graphics(lo, hi, sub_spans)
    return Figure(
        id=f"fig-{n + 1:03d}",
        env=e.name,
        labels=_labels(ctx.s, lo, hi, sub_spans),
        caption=cap,
        caption_expanded=ctx.expand(cap, e.start) if cap is not None else None,
        graphics=own,
        subfigures=subs,
        has_tikz=has_tikz,
        loc=ctx.flat.loc(e.start, e.end),
        **ctx.section_fields(e.start),  # type: ignore[arg-type]
    )


def extract_sections(ctx: Ctx) -> list[Section]:
    out = []
    for k, h in enumerate(ctx.headings):
        hi = ctx.headings[k + 1].offset if k + 1 < len(ctx.headings) else ctx.body_hi
        out.append(
            Section(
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

    if re.search(r"\\includepdf(?![a-zA-Z@])", s[lo:hi]):
        sink.add(
            "includepdf",
            "body embeds a PDF via \\includepdf; source has little or no LaTeX content",
            main,
        )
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

    return ParsedPaper(
        arxiv_id=arxiv_id,
        version=version,
        source_sha256=source_sha256,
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
