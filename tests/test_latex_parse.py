from pathlib import Path

import pytest

from clune.ingest.latex_parse import (
    WarningSink,
    collect_macros,
    expand,
    flatten,
    parse_tex,
    remove_disabled,
    strip_comments,
)


def write_tree(root: Path, files: dict[str, str]) -> Path:
    for name, text in files.items():
        p = root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    return root


def doc(body: str, preamble: str = "") -> str:
    return f"\\documentclass{{article}}\n{preamble}\n\\begin{{document}}\n{body}\n\\end{{document}}\n"


def codes(sink: WarningSink) -> list[str]:
    return [w.code for w in sink.items]


def macros_of(src: str) -> dict:
    return collect_macros(src, WarningSink())


def ex(src: str, defs: str) -> str:
    return expand(src, macros_of(defs), WarningSink())


# ------------------------------------------------------------------ comments


def test_strip_comments_keeps_escaped_percent_and_line_count() -> None:
    src = "50\\% of runs % a comment\n% whole line\nline\\\\% after linebreak\nkeep"
    out = strip_comments(src)
    assert out.splitlines() == ["50\\% of runs ", "", "line\\\\", "keep"]


def test_remove_disabled_iffalse_and_comment_env_preserve_lines() -> None:
    sink = WarningSink()
    src = "a\n\\iffalse\nhidden \\ifx\\a\\b x\\fi\nstill hidden\n\\fi\nb\n\\begin{comment}\nno\n\\end{comment}\nc"
    out = remove_disabled(src, sink)
    assert out.count("\n") == src.count("\n")
    assert "hidden" not in out and "no" not in out
    assert [ln for ln in out.splitlines() if ln.strip()] == ["a", "b", "c"]


def test_remove_disabled_unterminated_iffalse_warns() -> None:
    sink = WarningSink()
    out = remove_disabled("a\n\\iffalse\nb", sink)
    assert "b" in out
    assert codes(sink) == ["unterminated_iffalse"]


# ------------------------------------------------------------------- inputs


def test_flatten_inputs_nested_with_and_without_extension(tmp_path: Path) -> None:
    write_tree(
        tmp_path,
        {
            "main.tex": "top\n\\input{sec/a}\n\\include{b.tex}\nend",
            "sec/a.tex": "A1\n\\input{sec/c}\nA3",
            "sec/c.tex": "C1",
            "b.tex": "B1 % comment \\input{nope}",
        },
    )
    sink = WarningSink()
    fl = flatten(tmp_path, "main.tex", sink)
    lines = [ln.strip() for ln in fl.text.splitlines() if ln.strip()]
    assert lines == ["top", "A1", "C1", "A3", "B1", "end"]
    assert sink.items == []
    assert fl.files == ["main.tex", "sec/a.tex", "sec/c.tex", "b.tex"]
    c_off = fl.text.index("C1")
    assert fl.origin(c_off) == ("sec/c.tex", 1)
    assert fl.origin(fl.text.index("A3")) == ("sec/a.tex", 3)
    assert fl.origin(fl.text.index("end")) == ("main.tex", 4)


def test_flatten_input_mid_line_and_bare_form(tmp_path: Path) -> None:
    write_tree(
        tmp_path,
        {"main.tex": "x \\input{a} y\n\\input b\n", "a.tex": "AA", "b.tex": "BB"},
    )
    fl = flatten(tmp_path, "main.tex", WarningSink())
    assert " ".join(fl.text.split()) == "x AA y BB"


def test_flatten_missing_cycle_and_escape(tmp_path: Path) -> None:
    write_tree(
        tmp_path / "src",
        {
            "main.tex": "\\input{gone}\n\\input{loop}\n\\input{../secret}\n",
            "loop.tex": "L\\input{loop}",
        },
    )
    (tmp_path / "secret.tex").write_text("SECRET")
    sink = WarningSink()
    fl = flatten(tmp_path / "src", "main.tex", sink)
    assert "SECRET" not in fl.text
    assert sorted(codes(sink)) == ["input_cycle", "input_outside_root", "missing_input"]


# ------------------------------------------------------------------- macros


def test_newcommand_forms() -> None:
    defs = (
        "\\newcommand{\\piref}{\\pi_\\text{ref}}\n"
        "\\newcommand\\yw{y_w}\n"
        "\\newcommand*{\\pair}[2]{(#1, #2)}\n"
        "\\newcommand{\\pw}[2][2]{#2^{#1}}\n"
    )
    assert ex("\\piref(\\yw|x)", defs) == "\\pi_\\text{ref}(y_w|x)"
    assert ex("\\pair{a}{b+c}", defs) == "(a, b+c)"
    assert ex("\\pair a b", defs) == "(a, b)"
    assert ex("\\pw{x}", defs) == "x^{2}"
    assert ex("\\pw[3]{x}", defs) == "x^{3}"


def test_renew_provide_and_redefinition() -> None:
    sink = WarningSink()
    m = collect_macros(
        "\\newcommand{\\a}{1}\\renewcommand{\\a}{2}\\providecommand{\\a}{3}\\providecommand{\\b}{4}",
        sink,
    )
    assert m["a"].body == "2" and m["b"].body == "4"
    assert codes(sink) == ["macro_redefined"]


def test_def_let_and_operators() -> None:
    defs = (
        "\\def\\gD{{\\mathcal{D}}}\n"
        "\\def\\kl#1#2{D(#1\\|#2)}\n"
        "\\DeclareMathOperator*{\\argmax}{arg\\,max}\n"
        "\\DeclareMathOperator{\\KL}{KL}\n"
        "\\let\\oldD\\gD\n"
        "\\let\\eps=\\epsilon\n"
    )
    assert ex("x\\sim\\gD", defs) == "x\\sim{\\mathcal{D}}"
    assert ex("\\kl{p}{q}", defs) == "D(p\\|q)"
    assert (
        ex("\\argmax_y \\KL", defs) == "\\operatorname*{arg\\,max}_y \\operatorname{KL}"
    )
    assert ex("\\oldD\\eps", defs) == "{\\mathcal{D}}\\epsilon"


def test_def_with_delimited_params_is_skipped_with_warning() -> None:
    sink = WarningSink()
    m = collect_macros("\\def\\foo#1.{x#1}\\def\\@internal{z}", sink)
    assert "foo" not in m and "@internal" not in m
    assert codes(sink) == ["unsupported_def"]


def test_nested_expansion_and_spacing_between_control_words() -> None:
    defs = "\\newcommand{\\pt}{\\pi_\\theta}\\newcommand{\\lp}{\\log \\pt}\\newcommand{\\al}{\\alpha}"
    assert ex("\\lp(y)", defs) == "\\log \\pi_\\theta(y)"
    # \al followed by a letter must not fuse into \alphab
    assert ex("\\al b", defs) == "\\alpha b"
    assert ex("\\al{}b", defs) == "\\alpha{}b"
    # a macro name that is a prefix of another control word is not expanded
    assert ex("\\alpha", defs) == "\\alpha"


def test_expand_strips_xspace_and_ensuremath() -> None:
    defs = "\\newcommand{\\method}{SimPO\\xspace}\\newcommand{\\R}{\\ensuremath{\\mathbb{R}}}"
    assert ex("\\method is in \\R", defs) == "SimPO is in {\\mathbb{R}}"


def test_recursive_macro_hits_limit() -> None:
    sink = WarningSink()
    out = expand("\\loop", collect_macros("\\newcommand{\\loop}{a\\loop}", sink), sink)
    assert "expansion_limit" in codes(sink)
    assert out.startswith("aaaa")


def test_missing_macro_argument_warns() -> None:
    sink = WarningSink()
    expand("\\pair{a}", collect_macros("\\newcommand{\\pair}[2]{(#1,#2)}", sink), sink)
    assert codes(sink) == ["macro_arg_missing"]


def test_escaped_braces_in_bodies() -> None:
    assert ex("\\set{x}", "\\newcommand{\\set}[1]{\\{#1\\}}") == "\\{x\\}"


# ---------------------------------------------------------------- equations


@pytest.fixture
def paper(tmp_path: Path):
    def make(body: str, preamble: str = "", extra: dict[str, str] | None = None):
        write_tree(tmp_path, {"main.tex": doc(body, preamble), **(extra or {})})
        return parse_tex(tmp_path, "main.tex", arxiv_id="0000.00000", version="v1")

    return make


def test_equation_env_label_expansion_and_location(paper) -> None:
    p = paper(
        "\\section{Method}\nWe define the loss as follows.\n"
        "\\begin{equation}\\label{eq:loss}\n  \\mathcal{L} = -\\log \\sigma(\\piref) % note\n\\end{equation}\n"
        "where $\\sigma$ is the logistic function.",
        preamble="\\newcommand{\\piref}{\\pi_\\text{ref}}",
    )
    (eq,) = p.equations
    assert eq.id == "eq-0001"
    assert eq.env == "equation"
    assert eq.labels == ["eq:loss"]
    assert "\\label" in eq.latex_raw and "% note" not in eq.latex_raw
    assert eq.latex_expanded == "\\mathcal{L} = -\\log \\sigma(\\pi_\\text{ref})"
    assert eq.n_numbered == 1
    assert eq.section_number == "1" and eq.section_title == "Method"
    assert "loss as follows" in eq.context_before
    assert eq.context_after.startswith("where $\\sigma$")
    assert eq.loc.file == "main.tex"
    assert eq.loc.line_start == 6 and eq.loc.line_end == 8


def test_align_rows_numbering_and_nested_envs(paper) -> None:
    p = paper(
        "\\begin{align}\n a &= b \\label{eq:a}\\\\\n c &= d \\nonumber\\\\\n"
        " e &= \\begin{cases} 1 \\\\ 2 \\end{cases} \\label{eq:e}\n\\end{align}\n"
        "\\begin{align*} x &= y \\\\ z &= w \\end{align*}\n"
        "\\begin{equation}\\begin{split} a &= b \\\\ &= c \\end{split}\\end{equation}\n"
        "\\begin{equation} q = r \\tag{$\\star$} \\end{equation}"
    )
    envs = [(e.env, e.n_numbered, e.labels) for e in p.equations]
    assert envs == [
        ("align", 2, ["eq:a", "eq:e"]),
        ("align*", 0, []),
        ("equation", 1, []),
        ("equation", 0, []),
    ]
    assert p.equations[3].tags == ["$\\star$"]
    assert "\\label" not in p.equations[0].latex_expanded
    assert "\\nonumber" not in p.equations[0].latex_expanded


def test_display_math_delimiters_and_linebreak_optional_arg(paper) -> None:
    p = paper(
        "Text \\[ a^2 + b^2 \\] more $$ c = d $$ and\n"
        "\\begin{align} x \\\\[2pt] y \\end{align}\n"
        "escaped \\$5 and \\$6 inline $e$."
    )
    assert [(e.env, e.latex_raw.strip()) for e in p.equations] == [
        ("\\[", "a^2 + b^2"),
        ("$$", "c = d"),
        ("align", "x \\\\[2pt] y"),
    ]


def test_other_math_envs_and_skips_inside_floats(paper) -> None:
    p = paper(
        "\\begin{gather} a \\\\ b \\end{gather}\n"
        "\\begin{multline} a \\\\ b \\end{multline}\n"
        "\\begin{eqnarray} a &=& b \\end{eqnarray}\n"
        "\\begin{table}\\begin{tabular}{c} \\[ x \\] \\end{tabular}\\caption{T}\\end{table}"
    )
    assert [(e.env, e.n_numbered) for e in p.equations] == [
        ("gather", 2),
        ("multline", 1),
        ("eqnarray", 1),
    ]


def test_sections_and_appendix_numbering(paper) -> None:
    p = paper(
        "\\section{Intro}\n\\subsection{Sub}\n$$a$$\n\\section*{Unnumbered}\n$$b$$\n"
        "\\appendix\n\\section{Proofs}\n\\subsection{Lemma}\n$$c$$"
    )
    got = [(e.section_number, e.section_title, e.in_appendix) for e in p.equations]
    assert got == [
        ("1.1", "Sub", False),
        (None, "Unnumbered", False),
        ("A.1", "Lemma", True),
    ]
    assert [s.number for s in p.sections] == ["1", "1.1", None, "A", "A.1"]


# ------------------------------------------------------------------ figures


def test_figure_caption_label_graphics(paper, tmp_path: Path) -> None:
    (tmp_path / "figs").mkdir()
    (tmp_path / "figs" / "plot.pdf").write_bytes(b"%PDF")
    p = paper(
        "\\begin{figure*}[t]\\centering\n"
        "\\includegraphics[width=0.5\\textwidth]{figs/plot}\n"
        "\\includegraphics{figs/missing.png}\n"
        "\\caption[Short]{Win rate of \\method{} with {nested} braces \\label{fig:wr}}\n"
        "\\end{figure*}",
        preamble="\\newcommand{\\method}{SimPO\\xspace}",
    )
    (fig,) = p.figures
    assert fig.id == "fig-001" and fig.env == "figure*"
    assert fig.labels == ["fig:wr"]
    assert fig.caption == "Win rate of \\method{} with {nested} braces \\label{fig:wr}"
    assert fig.caption_expanded == "Win rate of SimPO{} with {nested} braces"
    assert [(g.path, g.file) for g in fig.graphics] == [
        ("figs/plot", "figs/plot.pdf"),
        ("figs/missing.png", None),
    ]
    assert "missing_graphic" in [w.code for w in p.warnings]


def test_graphicspath_resolution(paper, tmp_path: Path) -> None:
    (tmp_path / "img").mkdir()
    (tmp_path / "img" / "a.png").write_bytes(b"x")
    p = paper(
        "\\begin{figure}\\includegraphics{a}\\caption{A}\\end{figure}",
        preamble="\\graphicspath{{fig/}{img/}}",
    )
    assert p.figures[0].graphics[0].file == "img/a.png"


def test_subfigures_from_input_file(paper) -> None:
    fig_tex = (
        "\\begin{figure}[t]\n"
        "\\begin{subfigure}[t]{0.5\\textwidth}\\includegraphics{x}\\caption{Left. \\label{fig:l}}\\end{subfigure}\n"
        "\\subfloat[Right]{\\includegraphics{y}\\label{fig:r}}\n"
        "\\caption{Both panels.}\\label{fig:both}\n"
        "\\end{figure}\n"
    )
    p = paper("\\input{Figures/both}", extra={"Figures/both.tex": fig_tex})
    (fig,) = p.figures
    assert fig.caption == "Both panels."
    assert fig.labels == ["fig:both"]
    assert [(s.caption, s.label) for s in fig.subfigures] == [
        ("Left. \\label{fig:l}", "fig:l"),
        ("Right", "fig:r"),
    ]
    assert [g.path for s in fig.subfigures for g in s.graphics] == ["x", "y"]
    assert fig.loc.file == "Figures/both.tex" and fig.loc.line_start == 1


def test_side_by_side_minipages_become_separate_figures(paper) -> None:
    p = paper(
        "\\begin{figure}\n"
        "\\begin{minipage}{0.5\\textwidth}\\includegraphics{a}\\caption{First}\\label{fig:a}\\end{minipage}\n"
        "\\begin{minipage}{0.5\\textwidth}\\includegraphics{b}\\caption{Second}\\label{fig:b}\\end{minipage}\n"
        "\\end{figure}"
    )
    assert [(f.caption, f.labels, [g.path for g in f.graphics]) for f in p.figures] == [
        ("First", ["fig:a"], ["a"]),
        ("Second", ["fig:b"], ["b"]),
    ]


def test_figure_without_caption_warns(paper) -> None:
    p = paper("\\begin{figure}\\includegraphics{a}\\end{figure}")
    assert p.figures[0].caption is None
    assert "figure_no_caption" in [w.code for w in p.warnings]


# ------------------------------------------------------------------- tables


def test_table_caption_and_body(paper) -> None:
    p = paper(
        "\\begin{table}[h]\\caption{Results on \\textbf{AlpacaEval}.}\\label{tab:main}\n"
        "\\begin{tabular}{lc} Method & WR \\\\ DPO & 10 \\end{tabular}\\end{table}"
    )
    (tab,) = p.tables
    assert tab.id == "tab-001"
    assert tab.labels == ["tab:main"]
    assert tab.caption == "Results on \\textbf{AlpacaEval}."
    assert "DPO & 10" in tab.latex_raw


# ---------------------------------------------------------------- end to end


def test_parse_tex_roundtrips_json_and_ignores_preamble_math(paper) -> None:
    from clune.ingest.latex_parse import ParsedPaper

    p = paper(
        "\\begin{abstract} We study X. \\end{abstract}\n$$a$$",
        preamble="\\newcommand{\\foo}{\\begin{equation}x\\end{equation}}",
    )
    assert len(p.equations) == 1
    assert p.abstract == "We study X."
    assert "foo" in p.macros
    assert ParsedPaper.model_validate_json(p.model_dump_json()) == p


def test_missing_document_env_falls_back_with_warning(tmp_path: Path) -> None:
    write_tree(tmp_path, {"main.tex": "$$x$$"})
    p = parse_tex(tmp_path, "main.tex", arxiv_id="1", version="v1")
    assert len(p.equations) == 1
    assert "no_document_env" in [w.code for w in p.warnings]


def test_includepdf_wrapper_is_flagged(paper) -> None:
    p = paper("\\includepdf[pages=1-last]{paper.pdf}")
    assert p.equations == [] and p.figures == []
    assert [w.code for w in p.warnings] == ["includepdf"]


def test_declare_paired_delimiter() -> None:
    defs = (
        "\\DeclarePairedDelimiter{\\pdelims}{(}{)}\\newcommand{\\of}[1]{\\pdelims*{#1}}"
    )
    assert ex("\\pdelims{x}", defs) == "(x)"
    assert ex("\\of{x}", defs) == "\\left(x\\right)"
    assert ex("\\pdelims[\\big]{x}", defs) == "\\bigl(x\\bigr)"
    assert (
        ex("\\ip{x}y", "\\DeclarePairedDelimiter{\\ip}{\\langle}{\\rangle}")
        == "\\langle x\\rangle y"
    )
