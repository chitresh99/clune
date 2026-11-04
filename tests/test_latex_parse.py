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
    assert eq.latex_raw == "\\mathcal{L} = -\\log \\sigma(\\piref)"
    assert eq.latex_expanded == "\\mathcal{L} = -\\log \\sigma(\\pi_\\text{ref})"
    assert (eq.number, eq.number_source) == ("1", "auto")
    assert eq.katex_ok is None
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
    got = [(e.env, e.number, e.number_source, e.labels) for e in p.equations]
    assert got == [
        ("align", "1, 2", "auto", ["eq:a", "eq:e"]),
        ("align*", None, "none", []),
        ("equation", "3", "auto", []),
        ("equation", "$\\star$", "tag", []),
    ]
    rows = [(n.number, n.label, n.row) for n in p.equations[0].numbers]
    assert rows == [("1", "eq:a", 0), ("2", "eq:e", 2)]
    for field in ("latex_raw", "latex_expanded"):
        text = getattr(p.equations[0], field)
        assert "\\label" not in text and "\\nonumber" not in text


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
    assert [(e.env, e.number) for e in p.equations] == [
        ("gather", "1, 2"),
        ("multline", "3"),
        ("eqnarray", "4"),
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
    assert fig.caption == "Win rate of \\method{} with {nested} braces"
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
        ("Left.", "fig:l"),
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
    assert p.source_kind == "pdf_only"
    assert [w.code for w in p.warnings] == ["pdf_only"]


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


# --------------------------------------------------------- equation numbering


def numbers(p) -> list[str | None]:
    return [e.number for e in p.equations]


def test_numbers_count_equations_hidden_in_floats(paper) -> None:
    p = paper(
        "\\begin{equation}a\\end{equation}\n"
        "\\begin{table}\\begin{equation}b\\end{equation}\\caption{T}\\end{table}\n"
        "\\begin{equation}c\\end{equation}"
    )
    assert numbers(p) == ["1", "3"]


def test_trailing_linebreak_and_notag(paper) -> None:
    p = paper(
        "\\begin{align} a \\\\ b \\\\\n\\end{align}\n"
        "\\begin{equation} c \\notag \\end{equation}\n"
        "\\begin{equation*} d \\tag{T} \\end{equation*}\n"
        "\\begin{equation} e \\end{equation}"
    )
    assert numbers(p) == ["1, 2", None, "T", "3"]


def test_subequations(paper) -> None:
    p = paper(
        "\\begin{equation}x\\end{equation}\n"
        "\\begin{subequations}\\label{eq:grp}\n"
        "\\begin{align} a \\label{eq:sa} \\\\ b \\end{align}\n"
        "\\end{subequations}\n"
        "\\begin{equation}y\\end{equation}"
    )
    assert numbers(p) == ["1", "2a, 2b", "3"]
    assert p.equations[1].number_source == "subequations"
    assert p.equations[1].numbers[0].label == "eq:sa"


def test_numberwithin_section_and_appendix(paper) -> None:
    p = paper(
        "\\section{Intro}$$u$$\\begin{equation}a\\end{equation}\\begin{equation}b\\end{equation}\n"
        "\\section*{Aside}\\begin{equation}c\\end{equation}\n"
        "\\section{Method}\\begin{equation}d\\end{equation}\n"
        "\\appendix\\section{Proofs}\\begin{equation}e\\end{equation}\n"
        "\\subsection{Lemma}\\begin{equation}f\\end{equation}",
        preamble="\\numberwithin{equation}{section}",
    )
    assert numbers(p) == [None, "1.1", "1.2", "1.3", "2.1", "A.1", "A.2"]


def test_appendix_without_numberwithin_continues(paper) -> None:
    p = paper(
        "\\section{Intro}\\begin{equation}a\\end{equation}\n"
        "\\appendix\\section{Proofs}\\begin{equation}b\\end{equation}"
    )
    assert numbers(p) == ["1", "2"]


def test_theequation_redefinition_and_setcounter(paper) -> None:
    p = paper(
        "\\section{Intro}\\begin{equation}a\\end{equation}\n"
        "\\appendix\\setcounter{equation}{0}\n"
        "\\renewcommand{\\theequation}{\\thesection.\\arabic{equation}}\n"
        "\\section{Proofs}\\begin{equation}b\\end{equation}\\begin{equation}c\\end{equation}\n"
        "\\renewcommand\\theequation{S\\arabic{equation}}\\begin{equation}d\\end{equation}"
    )
    assert numbers(p) == ["1", "A.1", "A.2", "S3"]


def test_unsupported_theequation_falls_back_with_warning(paper) -> None:
    p = paper(
        "\\begin{equation}a\\end{equation}",
        preamble="\\renewcommand{\\theequation}{\\fnsymbol{equation}}",
    )
    assert numbers(p) == ["1"]
    assert [w.code for w in p.warnings] == ["theequation_unsupported"]


def test_math_env_hidden_in_macro_warns(paper) -> None:
    p = paper(
        "\\be x \\ee",
        preamble="\\newcommand{\\be}{\\begin{equation}}\\newcommand{\\ee}{\\end{equation}}",
    )
    assert "math_env_in_macro" in [w.code for w in p.warnings]


# ------------------------------------------------------- float reclassification


def test_float_kind_follows_label_prefix(paper) -> None:
    p = paper(
        "\\begin{figure}\\begin{tabular}{c} x \\end{tabular}\\caption{Prompt}\\label{tab:prompt}\\end{figure}\n"
        "\\begin{table}\\includegraphics{plot}\\caption{Plot}\\label{fig:plot}\\end{table}\n"
        "\\begin{table}\\begin{tabular}{c} y \\end{tabular}\\caption{Plain}\\label{tab:plain}\\end{table}\n"
        "\\begin{figure}\\includegraphics{z}\\caption{Odd}\\label{fig:z}\\label{tab:z}\\end{figure}"
    )
    assert [(t.id, t.env, t.kind_source, t.labels) for t in p.tables] == [
        ("tab-001", "figure", "label", ["tab:prompt"]),
        ("tab-002", "table", "env", ["tab:plain"]),
    ]
    assert "\\label" not in p.tables[0].latex_raw
    assert [
        (f.id, f.env, f.kind_source, [g.path for g in f.graphics]) for f in p.figures
    ] == [
        ("fig-001", "table", "label", ["plot"]),
        ("fig-002", "figure", "env", ["z"]),
    ]


def test_printed_float_numbers_follow_env_not_label(paper) -> None:
    p = paper(
        "\\begin{figure}\\includegraphics{a}\\caption{A}\\label{fig:a}\\end{figure}\n"
        "\\begin{figure}\\begin{tabular}{c}x\\end{tabular}\\caption{Prompt}\\label{tab:p}\\end{figure}\n"
        "\\begin{figure}\\includegraphics{u}\\caption*{Unnumbered}\\end{figure}\n"
        "\\begin{table}\\caption{T}\\label{tab:t}\\end{table}\n"
        "\\begin{figure}\\begin{minipage}{.5\\linewidth}\\captionof{table}{Side table}\\end{minipage}"
        "\\begin{minipage}{.5\\linewidth}\\includegraphics{b}\\caption{B}\\end{minipage}\\end{figure}\n"
        "\\setcounter{figure}{9}\\begin{figure}\\includegraphics{c}\\caption{C}\\end{figure}"
    )
    figs = [(f.caption, f.printed_kind, f.number) for f in p.figures]
    tabs = [(t.caption, t.printed_kind, t.number, t.kind_source) for t in p.tables]
    assert figs == [
        ("A", "figure", "1"),
        ("Unnumbered", None, None),
        ("B", "figure", "3"),
        ("C", "figure", "10"),
    ]
    assert tabs == [
        ("Prompt", "figure", "2", "label"),
        ("T", "table", "1", "env"),
        ("Side table", "table", "2", "env"),
    ]


def test_parbox_side_by_side_tables_and_longtable(paper) -> None:
    p = paper(
        "\\begin{table}\\parbox[t]{.3\\linewidth}{\\caption{Left}\\label{tab:l}\\begin{tabular}{c}LCELL\\end{tabular}}"
        "\\hfill\\parbox[t]{.6\\linewidth}{\\caption{Right}\\label{tab:r}\\begin{tabular}{c}RCELL\\end{tabular}}"
        "\\end{table}\n"
        "\\begin{longtable}{c} row \\\\ \\caption{Long}\\label{tab:long}\\end{longtable}"
    )
    got = [
        (t.caption, t.labels, t.number, "LCELL" in t.latex_raw, "RCELL" in t.latex_raw)
        for t in p.tables
    ]
    assert got == [
        ("Left", ["tab:l"], "1", True, False),
        ("Right", ["tab:r"], "2", False, True),
        ("Long", ["tab:long"], "3", False, False),
    ]
    assert p.warnings == []


def test_multiple_captions_without_boxes_split_by_position(paper) -> None:
    p = paper(
        "\\begin{figure}\\includegraphics{a}\\caption{A}\\label{fig:a}"
        "\\includegraphics{b}\\caption{B}\\label{fig:b}\\end{figure}"
    )
    assert [(f.caption, f.labels, [g.path for g in f.graphics]) for f in p.figures] == [
        ("A", ["fig:a"], ["a"]),
        ("B", ["fig:b"], ["b"]),
    ]
    assert "multiple_captions" in [w.code for w in p.warnings]


def test_uncaptioned_longtable_still_consumes_a_table_number(paper) -> None:
    p = paper(
        "\\begin{table}\\caption{A}\\end{table}\n"
        "\\begin{longtable}{c} x \\end{longtable}\n"
        "\\begin{table}\\caption{B}\\end{table}"
    )
    assert [(t.caption, t.number) for t in p.tables] == [
        ("A", "1"),
        (None, None),
        ("B", "3"),
    ]


def test_appendix_environment_form(paper) -> None:
    p = paper(
        "\\section{Intro}$$a$$\n\\begin{appendix}\n\\section{Proofs}\\subsection{Lemma}$$b$$\n\\end{appendix}"
    )
    assert [s.number for s in p.sections] == ["1", "A", "A.1"]
    assert [(e.section_number, e.in_appendix) for e in p.equations] == [
        ("1", False),
        ("A.1", True),
    ]
