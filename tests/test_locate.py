"""Locator tests on synthetic PDFs built with pymupdf (no TeX needed)."""

from pathlib import Path

import pymupdf
import pytest

from clune.ingest.check import check_paper
from clune.ingest.latex_parse import ParsedPaper, parse_tex
from clune.ingest.locate import HIGH_CONFIDENCE, load_pdf, locate_pages

LEFT = 72.0
SIZE = 10.0
PROSE = "This sentence is ordinary running prose that fills the full text column of a page ok."
RIGHT = LEFT + pymupdf.get_text_length(PROSE, fontsize=SIZE)


class Doc:
    """Tiny PDF builder: each page is a list of drawing ops."""

    def __init__(self) -> None:
        self.doc = pymupdf.open()
        self.page: pymupdf.Page | None = None

    def new_page(self) -> "Doc":
        self.page = self.doc.new_page(width=612, height=792)
        return self

    def text(
        self, y: float, s: str, x: float = LEFT, size: float = SIZE, font: str = "helv"
    ) -> "Doc":
        assert self.page is not None
        self.page.insert_text((x, y), s, fontsize=size, fontname=font)
        return self

    def prose(self, y: float, n: int = 3) -> "Doc":
        for i in range(n):
            self.text(y + 12 * i, PROSE)
        return self

    def eq_number(
        self, y: float, number: str, body: str = "L = log sigma(beta)"
    ) -> "Doc":
        self.text(y, body, x=220)
        x = RIGHT - pymupdf.get_text_length(number, fontsize=SIZE)
        return self.text(y, number, x=x)

    def rect(self, x0: float, y0: float, x1: float, y1: float) -> "Doc":
        assert self.page is not None
        self.page.draw_rect(
            pymupdf.Rect(x0, y0, x1, y1), color=(0, 0, 0), fill=(0.6, 0.6, 0.6)
        )
        return self

    def save(self, path: Path) -> Path:
        self.doc.save(path)
        return path


def parse(tmp_path: Path, body: str) -> ParsedPaper:
    src = tmp_path / "src"
    src.mkdir(exist_ok=True)
    (src / "main.tex").write_text(
        f"\\documentclass{{article}}\n\\begin{{document}}\n{body}\n\\end{{document}}\n"
    )
    return parse_tex(src, "main.tex", arxiv_id="0000.00000", version="v1")


def run(tmp_path: Path, body: str, doc: Doc):  # type: ignore[no-untyped-def]
    parsed = parse(tmp_path, body)
    pages = load_pdf(doc.save(tmp_path / "paper.pdf"))
    return parsed, pages, locate_pages(parsed, pages, None)


def _number_after(
    doc: Doc, y: float, before: str, gap: float, number: str = "(1)"
) -> None:
    """Right-aligned number in its own font (a separate span), `gap` pt after `before`."""
    nw = pymupdf.get_text_length(number, fontname="tiro", fontsize=SIZE)
    bw = pymupdf.get_text_length(before, fontsize=SIZE)
    doc.text(y, before, x=RIGHT - nw - gap - bw)
    doc.text(y, number, x=RIGHT - nw, font="tiro")


def test_equation_number_anchor_ignores_prose_reference(tmp_path: Path) -> None:
    doc = Doc().new_page().prose(100)
    _number_after(doc, 150, "as shown in Eq.", gap=3)  # glued to words: a reference
    doc.text(170, "(1)", x=300, font="tiro")  # text continues right after it
    doc.text(
        170, "of the paper", x=300 + pymupdf.get_text_length("(1)", fontname="tiro") + 3
    )
    doc.new_page().prose(100).eq_number(200, "(1)").prose(230)
    body = "\\section{Method}\nWe define\n\\begin{equation}\\label{eq:l} L = \\log \\sigma(\\beta) \\end{equation}"
    _, pages, located = run(tmp_path, body, doc)
    # the glued decoy ends its line with a separate "(1)" span, so only the
    # last-token rule rejects it; the other has text after it on the same line
    glued = [ln for ln in pages[0].lines if ln.spans[-1][0].strip() == "(1)"]
    assert len(glued) == 1 and len(glued[0].spans) == 2
    eq = located.objects["eq-0001"]
    assert (eq.page, eq.method) == (2, "number_anchor")
    assert eq.confidence >= HIGH_CONFIDENCE and eq.candidates == []
    assert eq.bbox is not None and eq.bbox[2] == pytest.approx(RIGHT, abs=2)
    assert eq.bbox[0] <= 221  # grew left over the equation body


def test_equation_number_right_after_closing_punctuation(tmp_path: Path) -> None:
    # IPO: the display's final "." sits a few points before "(1)"
    doc = Doc().new_page().prose(100)
    _number_after(doc, 150, "D_KL(pi || pi_ref) .", gap=5)
    _number_after(
        doc, 170, "see Eq.", gap=5, number="(2)"
    )  # same gap, but a word: rejected
    body = "\\begin{equation} a \\end{equation}\\begin{equation} b \\end{equation}"
    _, _, located = run(tmp_path, body, doc)
    first, second = located.objects["eq-0001"], located.objects["eq-0002"]
    assert (first.page, first.method) == (1, "number_anchor")
    assert second.method != "number_anchor"


def test_figure_caption_anchor_with_graphic_bbox(tmp_path: Path) -> None:
    doc = Doc().new_page().prose(100)
    doc.text(
        160, "Figure 1 shows the win rate across many different settings here", x=LEFT
    )
    doc.new_page().prose(60).rect(120, 120, 480, 300).text(
        320, "Figure 1: Win rate of SimPO."
    )
    body = (
        "\\begin{figure}\\includegraphics{a}\\caption{Win rate of SimPO.}\\end{figure}"
    )
    _, _, located = run(tmp_path, body, doc)
    fig = located.objects["fig-001"]
    assert (fig.label, fig.page, fig.method) == ("Figure 1", 2, "caption_anchor")
    assert fig.confidence >= HIGH_CONFIDENCE
    assert fig.bbox is not None and fig.bbox[1] <= 121 and fig.bbox[3] >= 320


def test_table_matched_by_printed_kind_not_label(tmp_path: Path) -> None:
    # a tab: label inside a figure env is stored as a table but printed "Figure 1"
    doc = Doc().new_page().prose(60).text(200, "Figure 1: Prompt used for evaluation.")
    body = (
        "\\begin{figure}\\begin{tabular}{c}x\\end{tabular}"
        "\\caption{Prompt used for evaluation.}\\label{tab:prompt}\\end{figure}"
    )
    parsed, _, located = run(tmp_path, body, doc)
    assert parsed.tables[0].printed_kind == "figure"
    tab = located.objects["tab-001"]
    assert (tab.kind, tab.label, tab.page) == ("table", "Figure 1 (stored as table)", 1)


def test_section_heading_beats_table_of_contents(tmp_path: Path) -> None:
    doc = Doc().new_page()
    for i, (n, t) in enumerate(
        [("1", "Introduction"), ("2", "Method"), ("3", "Results")]
    ):
        doc.text(100 + 14 * i, f"{n} {t} " + "." * 40 + f" {i + 2}")
    doc.new_page().text(100, "1 Introduction", size=12).prose(120)
    doc.new_page().text(100, "2 Method", size=12).prose(120)
    doc.new_page().text(100, "3 Results", size=12).prose(120)
    body = "\\section{Introduction} x \\section{Method} y \\section{Results} z"
    _, _, located = run(tmp_path, body, doc)
    got = [
        (located.objects[s].page, located.objects[s].method)
        for s in ("sec-001", "sec-002", "sec-003")
    ]
    assert got == [(2, "heading_anchor"), (3, "heading_anchor"), (4, "heading_anchor")]
    assert all(
        located.objects[s].confidence >= HIGH_CONFIDENCE
        for s in ("sec-001", "sec-002", "sec-003")
    )


def test_unnumbered_equation_by_context(tmp_path: Path) -> None:
    doc = Doc().new_page().prose(100)
    doc.new_page().text(
        100, "We now derive the closed form of the regularised objective below."
    )
    doc.text(130, "x2 + y2 = z2", x=250)
    doc.text(160, "where the constant cancels between the two terms of the ratio.")
    body = (
        "We now derive the closed form of the regularised objective below.\n"
        "\\[ x^2 + y^2 = z^2 \\]\nwhere the constant cancels between the two terms of the ratio."
    )
    _, _, located = run(tmp_path, body, doc)
    eq = located.objects["eq-0001"]
    assert (eq.page, eq.method) == (2, "fuzzy_text")


def test_document_order_resolves_duplicate_anchor(tmp_path: Path) -> None:
    # "(1)" right-aligned on page 1 and page 3; the equation follows section 2,
    # which is anchored on page 3, so page 1 contradicts document order.
    doc = Doc().new_page().text(80, "1 Intro", size=12).prose(100).eq_number(160, "(1)")
    doc.new_page().prose(100)
    doc.new_page().text(80, "2 Method", size=12).prose(100).eq_number(160, "(1)")
    body = "\\section{Intro} text \\section{Method} text \\begin{equation} a \\end{equation}"
    _, _, located = run(tmp_path, body, doc)
    eq = located.objects["eq-0001"]
    assert eq.page == 3
    assert located.stats.order_violations == 0


def test_low_confidence_keeps_candidates(tmp_path: Path) -> None:
    doc = Doc().new_page().eq_number(100, "(1)").prose(120)
    doc.new_page().eq_number(100, "(1)").prose(120)
    _, _, located = run(tmp_path, "\\begin{equation} a \\end{equation}", doc)
    eq = located.objects["eq-0001"]
    assert eq.confidence < HIGH_CONFIDENCE
    assert sorted(c.page for c in eq.candidates) == [1, 2]


def test_check_paper_reports_disagreements(tmp_path: Path) -> None:
    doc = (
        Doc()
        .new_page()
        .prose(60)
        .eq_number(120, "(1)")
        .text(200, "Figure 2: Something.")
    )
    body = (
        "\\begin{equation}a\\end{equation}\\begin{equation}b\\end{equation}"
        "\\begin{figure}\\caption{Something.}\\end{figure}"
    )
    parsed = parse(tmp_path, body)
    r = check_paper(parsed, load_pdf(doc.save(tmp_path / "p.pdf")))
    assert r.eq_missing == ["2"]
    assert (r.figures_only_parsed, r.figures_only_pdf) == (["1"], ["2"])
    assert not r.ok
