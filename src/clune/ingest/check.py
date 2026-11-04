"""Cross-check parsed printed numbers against the arXiv PDF (`clune check`).

Uses the same anchor finders as `clune locate`, so a failure here means locate
cannot anchor that object either:
  - every printed equation number must appear as a "(N)" at the right edge of
    a text column
  - the set of printed Figure / Table numbers must equal the set of caption rows
    in the PDF
Standalone right-aligned "(k)" in the PDF that we did not produce are listed as
`eq_extra` for information only (table cells and the like also look like this).
"""

import re

from pydantic import BaseModel

from clune.ingest.latex_parse import ParsedPaper
from clune.ingest.locate import (
    Page,
    _right_aligned,
    caption_rows,
    find_equation_number,
)


class CheckResult(BaseModel):
    arxiv_id: str
    n_eq_numbers: int
    eq_missing: list[str]
    eq_extra: list[str]
    figures_only_parsed: list[str]
    figures_only_pdf: list[str]
    tables_only_parsed: list[str]
    tables_only_pdf: list[str]

    @property
    def ok(self) -> bool:
        return not (
            self.eq_missing
            or self.figures_only_parsed
            or self.figures_only_pdf
            or self.tables_only_parsed
            or self.tables_only_pdf
        )


def _sorted(xs: set[str]) -> list[str]:
    return sorted(xs, key=lambda x: (len(x), x))


def check_paper(parsed: ParsedPaper, pages: list[Page]) -> CheckResult:
    numbers = [n.number for e in parsed.equations for n in e.numbers]
    missing = [n for n in numbers if not find_equation_number(pages, n)]
    ours = {re.sub(r"[$\s]", "", n) for n in numbers}
    extra: set[str] = set()
    for page in pages:
        for ln in page.lines:
            text, bbox = ln.spans[-1]
            m = re.fullmatch(r"\((\d+(?:\.\d+)?|[A-Z]\.\d+)\)", text.strip())
            if (
                m
                and m.group(1) not in ours
                and len(ln.spans) == 1
                and _right_aligned(page, bbox)
            ):
                extra.add(m.group(1))

    pdf: dict[str, set[str]] = {"figure": set(), "table": set()}
    for c in caption_rows(pages):
        pdf[c.kind].add(c.number)
    parsed_nums: dict[str, set[str]] = {"figure": set(), "table": set()}
    for f in [*parsed.figures, *parsed.tables]:
        if f.printed_kind and f.number:
            parsed_nums[f.printed_kind].add(f.number)
    return CheckResult(
        arxiv_id=parsed.arxiv_id,
        n_eq_numbers=len(numbers),
        eq_missing=missing,
        eq_extra=_sorted(extra),
        figures_only_parsed=_sorted(parsed_nums["figure"] - pdf["figure"]),
        figures_only_pdf=_sorted(pdf["figure"] - parsed_nums["figure"]),
        tables_only_parsed=_sorted(parsed_nums["table"] - pdf["table"]),
        tables_only_pdf=_sorted(pdf["table"] - parsed_nums["table"]),
    )
