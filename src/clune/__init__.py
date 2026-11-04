import json
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

if TYPE_CHECKING:
    from clune.ingest.download import LogRecord
    from clune.ingest.latex_parse import ParsedPaper

app = typer.Typer(help="clune: multimodal RAG over arXiv", no_args_is_help=True)
manifest_app = typer.Typer(help="Manage the paper manifest.", no_args_is_help=True)
app.add_typer(manifest_app, name="manifest")


@manifest_app.command("verify")
def manifest_verify(
    accept: Annotated[
        list[str] | None,
        typer.Option(help="arXiv id whose title mismatch you have checked by hand (repeatable)."),
    ] = None,
) -> None:
    """Verify manifest.csv ids against the arXiv API and pin versions."""
    from clune import paths
    from clune.ingest.manifest import read_manifest, resolve, write_resolved

    rows = read_manifest(paths.manifest_csv())
    resolved, problems = resolve(rows, accept=accept or [])
    for p in resolved.papers:
        flag = "" if p.title_check == "match" else f"  [{p.title_check}]"
        typer.echo(f"{p.arxiv_id}{p.version:<4} {p.title_score:5.0f}  {p.short_name:<28} {p.title}{flag}")
    if problems:
        typer.echo("\nProblems:", err=True)
        for msg in problems:
            typer.echo(f"  {msg}", err=True)
        typer.echo("\nmanifest.resolved.json NOT written.", err=True)
        raise typer.Exit(1)
    write_resolved(resolved, paths.resolved_manifest())
    typer.echo(f"\nWrote {paths.resolved_manifest()} ({len(resolved.papers)} papers)")


@app.command()
def download(
    ids: Annotated[list[str] | None, typer.Option("--id", help="Only these arXiv ids.")] = None,
    force: Annotated[bool, typer.Option(help="Re-download even if cached.")] = False,
) -> None:
    """Download PDFs and LaTeX sources for the corpus."""
    from clune import paths
    from clune.ingest.download import LogRecord, download_all
    from clune.ingest.manifest import load_resolved

    papers = load_resolved(paths.resolved_manifest()).papers
    if ids:
        unknown = set(ids) - {p.arxiv_id for p in papers}
        if unknown:
            raise typer.BadParameter(f"not in resolved manifest: {sorted(unknown)}")
        papers = [p for p in papers if p.arxiv_id in ids]

    def report(rec: LogRecord, cached: bool) -> None:
        src = rec.source
        detail = rec.error or (f"{src.format}, main={src.main_tex}" if src else "")
        typer.echo(f"{rec.arxiv_id}{rec.version:<4} {'cached' if cached else rec.status:<9} {detail}")

    results = download_all(papers, paths.data_dir(), force=force, on_record=report)
    counts: dict[str, int] = {}
    for r in results:
        counts[r.status] = counts.get(r.status, 0) + 1
    typer.echo("\n" + ", ".join(f"{k}: {v}" for k, v in sorted(counts.items())))
    typer.echo(f"Log: {paths.download_log()}")
    if counts.get("failed"):
        raise typer.Exit(1)


@app.command()
def parse(
    ids: Annotated[list[str] | None, typer.Option("--id", help="Only these arXiv ids.")] = None,
    force: Annotated[bool, typer.Option(help="Re-parse even if cached.")] = False,
) -> None:
    """Parse LaTeX sources into data/parsed/{id}.json."""
    from clune import paths
    from clune.ingest.download import latest_by_id, read_log
    from clune.ingest.latex_parse import PARSER_VERSION, ParsedPaper, parse_tex

    records = latest_by_id(read_log(paths.download_log()))
    if ids:
        unknown = set(ids) - set(records)
        if unknown:
            raise typer.BadParameter(f"not in download log: {sorted(unknown)}")
        records = {k: v for k, v in records.items() if k in ids}

    out_dir = paths.parsed_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    failed = 0
    for arxiv_id, rec in sorted(records.items()):
        src = rec.source
        if rec.status != "ok" or src is None or src.dir is None or src.main_tex is None:
            typer.echo(f"{arxiv_id:<12} skipped   ({rec.status}, no usable LaTeX source)")
            continue
        out = out_dir / f"{arxiv_id.replace('/', '_')}.json"
        sha = src.archive.sha256 if src.archive else None
        if out.exists() and not force:
            # Check version before validating: older outputs may not fit the schema.
            raw = json.loads(out.read_text())
            if raw.get("parser_version") == PARSER_VERSION and raw.get("source_sha256") == sha:
                old = ParsedPaper.model_validate(raw)
                typer.echo(f"{arxiv_id:<12} cached    {_parse_summary(old)}")
                continue
        try:
            parsed = parse_tex(paths.data_dir() / src.dir, src.main_tex, arxiv_id, rec.version, sha)
        except Exception as e:  # noqa: BLE001 - one bad paper must not stop the corpus
            failed += 1
            typer.echo(f"{arxiv_id:<12} FAILED    {type(e).__name__}: {e}", err=True)
            continue
        tmp = out.with_suffix(".json.tmp")
        tmp.write_text(parsed.model_dump_json(indent=1))
        tmp.replace(out)
        typer.echo(f"{arxiv_id:<12} parsed    {_parse_summary(parsed)}")
    if failed:
        raise typer.Exit(1)


def _parse_summary(p: "ParsedPaper") -> str:
    counts = p.warning_counts()
    warn = ", ".join(f"{k}={v}" for k, v in counts.items()) or "-"
    kind = "pdf_only " if p.source_kind == "pdf_only" else ""
    return kind + (
        f"eq={len(p.equations):<4} fig={len(p.figures):<3} tab={len(p.tables):<3} "
        f"sec={len(p.sections):<3} macros={len(p.macros):<4} warnings={sum(counts.values()):<3} {warn}"
    )


def _parsed_papers(ids: list[str] | None) -> list[tuple[str, "LogRecord", Path]]:
    """Latest ok download record and parsed JSON path for each requested paper."""
    from clune import paths
    from clune.ingest.download import latest_by_id, read_log

    records = latest_by_id(read_log(paths.download_log()))
    if ids:
        unknown = set(ids) - set(records)
        if unknown:
            raise typer.BadParameter(f"not in download log: {sorted(unknown)}")
        records = {k: v for k, v in records.items() if k in ids}
    out = []
    for arxiv_id, rec in sorted(records.items()):
        parsed = paths.parsed_dir() / f"{arxiv_id.replace('/', '_')}.json"
        if rec.status != "ok" or rec.pdf is None:
            typer.echo(f"{arxiv_id:<12} skipped   ({rec.status})")
        elif not parsed.exists():
            typer.echo(f"{arxiv_id:<12} skipped   (no parsed JSON; run clune parse)")
        else:
            out.append((arxiv_id, rec, parsed))
    return out


@app.command()
def locate(
    ids: Annotated[list[str] | None, typer.Option("--id", help="Only these arXiv ids.")] = None,
    force: Annotated[bool, typer.Option(help="Re-locate even if cached.")] = False,
    lowest: Annotated[
        int, typer.Option(help="Also list the N lowest-confidence objects with candidates.")
    ] = 0,
) -> None:
    """Map parsed equations, floats and sections to PDF pages: data/located/{id}.json."""
    from clune import paths
    from clune.ingest.latex_parse import ParsedPaper
    from clune.ingest.locate import (
        HIGH_CONFIDENCE,
        LOCATOR_VERSION,
        LocatedPaper,
        locate_paper,
    )

    out_dir = paths.located_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    low: list[tuple[float, str, str, object]] = []
    for arxiv_id, rec, parsed_path in _parsed_papers(ids):
        parsed = ParsedPaper.model_validate_json(parsed_path.read_text())
        if parsed.source_kind == "pdf_only":
            typer.echo(f"{arxiv_id:<12} skipped   (pdf_only)")
            continue
        assert rec.pdf is not None
        out = out_dir / parsed_path.name
        key = (LOCATOR_VERSION, parsed.parser_version, parsed.source_sha256, rec.pdf.sha256)
        located = None
        if out.exists() and not force:
            raw = json.loads(out.read_text())
            names = ("locator_version", "parser_version", "source_sha256", "pdf_sha256")
            if tuple(raw.get(k) for k in names) == key:
                located, status = LocatedPaper.model_validate(raw), "cached"
        if located is None:
            located = locate_paper(parsed, paths.data_dir() / rec.pdf.path, rec.pdf.sha256)
            tmp = out.with_suffix(".json.tmp")
            tmp.write_text(located.model_dump_json(indent=1))
            tmp.replace(out)
            status = "located"
        st = located.stats
        kinds = " ".join(
            f"{k[:3]}={a}/{b}" for k, (a, b) in sorted(st.by_kind.items())
        )
        typer.echo(
            f"{arxiv_id:<12} {status:<9} high={st.high_confidence}/{st.n_objects} "
            f"({st.high_confidence / max(1, st.n_objects):.0%})  {kinds}  "
            f"unlocated={st.unlocated} order_violations={st.order_violations}"
        )
        low += [(o.confidence, arxiv_id, oid, o) for oid, o in located.objects.items()]
    if lowest:
        typer.echo(f"\nLowest-confidence objects (high = conf >= {HIGH_CONFIDENCE}):")
        for conf, arxiv_id, oid, o in sorted(low, key=lambda t: t[0])[:lowest]:
            cands = ", ".join(f"p{c.page}:{c.score:.2f}" for c in o.candidates) or "-"  # type: ignore[attr-defined]
            typer.echo(
                f"  {conf:5.3f} {arxiv_id} {oid:<9} {o.label[:44]:<44} "  # type: ignore[attr-defined]
                f"p={o.page} {o.method:<14} candidates: {cands}"  # type: ignore[attr-defined]
            )


@app.command()
def check(
    ids: Annotated[list[str] | None, typer.Option("--id", help="Only these arXiv ids.")] = None,
) -> None:
    """Cross-check parsed printed equation/figure/table numbers against the PDF."""
    from clune import paths
    from clune.ingest.check import check_paper
    from clune.ingest.latex_parse import ParsedPaper
    from clune.ingest.locate import load_pdf

    failed = 0
    for arxiv_id, rec, parsed_path in _parsed_papers(ids):
        parsed = ParsedPaper.model_validate_json(parsed_path.read_text())
        if parsed.source_kind == "pdf_only":
            typer.echo(f"{arxiv_id:<12} skipped (pdf_only)")
            continue
        assert rec.pdf is not None
        r = check_paper(parsed, load_pdf(paths.data_dir() / rec.pdf.path))
        failed += not r.ok

        def fmt(xs: list[str]) -> str:
            return ",".join(xs[:8]) + ("..." if len(xs) > 8 else "") if xs else "-"

        typer.echo(
            f"{arxiv_id:<12} {'ok  ' if r.ok else 'FAIL'} eq_numbers={r.n_eq_numbers:<3} "
            f"missing={fmt(r.eq_missing)}  fig only_parsed={fmt(r.figures_only_parsed)} "
            f"only_pdf={fmt(r.figures_only_pdf)}  tab only_parsed={fmt(r.tables_only_parsed)} "
            f"only_pdf={fmt(r.tables_only_pdf)}  extra_pdf_eq_numbers={fmt(r.eq_extra)}"
        )
    if failed:
        typer.echo(f"\n{failed} paper(s) disagree with their PDF", err=True)
        raise typer.Exit(1)


@app.command()
def gen_eval() -> None:
    """Generate eval questions from LaTeX."""
    raise NotImplementedError


@app.command()
def evaluate(pipeline: str = "text") -> None:
    """Score a pipeline on the eval set."""
    raise NotImplementedError


def main() -> None:
    app()
