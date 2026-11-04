from typing import Annotated

import typer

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
def parse() -> None:
    """Parse LaTeX and PDFs into structured JSON."""
    raise NotImplementedError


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
