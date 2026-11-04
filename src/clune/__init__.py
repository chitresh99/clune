import typer

app = typer.Typer(help="clune: multimodal RAG over arXiv")


@app.command()
def download() -> None:
    """Download PDFs and LaTeX sources for the corpus."""
    raise NotImplementedError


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
