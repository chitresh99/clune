# clune

Multimodal RAG over arXiv papers on LLM preference optimization and RLHF.
Retrieves equations and plots, not just text, and includes an automatically
generated benchmark built from LaTeX source to measure where each retrieval
approach succeeds and fails.

## Core idea

arXiv provides LaTeX source for most papers. The PDF is the messy real-world
input; the LaTeX is the answer key. We use the LaTeX to auto-generate labeled
questions (correct paper, page, equation or figure) and then compare three
retrieval pipelines on them.

## Corpus

Domain: LLM preference optimization and RLHF. Target 50 to 80 papers.

Seed papers (verify every ID via the arXiv API before downloading):
- 1706.03741 Deep RL from human preferences (Christiano et al.)
- 1707.06347 PPO
- 2009.01325 Learning to summarize from human feedback
- 2203.02155 InstructGPT
- 2212.08073 Constitutional AI
- 2305.18290 DPO
- 2309.00267 RLAIF
- 2310.12036 IPO (A general theoretical paradigm for learning from human preferences)
- 2402.01306 KTO
- 2402.03300 DeepSeekMath (GRPO)
- 2403.07691 ORPO
- 2405.14734 SimPO

Expand the corpus by searching the arXiv API for related work (DPO variants,
reward modeling, online vs offline preference learning). Keep a manifest file
listing every paper included and why.

For each paper download both the PDF and the e-print source tarball. Skip
papers with no LaTeX source and log them.

## Pipelines (same interface for all three)

1. `text`: PDF text extraction, chunking, hybrid retrieval (BM25 + dense
   embeddings), optional cross-encoder reranking.
2. `latex`: index built from parsed LaTeX. Equations stored as LaTeX strings
   together with their surrounding context; figures stored with captions.
3. `vision`: page screenshots embedded with ColQwen (or ColPali) late
   interaction retrieval; a vision-language model reads retrieved pages to answer.

Shared interface:
`retrieve(query: str, k: int) -> list[Hit]` where `Hit` has
`paper_id, page, score, kind (text|equation|figure|table), content, bbox (optional)`.

## Evaluation

- Generate questions from LaTeX: for each equation and figure, an LLM writes a
  question whose answer is that object, using only its local context.
- Question types: text, equation, figure, table, and paraphrased-math
  (describe an equation in words without naming the method).
- Each question stores: id, type, question, gold paper_id, gold page,
  gold object id, gold answer.
- Filter out questions that name the paper or method directly (too easy).
- Hand-check a random sample of 30 and record the pass rate.
- Metrics: recall@1, recall@5, MRR at page level and object level, broken
  down by question type and pipeline. Also latency and cost per query.
- Results go to `results/` as CSV plus a markdown summary table.

## Repo layout

```
data/raw/        PDFs and source tarballs (gitignored)
data/parsed/     structured JSON per paper
data/eval/       generated questions
src/clune/ingest/      download, LaTeX parsing, PDF parsing, page rendering
src/clune/pipelines/   text.py, latex.py, vision.py
src/clune/eval/        question generation, scoring
src/clune/app/         demo UI
results/
tests/
```

## Demo UI

Query box, pipeline selector, answer with citations. Equations rendered with
KaTeX. Cited page shown as an image with the source region highlighted when a
bbox is available.

## Conventions

- Python 3.11, uv for dependencies, type hints everywhere.
- Package lives in src/clune. CLI entry point: `uv run clune <command>`.
- No LangChain or LlamaIndex. Write retrieval logic directly.
- Every stage is a CLI command and caches its output to disk so stages can be
  rerun independently.
- Mapping LaTeX equations to PDF pages is a known hard step. Use synctex if
  available, otherwise fuzzy match equation text against PDF text, and record
  match confidence.
- Write tests for LaTeX parsing early (macros, \input files, align and
  equation environments, custom commands).
- Commit after each working stage.

## Build order

1. Download and manifest
2. LaTeX parsing into structured JSON, with tests
3. Eval question generation and hand check
4. Text pipeline and scoring end to end
5. LaTeX pipeline
6. Vision pipeline
7. Full comparison and results table
8. Demo UI
9. README with findings, including failure analysis

Stretch goal: cross-paper lineage questions (trace how a loss function evolves
across papers, with each step cited).
