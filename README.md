# clune

A production-shaped Retrieval-Augmented Generation (RAG) system, built to be read, run and explained. It answers questions from your own documents with citations, and documents how the same design scales to 100 million documents.

## What it does

- **Ingests** documents: chunks them, embeds them, and indexes each chunk twice (FAISS vectors for meaning, BM25 for exact words) across shards. Re-ingesting unchanged documents is skipped.
- **Retrieves** with hybrid search: dense and BM25 run in parallel on every shard, and Reciprocal Rank Fusion merges the results. An optional cross-encoder reranks the top candidates.
- **Answers** with an LLM through OpenRouter, using only the retrieved passages and citing them, or says it does not know.
- **Measures** itself: retrieval metrics (recall@k, MRR), an ANN benchmark (IVF-PQ vs exact search), and a capacity planner for 100M documents.

## Getting started

**1. Install uv** (once per machine)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh                  # macOS / Linux
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"       # Windows
```

**2. Get the code and install dependencies**

```bash
git clone https://github.com/chitresh99/clune.git
cd clune
uv sync
```

uv installs the right Python version and all dependencies into `.venv`.

**3. Run it**

```bash
uv run clune demo
```

This indexes a small built-in corpus and answers three questions.

## API keys

No key is needed to run the project. Ingest, search, reranking, evaluation, the benchmarks and the tests all work without one. Without a key, answers are the best-matching sentences from the retrieved passages, with citations.

For answers written by an LLM, add an OpenRouter key (free models are available at openrouter.ai):

```bash
cp .env.example .env        # Windows: copy .env.example .env
```

Then set `OPENROUTER_API_KEY=sk-or-...` in `.env`. The file is git-ignored.

## Common commands

```bash
uv run clune demo                                         # built-in corpus, three sample questions
uv run clune eval                                         # recall@k and MRR on labelled queries
uv run clune capacity --docs 100000000                    # memory and sizing for 100M documents
uv run clune bench-ann                                    # IVF-PQ vs exact search, recall and latency
uv run pytest -q                                          # 14 tests

uv run clune ingest docs.jsonl --data ./clune_data        # index your own documents
uv run clune query "your question" --data ./clune_data    # ask a question
```

`docs.jsonl` holds one document per line: `{"id": "doc1", "text": "...", "metadata": {}}`.

For semantic embeddings and reranking:

```bash
uv sync --extra models
uv run clune ingest docs.jsonl --data ./clune_data_st --embedder all-MiniLM-L6-v2
uv run clune query "your question" --data ./clune_data_st --rerank
```

All options (embedders, rerankers, Hugging Face settings, OpenRouter models, library usage) are in [docs/TECHNICAL.md](docs/TECHNICAL.md#2-configuration-and-options).

## Project structure

```
clune/
  pyproject.toml           uv_build config; extra: models (sentence-transformers); dev group: pytest
  .env.example             template for .env (OPENROUTER_API_KEY, CLUNE_LLM_MODEL)
  .gitignore               ignores .env, .venv, local indexes
  uv.lock
  README.md
  docs/
    TECHNICAL.md           how it works, decisions, scaling, results
  src/
    clune/
      __init__.py            public API: RAG, Config, Document, Chunk, QueryResult
      __main__.py            enables `uv run python -m clune`
      cli.py                 demo, ingest, query, eval, capacity, bench-ann; --rerank flag; loads .env
      config.py              every tunable knob, saved as config.json
      types.py               Document, Chunk
      utils.py               tokenizer, deterministic hashing, stage timer
      _faiss.py              optional FAISS import with HAS_FAISS flag
      chunking.py            sentence-aware sliding window with overlap
      embedding.py           HashingEmbedder, SentenceTransformerEmbedder
      store.py               DocStore: SQLite source of truth
      index/
        vector.py            VectorShard: FAISS add, remove, search, IVF training buffer
        bm25.py              BM25Shard: inverted index with Okapi BM25
        sharded.py           Shard, ShardedIndex: scatter-gather
      retrieval/
        fusion.py            reciprocal_rank_fusion
        rerank.py            IdentityReranker, CrossEncoderReranker, make_reranker
        context.py           assemble_context, build_prompt
      generation.py          OpenRouterGenerator, ExtractiveGenerator
      pipeline.py            RAG: ingest, delete, retrieve, query, save, reload
      eval/
        demo_data.py         built-in corpus and labelled queries
        metrics.py           recall@k, MRR
      scale/
        capacity.py          the 100M document sizing math
        bench_ann.py         measured Flat vs IVF-PQ trade-off
  tests/
    test_clune.py          chunking, RRF, idempotency, reload, update, delete,
                           filters, embedder guard, IVF-PQ path, capacity math,
                           OpenRouter request shape (stubbed, no key needed),
                           reranker ordering and --rerank wiring
```

**Why this split.** Each directory maps to something you would deploy or scale separately in production. `index/` is what runs on shard servers. `retrieval/` runs on the coordinator. `store.py` becomes a database. `generation.py` is already a call to a model API (OpenRouter). `scale/` is offline tooling that never sits in the request path. Dependencies point one way: `pipeline.py` wires everything together, and no lower module imports it.

## Progress and future work

**Done**

- Hybrid retrieval: FAISS dense search and BM25, merged with Reciprocal Rank Fusion
- Sharded scatter-gather search with idempotent, content-hashed ingestion
- Semantic embeddings (sentence-transformers) and cross-encoder reranking (`--rerank`)
- Cited LLM answers through OpenRouter, with an extractive fallback when no key is set
- Retrieval metrics, an ANN benchmark (IVF-PQ vs exact search) and a capacity planner
- Measured comparisons of embedders and rerankers (see [docs/TECHNICAL.md](docs/TECHNICAL.md#7-measured-results))

**Next**

1. **A real benchmark (BEIR SciFact).** 5,183 scientific abstracts and 300 labelled test queries, to compare BM25, dense, hybrid and reranked retrieval with nDCG@10, recall@k and MRR. The current labelled set has 12 queries, which proves the pipeline works but not how well it retrieves.
2. **Contextual chunk headers.** Prepend each chunk with its document title or a one-line summary before embedding and reranking, so a chunk that describes a mechanism also states its purpose. This is the fix the reranker comparison pointed to: three different rerankers under-ranked a correct chunk because its text never said what it was for.
3. **A relevance cutoff.** Drop candidates below a score threshold instead of always filling all context slots, so weak matches stop reaching the LLM and prompts get shorter and cheaper.

## Documentation

[docs/TECHNICAL.md](docs/TECHNICAL.md) covers:

- How a query flows and how ingestion works
- Engineering decisions and their alternatives
- Scaling to 100M documents: memory, IVF-PQ, sharding, ingestion, latency
- Measured results: retrieval metrics, embedder and reranker comparisons, ANN benchmark
- Known limitations and next steps
- How to explain the system in an interview
- References