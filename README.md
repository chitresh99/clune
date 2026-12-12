# clune

A Retrieval-Augmented Generation (RAG) system built to be read, run and explained. The `clune` package covers the full path from raw documents to a cited answer, with one module per pipeline stage, and every design choice has a reason written next to it in the code. This README explains how it works, why each decision was made, and how the same design scales to 100 million documents.

## Contents

1. [What RAG is](#1-what-rag-is)
2. [Quick start](#2-quick-start)
3. [How a query flows](#3-how-a-query-flows)
4. [How ingestion works](#4-how-ingestion-works)
5. [Engineering decisions](#5-engineering-decisions)
6. [Scaling to 100M documents](#6-scaling-to-100m-documents)
7. [Measured results](#7-measured-results)
8. [What this code simplifies on purpose](#8-what-this-code-simplifies-on-purpose)
9. [Explaining it in an interview](#9-explaining-it-in-an-interview)
10. [Project layout](#10-project-layout)
11. [References](#11-references)

---

## 1. What RAG is

A language model only knows what was in its training data, and it cannot cite where an answer came from. RAG fixes both: at question time you **retrieve** the passages most relevant to the question from your own corpus, put them in the prompt, and have the model **generate** an answer grounded in those passages, with citations. Updating knowledge means updating the index, not retraining the model.

The term comes from Lewis et al. (2020), who paired a dense retriever over Wikipedia with a seq2seq generator. Production RAG today usually keeps the retriever and generator as separate components, which is what clune does.

The whole problem reduces to one question: **of all the text I have, which few hundred words should the model read for this question?** Everything below is about answering that quickly, accurately and cheaply as the corpus grows.

---

## 2. Quick start

This project uses [uv](https://docs.astral.sh/uv/). From the project folder:

```bash
uv sync                                  # creates .venv; installs numpy, faiss-cpu, openai, python-dotenv, pytest
cp .env.example .env                     # then add your OPENROUTER_API_KEY (optional, see below)
uv run clune demo                        # ingest a built-in corpus, run three queries
uv run clune eval                        # recall@k and MRR on labelled queries
uv run clune eval --rerank               # same, with cross-encoder reranking (needs the models extra)
uv run clune capacity --docs 100000000
uv run clune bench-ann                   # measured Flat vs IVF-PQ recall and latency
uv run pytest -q                         # 14 tests
```

`uv run python -m clune ...` works too.

Your own data, as JSONL with one `{"id": ..., "text": ..., "metadata": {...}}` per line:

```bash
uv run clune ingest docs.jsonl --data ./clune_data
uv run clune query "how does product quantization work" --data ./clune_data
uv run clune query "..." --data ./clune_data --filter '{"lang": "en"}'
uv run clune query "..." --data ./clune_data --rerank   # cross-encoder reranking
```

Replace `"..."` with your question, and point `--data` at a folder you have ingested into. Use a new `--data` folder whenever you change the embedder: clune refuses to mix vectors from two models in one index.

Using it as a library:

```python
from clune import RAG, Config, Document

rag = RAG("./clune_data", Config(n_shards=4))
rag.ingest([Document("doc-1", "Product quantization compresses vectors ...", {"lang": "en"})])
result = rag.query("how does product quantization work")
print(result.answer, result.sources, result.timings_ms)
```

### Real embeddings and reranking

```bash
uv sync --extra models
uv run clune ingest docs.jsonl --data ./clune_data_st --embedder all-MiniLM-L6-v2
uv run clune query "your question" --data ./clune_data_st --rerank
uv run clune query "your question" --data ./clune_data_st --rerank --rerank-model cross-encoder/ms-marco-MiniLM-L-12-v2
```

The `models` extra installs sentence-transformers. `--embedder` picks any sentence-transformers bi-encoder for dense retrieval. `--rerank` turns on the cross-encoder (default `cross-encoder/ms-marco-MiniLM-L-6-v2`), and `--rerank-model` swaps in another one. Without `--rerank`, results keep their fused order.

### Hugging Face models

Embedders and rerankers are downloaded once from the Hugging Face Hub, cached in `~/.cache/huggingface`, and run locally. Your documents are never sent anywhere. Useful `.env` settings:

```
HF_TOKEN=hf_...          # optional: removes the unauthenticated warning, higher rate limits
HF_HUB_OFFLINE=1         # after models are cached: load from cache, no network calls
HF_HUB_VERBOSITY=error   # hide informational Hub messages
```

With `HF_HUB_OFFLINE=1`, a model that is not cached yet cannot be downloaded. For the first run of a new model, override it for one command:

```bash
HF_HUB_OFFLINE=0 uv run clune eval --rerank
```

Read tokens are created at huggingface.co/settings/tokens.

### LLM answers through OpenRouter

clune calls OpenRouter with the `openai` SDK pointed at `https://openrouter.ai/api/v1`. The key is read from a `.env` file in the project folder, never from code. Copy the template and fill it in:

```bash
cp .env.example .env        # Windows: copy .env.example .env
```

```
OPENROUTER_API_KEY=sk-or-...
CLUNE_LLM_MODEL=meta/muse-ember-1.1:free     # optional; any OpenRouter model id
```

The CLI loads `.env` automatically from the current folder or the nearest parent. `.env` is in `.gitignore`, so the key never gets committed. Variables already set in your shell take priority over the file. When using clune as a library, call `dotenv.load_dotenv()` yourself before creating `RAG`.

Defaults live in `config.py`: model `meta/muse-ember-1.1:free`, `max_answer_tokens = 2000`, `reasoning_effort = "medium"` (sent as `extra_body={"reasoning": {"effort": ...}}`). Reasoning models spend part of `max_tokens` on hidden reasoning before the visible answer, which is why the budget is 2000 and not a few hundred. If the budget runs out before any answer text, clune returns a message with the `finish_reason` instead of a blank answer. Set `reasoning_effort = ""` for models that do not reason.

Without an API key, clune answers with an extractive fallback (the best-matching sentences, with citations), and without `--embedder` it uses a dependency-free hashing embedder, so the full pipeline still runs offline and deterministically.

---

## 3. How a query flows

Each stage is timed and returned in `timings_ms`, so you can see where latency goes.

1. **Embed the query** with the same model used for documents. Output is an L2-normalised vector, so inner product equals cosine similarity.
2. **Dense search (scatter-gather).** The query vector goes to every shard in parallel. Each shard runs approximate nearest neighbour search on its FAISS index and returns its local top `k_dense` (50). The coordinator merges them into a global top 50.
3. **Sparse search (scatter-gather).** In parallel, the raw query text goes to every shard's BM25 index. Same merge, top `k_sparse` (50).
4. **Fuse with Reciprocal Rank Fusion.** The two ranked lists are combined using ranks only: `score(d) = sum over lists of 1 / (60 + rank)`.
5. **Hydrate.** The top `k_rerank` (20) fused chunk ids are looked up in the document store to get text and metadata. Metadata filters are applied here, with 4x over-fetch so filtering does not starve the result.
6. **Rerank (optional, `--rerank`).** A cross-encoder rescores the 20 candidates by reading query and passage together; scores appear as `rerank_score` in each source.
7. **Assemble context.** Take candidates in order, at most 2 chunks per document, until 5 chunks or the 2,000 token budget is reached. Number them `[1]` to `[5]`.
8. **Generate.** The prompt tells the model to answer only from the numbered sources, cite them, and say "I do not know" otherwise. Temperature 0.
9. **Return** the answer, the sources with their dense rank, sparse rank and fused score, and per-stage timings.

A real example from `uv run clune demo`: for "what does nprobe control", the dense retriever ranked the correct document 4th and BM25 ranked it 1st. After fusion it was 1st. That is hybrid retrieval doing its job in one line of output.

---

## 4. How ingestion works

`RAG.ingest()` is an idempotent upsert. For each document:

1. **Hash the content** (SHA-256). If the stored hash matches, skip it. Re-running a full crawl costs only hashing. The demo shows this: the second ingest of the same corpus reports `skipped_unchanged: 12`.
2. **Route to a shard** by `hash(doc_id) % n_shards`. All chunks of one document land on one shard.
3. **Remove the old version** if the document existed: its chunk ids are deleted from that shard's vector and BM25 indexes.
4. **Chunk** into windows of about `chunk_tokens` (256) with `chunk_overlap` (32), splitting on paragraphs and sentences first so boundaries fall at natural breaks.
5. **Derive chunk ids** as a 63-bit hash of `(doc_id, ordinal)`. Same document, same ids, every time.
6. **Write the store** in one SQLite transaction per document, so a crash never leaves half a document.
7. **Embed in batches** and add vectors and BM25 postings to the shard.

IVF indexes need training (k-means) before vectors can be added. clune buffers vectors and searches the buffer exactly until `train_size` vectors arrive, then trains and moves them into the index. The shard is queryable from the first insert.

---

## 5. Engineering decisions

| Decision | Choice in clune | Why | Alternative and when to switch |
|---|---|---|---|
| Retrieval method | Hybrid: dense + BM25 | Dense handles paraphrase ("car" vs "automobile"); BM25 handles exact strings (error codes, part numbers, names) that embeddings blur | Dense only if queries are always natural language and you have measured that BM25 adds nothing |
| Fusion | Reciprocal Rank Fusion, k=60 | Cosine and BM25 scores are on different, uncalibrated scales; adding them is meaningless. RRF uses ranks only. k=60 is from Cormack et al. (2009) | Learned score fusion once you have labelled data |
| Source of truth | Document store (SQLite here) | Every index is derived and can be rebuilt. BM25 is rebuilt from the store on every startup to prove this | Postgres, Cassandra or object storage at scale; the rule stays |
| Ids | Deterministic hash of `(doc_id, ordinal)` | Idempotent re-ingest, no id allocator, no coordination between writers | Autoincrement ids need a central counter and break idempotency |
| Shard routing | Hash of `doc_id` | Updates and deletes touch one shard; load spreads evenly | Route by tenant or time if queries are usually scoped to one |
| Vector metric | Unit vectors + inner product | Inner product on unit vectors equals cosine and is the fastest FAISS path | L2 if the embedding model was trained for it |
| Vector index | Configurable factory string; `Flat` default | Exact search is right for small corpora and for measuring recall | `IVF{nlist},PQ{m}` at scale (section 6) |
| Chunking | ~256 tokens, 32 overlap, sentence-aware | Large chunks dilute the embedding; tiny chunks lose context; overlap keeps boundary facts whole | Tune on your eval set; structure-specific splitters for code and tables |
| Reranking | Pluggable, cross-encoder on top 20 only | Cross-encoders are far more accurate but cost one forward pass per pair, so they never see the corpus | Skip if latency budget is tight and eval shows small gains |
| Diversity | Max 2 chunks per document | Stops one long document from filling the context | Maximal Marginal Relevance if near-duplicates across documents are common |
| Embedding versioning | Store embedder name; refuse to load if it differs | Vectors from two models live in different spaces; mixing them silently ruins retrieval | Blue/green: build a new index, switch traffic when complete |
| Generation | Temperature 0, cite-or-abstain prompt | Grounded QA wants reproducible, attributable answers | Higher temperature only for creative tasks, which are not RAG's job |
| Fallbacks | Hashing embedder, NumPy search, extractive answer | The file always runs, offline and deterministically, which makes testing possible | Not for production quality |

---

## 6. Scaling to 100M documents

This is the section to know cold for an interview. Every number below is either **computed** by `uv run clune capacity` from the stated assumptions, **taken from a cited source**, or **an assumption you should replace with a measurement**. Each one is labelled.

### 6.1 Assumptions

| Input | Value | Type |
|---|---|---|
| Documents | 100,000,000 | given |
| Chunks per document | 5 | assumption (about 1,250 tokens per doc at 256-token chunks) |
| Embedding dimension | 768 | assumption (common for base-size encoders) |
| Average chunk text | 1,500 characters | assumption |
| Shards / replicas | 16 / 2 | design choice |
| Embedding throughput | 1,000 chunks/sec per GPU, 8 GPUs | assumption, measure yours |

So the index holds **500,000,000 vectors**.

### 6.2 Memory: why the index type is the first decision

Computed by `capacity_plan()`. HNSW memory uses the FAISS wiki formula `(d * 4 + M * 2 * 4)` bytes per vector; PQ stores `m` bytes of code per vector plus an 8-byte id.

| Representation | Bytes per vector | 500M vectors |
|---|---|---|
| float32 (exact) | 3,072 | 1.5 TB |
| HNSW, M=32 | 3,328 | 1.7 TB |
| float16 | 1,536 | 768 GB |
| int8 scalar quantization | 768 | 384 GB |
| **IVF-PQ, 64-byte codes + id** | **72** | **36 GB** |

Full-precision vectors or HNSW at this scale means terabytes of RAM. Product quantization brings the in-memory index to 36 GB, small enough to spread across a modest cluster with room for replicas (72 GB with 2 replicas).

### 6.3 The index: IVF-PQ with exact re-ranking

**How it works.**

- **IVF (inverted file).** k-means splits the vector space into `nlist` cells. Each vector is stored in the list of its nearest centroid. A query scans only the `nprobe` nearest cells, not the whole corpus.
- **PQ (product quantization).** Each vector is cut into `m` sub-vectors; each sub-vector is replaced by the id of its nearest centroid in a 256-entry codebook, so it costs 1 byte. A 768-dim float32 vector (3,072 bytes) becomes 64 bytes. Distances are computed from lookup tables, so vectors are never decompressed during search.
- **Refine.** PQ distances are approximate. Fetch the top few hundred candidates, look up their full (float16) vectors, and re-score exactly. In FAISS this is `IndexRefineFlat`. At scale the full vectors (768 GB in float16, computed) live on SSD or in a key-value store, and only a few hundred are read per query.

**Sizing per shard (computed).** 500M / 16 shards = 31.25M vectors per shard, which is 2.2 GB of PQ codes per shard plus an 805 MB centroid table.

**Choosing nlist (sourced).** The FAISS wiki ("Guidelines to choose an index") recommends 2^16 lists for 1M to 10M vectors, 2^18 (262,144) for 10M to 100M, and 2^20 for 100M to 1B, trained on between 30x and 256x as many vectors as there are lists. At 31.25M vectors per shard that means `nlist = 262,144` and roughly 7.9M to 67M training vectors per shard (computed). The wiki also notes training at this size is slow; it suggests an HNSW coarse quantizer (`IVF262144_HNSW32`) or GPU k-means.

**PQ training detail (observed).** Each PQ codebook has 256 centroids, and FAISS warns when it gets fewer than 39 x 256 = 9,984 training points. You can see this warning when running the IVF test in this repo with too little data.

**Why not the alternatives.**

| Option | Verdict at 500M vectors |
|---|---|
| Flat (exact) | 1.5 TB and a full scan per query. Only for ground truth |
| HNSW | Excellent recall and latency, but 1.7 TB RAM (computed). Good per shard below about 100M vectors if you can pay for RAM |
| IVF-PQ + refine | 36 GB in RAM, recall recovered by re-ranking. The default here |
| DiskANN | Graph index with compressed vectors in RAM and the full graph on SSD. The paper (Subramanya et al., NeurIPS 2019) reports indexing a billion points on one machine with 64 GB RAM and serving over 5,000 queries/sec at under 3 ms mean latency with 95%+ 1-recall@1 on SIFT1B. Strong choice if you want fewer machines |

### 6.4 Sharding and replication

- **Partition by `hash(doc_id)`.** Even load, and updates or deletes touch one shard.
- **Scatter-gather.** Each shard returns a local top-k; the coordinator merges. Asking every shard for k gives the correct global top-k over what the shards return.
- **Replicas** (2 here) multiply query throughput and survive machine loss.
- **Why 16 shards when 36 GB fits on one big box.** Smaller shards train and rebuild faster (k-means time grows with data), a failure takes out less of the index, and shards search in parallel. The cost: query latency becomes the slowest shard's latency, so tail latency grows with fan-out. Standard mitigations are hedged requests (send to a second replica if the first is slow) and returning partial results after a deadline (Dean and Barroso, "The Tail at Scale", 2013).
- **Tenant or time routing** is better when most queries hit one tenant or recent data, because a query then touches one shard instead of all.

### 6.5 BM25 at scale

The Python dict in clune becomes **Elasticsearch, OpenSearch or Tantivy**, sharded the same way. Two details matter:

- **Global term statistics.** BM25's idf should use corpus-wide document frequencies. With hash routing, shards are statistically similar so local idf is close; Elasticsearch offers `dfs_query_then_fetch` when exactness matters.
- **Deletes** use tombstones and background segment merges, not the O(vocabulary) scan clune uses.

### 6.6 Ingestion and embedding

- **Embedding is the expensive batch job.** 500M chunks at 1,000 chunks/sec/GPU on 8 GPUs is about **17.4 hours** (computed from the assumption; your real throughput depends on model size, sequence length and hardware).
- **Pipeline shape.** A queue (Kafka, SQS, Pub/Sub) feeds stateless chunk-and-embed workers, which write to the store and to per-shard index builders. Workers are idempotent because ids are derived from content, so retries and duplicates are harmless.
- **Bulk build vs incremental.** Initial load: train IVF centroids on a sample, then add vectors in bulk. Ongoing: incremental adds into existing centroids. Retrain when the data distribution drifts (recall on a held-out set drops).
- **Model upgrades** mean re-embedding everything into a new index, then switching traffic (blue/green). clune refuses to load an index built with a different embedder for exactly this reason.

### 6.7 Freshness and deletes

- Content hashes skip unchanged documents.
- An update removes the old chunk ids from both indexes before adding new ones.
- At scale, deletes in IVF indexes are cheap (`remove_ids`), while graph indexes like HNSW handle deletes poorly and are usually rebuilt periodically. This is one more reason to prefer IVF when the corpus changes often.

### 6.8 Latency budget (targets, not measurements)

These are typical targets to reason with in an interview, not numbers measured on a 100M corpus:

| Stage | Target |
|---|---|
| Query embedding | ~10 ms (GPU or small CPU model) |
| Dense ANN per shard (parallel) | ~10 to 30 ms |
| BM25 (parallel with dense) | ~10 to 50 ms |
| Fusion + hydrate | ~5 to 10 ms |
| Cross-encoder rerank of 20 to 50 pairs | ~30 to 100 ms on GPU |
| LLM generation | hundreds of ms to seconds, dominates |

Retrieval is usually under 200 ms; generation dominates end-to-end time. Streaming the answer hides most of it from the user.

### 6.9 Filters

clune post-filters with over-fetch. At 100M documents that breaks for selective filters (a filter matching 0.1% of documents would need huge over-fetch). Options: pre-filtering with an id allow-list inside the search (FAISS supports `IDSelector`), separate partitions per tenant, or a vector database with native filtered search.

### 6.10 Cost levers, in order of impact

1. Vector compression (PQ: 3,072 to 64 bytes per vector)
2. Embedding dimension (768 to 384 halves every number in 6.2)
3. Chunks per document (fewer, larger chunks shrink the index linearly)
4. Reranker depth (how many candidates go through the cross-encoder)
5. Context size sent to the LLM (often the biggest per-query cost)

---

## 7. Measured results

No GPU anywhere. The hashing-embedder eval and the ANN benchmark were measured on a 2-core cloud CPU; the reranker and MiniLM results on the author's laptop CPU. Timings vary run to run.

### Retrieval quality on the built-in set (`uv run clune eval`)

12 labelled queries over 12 short documents, hashing embedder + BM25 + RRF, no reranker:

| recall@1 | recall@3 | recall@5 | MRR |
|---|---|---|---|
| 0.917 | 1.000 | 1.000 | 0.958 |

Adding the cross-encoder (`uv run clune eval --rerank`, default `ms-marco-MiniLM-L-6-v2`), laptop CPU:

| Configuration | recall@1 | MRR | retrieval p50 |
|---|---|---|---|
| Fusion only | 0.917 | 0.958 | 0.74 ms |
| Fusion + cross-encoder | 1.000 | 1.000 | 121.8 ms |

Recall@3 was already 1.0, so the reranker found nothing new: it moved the one query whose correct document was 2nd up to 1st. That is exactly a reranker's job (ordering, not recall), at the cost of about 120 ms of CPU time per query.

This is a smoke test, not a benchmark. Twelve queries cannot tell you much about quality; they confirm the pipeline is wired correctly. A real benchmark (BEIR SciFact: 5,183 abstracts, 300 labelled test queries) is the planned next step.

### Semantic embeddings vs hashing (single queries, observed)

Same demo corpus, MiniLM (`all-MiniLM-L6-v2`) instead of the hashing embedder:

| Query | Hashing embedder | MiniLM |
|---|---|---|
| "what does nprobe control" | correct doc dense rank 4 (rescued to 1st by BM25 via RRF) | dense rank 1 and sparse rank 1 |
| "why use reciprocal rank fusion" | tie, a less relevant doc listed first | correct doc clearly first |
| "how do I shrink vectors to save memory" | n/a | product quantization doc is dense rank 1 despite sharing no key terms |

Query embedding cost rose from about 0.06 ms to 10 to 30 ms on CPU, which is the normal price of a neural encoder and still small next to generation (3 to 4 s).

### Reranker comparison on a paraphrased query (observed)

Query "how do I shrink vectors to save memory", MiniLM index, three rerankers:

| Reranker | DiskANN score | PQ score | PQ rank | Rerank time | Download |
|---|---|---|---|---|---|
| ms-marco-MiniLM-L-6-v2 | -3.9 | -10.8 | 4th | 178 ms | 91 MB |
| ms-marco-MiniLM-L-12-v2 | -3.2 | -9.6 | 4th | 449 ms | 133 MB |
| BAAI/bge-reranker-base | 0.0065 | 0.0021 | 4th | 1,087 ms | 1.1 GB |

All three ranked the DiskANN passage above the product quantization passage, which is the more direct answer. Because models of different families and sizes agree, the cause is the content, not the model: the DiskANN passage states its purpose in the query's terms ("compressed vectors", "smaller memory bill"), while the PQ passage only describes the mechanism. A 6x slower, 12x larger reranker changed nothing. The fix is better chunks, for example prepending a title or one-line summary to each chunk (contextual chunk headers), not a bigger model. The LLM still led its answer with PQ in every run.

### ANN trade-off (`uv run clune bench-ann`)

200,000 synthetic 128-dim vectors with low intrinsic dimension (a random 24-dim subspace plus small noise, closer to real embeddings than isotropic noise), 1,000 queries, k=10. Ground truth from exact search. Index `IVF1024,PQ32`: 32 bytes per vector vs 512 for float32, a 16x reduction.

| Index | nprobe | recall@10 | ms/query | recall@10 with exact refine | ms/query with refine |
|---|---|---|---|---|---|
| Flat (exact) | n/a | 1.000 | 0.48 | n/a | n/a |
| IVF-PQ | 1 | 0.143 | 0.009 | 0.144 | 0.019 |
| IVF-PQ | 8 | 0.456 | 0.019 | 0.503 | 0.037 |
| IVF-PQ | 32 | 0.631 | 0.077 | 0.816 | 0.090 |
| IVF-PQ | 128 | 0.683 | 0.156 | 0.984 | 0.176 |

What this shows:

- **nprobe is the recall/latency dial.** More cells scanned, higher recall, higher latency.
- **PQ alone plateaus.** Past nprobe 32, raw PQ recall barely moves (0.631 to 0.683) because quantization error, not search coverage, is the limit.
- **Exact re-ranking recovers it.** With refine, recall reaches 0.984 at nprobe 128, still about 2.7x faster than exact search here, while the in-memory index is 16x smaller. At 500M vectors the speed gap grows enormously because exact search scales linearly with corpus size.

---

## 8. What this code simplifies on purpose

Honest limits, so nothing here is oversold:

- **Hashing embedder is lexical, not semantic.** It is there so the pipeline runs offline. Use a sentence-transformers model for real retrieval quality.
- **Token counts are whitespace words**, not model tokens. Use the embedding model's tokenizer in production.
- **BM25 is an in-memory dict** with O(vocabulary) deletes. Real engines use segments and tombstones.
- **SQLite** is the store. At scale this is a distributed database or object storage.
- **Shards are threads in one process.** In production each is a separate service with replicas and RPC.
- **Context always fills `k_final` slots.** There is no relevance cutoff yet, so weak matches can reach the LLM.
- **Chunks carry no document context.** A chunk that describes a mechanism without naming its purpose can be under-ranked (see the reranker comparison in section 7).
- **The labelled eval set is 12 queries**, enough to prove wiring, not quality.
- **No query rewriting** (multi-query, HyDE), access control, caching, or answer-faithfulness checking. Each is a natural next step.

---

## 9. Explaining it in an interview

### The two-minute version

"RAG answers questions from a private corpus by retrieving relevant passages and having an LLM answer from them with citations. I split documents into overlapping chunks of about 256 tokens, embed each with a bi-encoder, and index them two ways: a vector index for meaning and BM25 for exact terms. At query time I search both in parallel across shards, merge the two rankings with Reciprocal Rank Fusion because their scores are not comparable, rerank the top 20 with a cross-encoder, take the best 5 with at most 2 per document, and prompt the model to answer only from them and cite.

At 100M documents, around 500M chunks, the dominant problem is memory. Float32 vectors at 768 dimensions are 1.5 TB, and HNSW is 1.7 TB. So I use IVF-PQ: 64-byte codes bring it to 36 GB, and I recover recall by re-scoring the top few hundred candidates with full-precision vectors read from SSD. I shard by document id hash into 16 shards with 2 replicas, which keeps updates local and rebuilds fast. Ingestion is an idempotent, queue-driven pipeline keyed on content hashes, and embedding 500M chunks is a batch job of roughly a day on 8 GPUs depending on the model. The document store is the source of truth; every index can be rebuilt from it, and changing the embedding model means a full re-embed into a new index."

### Questions you will likely get

**Why hybrid and not just vectors?** Embeddings compress meaning and lose exact tokens. A query for "error E1043" needs exact match. BM25 provides it; RRF combines both without score calibration.

**Why RRF instead of adding scores?** Cosine similarity and BM25 have different ranges and distributions that change per query. Ranks are comparable; raw scores are not.

**How do you choose nprobe?** Measure recall@k against exact search on a sample of real queries and pick the smallest nprobe that meets your recall target within the latency budget. The benchmark in section 7 is exactly this procedure.

**What happens when you change the embedding model?** Every vector must be recomputed, because two models' spaces are not comparable. Build a new index in parallel, evaluate it, then switch traffic.

**How do you handle deletes and updates?** Content hashes detect changes; derived chunk ids let you remove the old version's vectors and postings precisely. IVF supports cheap removal; graph indexes are usually rebuilt periodically.

**How do you know retrieval is good?** A labelled query set with recall@k and MRR for retrieval, measured separately from answer quality (faithfulness to sources, citation correctness). Never judge retrieval only by reading final answers.

**Where does latency go?** Generation dominates. Retrieval targets are tens of milliseconds per stage, run in parallel. Fan-out across shards makes tail latency the key retrieval risk; hedged requests and deadlines address it.

**Did reranking help?** On the labelled set it took recall@1 from 0.917 to 1.0 at about 120 ms extra on CPU; recall@3 was already 1.0, so the gain was purely ordering. On a paraphrased technical query, three different rerankers all preferred the passage whose wording matched the question over the one that directly answered it. That showed the problem was chunk content, so the fix is contextual chunk headers, not a larger reranker.

**Why not put everything in a vector database?** You can. Managed vector databases implement the same ideas (IVF, PQ, HNSW, DiskANN-style indexes, sharding). Knowing the internals is what lets you choose their settings and predict their cost.

---

## 10. Project layout

Modules are listed in the order a request flows through them.

```
clune/
  pyproject.toml           uv_build config; extra: models (sentence-transformers); dev group: pytest
  .env.example             template for .env (OPENROUTER_API_KEY, CLUNE_LLM_MODEL)
  .gitignore               ignores .env, .venv, local indexes
  uv.lock
  README.md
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

## 11. References

- Lewis et al., "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks", NeurIPS 2020. arXiv:2005.11401
- Cormack, Clarke and Buettcher, "Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods", SIGIR 2009
- Robertson and Zaragoza, "The Probabilistic Relevance Framework: BM25 and Beyond", Foundations and Trends in IR, 2009
- FAISS wiki, "Guidelines to choose an index" (nlist sizing, training set sizes, HNSW memory formula): github.com/facebookresearch/faiss/wiki/Guidelines-to-choose-an-index
- Douze et al., "The Faiss Library", arXiv:2401.08281
- Jegou, Douze and Schmid, "Product Quantization for Nearest Neighbor Search", IEEE TPAMI 2011
- Malkov and Yashunin, "Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs", arXiv:1603.09320
- Subramanya et al., "DiskANN: Fast Accurate Billion-point Nearest Neighbor Search on a Single Node", NeurIPS 2019
- Dean and Barroso, "The Tail at Scale", Communications of the ACM, 2013