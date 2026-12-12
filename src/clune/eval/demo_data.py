"""Built-in corpus and labelled queries for the demo and smoke-test eval."""

from __future__ import annotations


DEMO_CORPUS: list[tuple[str, str]] = [
    ("faiss-pq", "Product quantization splits a vector into m sub-vectors and replaces each with the id of its nearest "
     "centroid from a small codebook. With 8-bit codes a 768-dimension float32 vector of 3072 bytes compresses to m bytes. "
     "Distances are computed with lookup tables, so search never decompresses the vectors."),
    ("faiss-ivf", "An inverted file index clusters the vectors with k-means into nlist cells. At query time only the "
     "nprobe closest cells are scanned. Raising nprobe increases recall and latency together. The coarse quantizer "
     "must be trained before vectors can be added."),
    ("hnsw", "HNSW builds a layered proximity graph. Search starts at the sparse top layer and greedily descends to the "
     "dense bottom layer. It gives high recall at low latency but keeps full vectors and graph links in RAM, "
     "which becomes expensive past a few hundred million vectors."),
    ("diskann", "DiskANN keeps compressed vectors in RAM and the full graph and vectors on SSD. It was shown to index a "
     "billion points on one machine with 64 GB of RAM, trading a few SSD reads per query for a much smaller memory bill."),
    ("bm25", "BM25 is a lexical ranking function. It rewards rare query terms through inverse document frequency and "
     "saturates term frequency with the k1 parameter, while b controls length normalization. It is strong on exact "
     "identifiers such as error code E1043 or part number XJ-9."),
    ("rrf", "Reciprocal rank fusion merges ranked lists by summing one over k plus rank for each list. It ignores raw "
     "scores, which matters because cosine similarity and BM25 scores are on different scales. The usual constant k is 60."),
    ("rerank", "A cross-encoder reranker scores each query and passage pair jointly with full attention. It is much more "
     "accurate than a bi-encoder but needs one forward pass per pair, so it only reranks the top few dozen candidates."),
    ("chunking", "Chunking splits documents into passages of a few hundred tokens with overlap. Chunks that are too large "
     "dilute the embedding, while chunks that are too small lose context. Overlap keeps facts that cross a boundary intact."),
    ("sharding", "Sharding partitions the index across machines. Each shard searches its own partition and returns a local "
     "top k, and a coordinator merges the results. Replicas of each shard add query throughput and fault tolerance."),
    ("freshness", "Freshness in a retrieval system comes from incremental upserts. Content hashes let the pipeline skip "
     "unchanged documents, and deletes remove the chunk ids of the old version from every index."),
    ("eval", "Retrieval quality is measured with recall at k and mean reciprocal rank on a labelled query set. Answer "
     "quality is measured separately, by checking faithfulness to the retrieved sources and correctness of citations."),
    ("embedding-version", "Vectors from two different embedding models are not comparable. Changing the model means "
     "re-embedding the whole corpus into a new index and switching traffic over once it is complete."),
]

DEMO_QUERIES: list[tuple[str, str]] = [
    ("how does product quantization compress vectors", "faiss-pq"),
    ("what does nprobe control in an inverted file index", "faiss-ivf"),
    ("which index keeps a layered graph in RAM", "hnsw"),
    ("billion points on one machine with SSD", "diskann"),
    ("find error code E1043", "bm25"),
    ("how to merge dense and sparse rankings with different score scales", "rrf"),
    ("why only rerank the top candidates", "rerank"),
    ("how big should chunks be and why overlap", "chunking"),
    ("how do shards merge their top k results", "sharding"),
    ("skip unchanged documents with content hashes", "freshness"),
    ("how to measure retrieval quality", "eval"),
    ("can I mix vectors from two embedding models", "embedding-version"),
]
