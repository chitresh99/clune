"""Run with: pytest -q"""

import numpy as np
import pytest

from clune import RAG, Config, Document
from clune._faiss import HAS_FAISS
from clune.chunking import chunk_document
from clune.embedding import HashingEmbedder
from clune.eval import DEMO_CORPUS, DEMO_QUERIES, evaluate
from clune.index.vector import VectorShard
from clune.retrieval.fusion import reciprocal_rank_fusion
from clune.scale.capacity import capacity_plan


def make_rag(path, **cfg):
    rag = RAG(path, Config(n_shards=3, chunk_tokens=64, chunk_overlap=8, **cfg))
    rag.ingest(Document(i, t, {"topic": i}) for i, t in DEMO_CORPUS)
    return rag


def test_chunker_size_overlap_and_deterministic_ids():
    doc = Document("x", " ".join(f"w{i}." for i in range(1000)))
    chunks = chunk_document(doc, 100, 20)
    assert all(len(c.text.split()) <= 100 for c in chunks)
    assert chunks[0].text.split()[-20:] == chunks[1].text.split()[:20]
    assert [c.chunk_id for c in chunk_document(doc, 100, 20)] == [c.chunk_id for c in chunks]


def test_rrf_uses_ranks_and_rewards_agreement():
    fused = dict(reciprocal_rank_fusion([[1, 2, 3], [3, 1, 4]], k=60))
    assert fused[1] == pytest.approx(1 / 61 + 1 / 62)
    assert max(fused, key=fused.get) == 1


def test_ingest_is_idempotent(tmp_path):
    rag = make_rag(tmp_path)
    again = rag.ingest(Document(i, t, {"topic": i}) for i, t in DEMO_CORPUS)
    assert again == {"skipped_unchanged": len(DEMO_CORPUS)}


def test_eval_smoke(tmp_path):
    m = evaluate(make_rag(tmp_path), DEMO_QUERIES)
    assert m["recall@3"] == 1.0 and m["mrr"] > 0.9


def test_save_and_reload(tmp_path):
    rag = make_rag(tmp_path)
    rag.save()
    rag2 = RAG(tmp_path)
    assert rag2.stats()["chunks"] == rag.stats()["chunks"]
    assert evaluate(rag2, DEMO_QUERIES)["recall@3"] == 1.0


def test_update_delete_and_filter(tmp_path):
    rag = make_rag(tmp_path)
    assert rag.ingest([Document("bm25", "Zebra migration patterns.", {"topic": "bm25"})]) == {"updated": 1, "chunks": 1}
    assert rag.retrieve("zebra migration")[0][0]["doc_id"] == "bm25"
    assert not any("E1043" in c["text"] for c in rag.retrieve("error code E1043")[0])
    rag.delete("bm25")
    assert all(c["doc_id"] != "bm25" for c in rag.retrieve("zebra migration")[0])
    hits = rag.retrieve("vectors", filters={"topic": "hnsw"})[0]
    assert hits and all(c["doc_id"] == "hnsw" for c in hits)


def test_embedder_mismatch_is_refused(tmp_path):
    make_rag(tmp_path)
    with pytest.raises(RuntimeError):
        RAG(tmp_path, embedder=HashingEmbedder(128))


def test_query_returns_cited_answer(tmp_path):
    r = make_rag(tmp_path).query("what does nprobe control")
    assert r.sources[0]["doc_id"] == "faiss-ivf"
    assert "[1]" in r.answer and "total" in r.timings_ms


@pytest.mark.skipif(not HAS_FAISS, reason="needs faiss-cpu")
def test_ivfpq_buffers_trains_and_removes():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((12000, 64)).astype("float32")
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    vs = VectorShard(64, "IVF64,PQ8", nprobe=8, train_size=10000)
    vs.add(np.arange(3000), X[:3000])
    assert not vs.trained and vs.search(X[5], 1)[0][0] == 5  # exact search over the buffer
    vs.add(np.arange(3000, 12000), X[3000:])
    assert vs.trained and len(vs) == 12000
    vs.remove([5])
    assert all(i != 5 for i, _ in vs.search(X[5], 10))


def test_capacity_math():
    c = capacity_plan(docs=100_000_000, chunks_per_doc=5, dim=768, pq_m=64, shards=16)
    assert c["total_vectors"] == 500_000_000
    assert c["vector_memory_whole_corpus"]["PQ64 codes + ids"] == "36.0 GB"
    assert c["per_shard"]["suggested_nlist"] == 262_144


def test_openrouter_request_shape_and_empty_reply():
    pytest.importorskip("openai")
    from types import SimpleNamespace

    from clune.generation import OpenRouterGenerator

    gen = OpenRouterGenerator("meta/muse-ember-1.1:free", 2000, "medium", api_key="test-key")
    assert str(gen.client.base_url).rstrip("/") == "https://openrouter.ai/api/v1"
    sent = {}

    def fake_create(**kwargs):
        sent.update(kwargs)
        msg = SimpleNamespace(content=sent.get("_reply", "Answer [1]"), reasoning_details=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")])

    gen.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create)))
    assert gen.generate("q", [], "PROMPT") == "Answer [1]"
    assert sent["model"] == "meta/muse-ember-1.1:free" and sent["max_tokens"] == 2000
    assert sent["extra_body"] == {"reasoning": {"effort": "medium"}}
    assert sent["messages"] == [{"role": "user", "content": "PROMPT"}]

    def empty_create(**kwargs):
        msg = SimpleNamespace(content=None, reasoning_details=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="length")])

    gen.client.chat.completions.create = empty_create
    assert "finish_reason=length" in gen.generate("q", [], "PROMPT")


def test_generator_selection(monkeypatch):
    from clune.generation import ExtractiveGenerator, make_generator

    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    assert isinstance(make_generator(Config()), ExtractiveGenerator)
    pytest.importorskip("openai")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("CLUNE_LLM_MODEL", "some/other-model")
    assert make_generator(Config()).name == "openrouter:some/other-model"


class _ReverseReranker:
    """Stand-in cross-encoder: scores by reversed fused order, so any reordering is visible."""

    name = "ce:fake"

    def rerank(self, query, candidates):
        for i, c in enumerate(candidates):
            c["rerank_score"] = float(i)
        return sorted(candidates, key=lambda c: -c["rerank_score"])


def test_reranker_reorders_and_scores_appear_in_sources(tmp_path):
    rag = make_rag(tmp_path)
    plain = rag.retrieve("what does nprobe control")[0]
    rag.reranker = _ReverseReranker()
    reranked = rag.retrieve("what does nprobe control")[0]
    assert [c["chunk_id"] for c in reranked] == [c["chunk_id"] for c in reversed(plain)]
    r = rag.query("what does nprobe control")
    assert r.debug["reranker"] == "ce:fake"
    assert all(s["rerank_score"] is not None for s in r.sources)


def test_cli_rerank_flag_wires_cross_encoder(monkeypatch, capsys):
    import json

    import clune.retrieval.rerank as rr
    from clune.cli import main

    monkeypatch.setattr(rr, "CrossEncoderReranker", lambda model: _ReverseReranker())
    main(["eval", "--rerank"])
    out = json.loads(capsys.readouterr().out)
    assert out["reranker"] == "ce:fake"
    main(["eval"])
    assert json.loads(capsys.readouterr().out)["reranker"] == "identity"