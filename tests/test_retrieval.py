import pytest

import app.services.retrieval.embedding as emb
import app.services.retrieval.ranking_service as rank


class FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


def test_embedding_model_is_pinned_and_validated(monkeypatch):
    monkeypatch.setattr(emb.settings, "EMBEDDING_MODEL", "nonsense")
    monkeypatch.setattr(emb, "_model_type", None)
    with pytest.raises(ValueError):
        emb._init()


def test_embedding_dims_match_the_models():
    assert emb._DIMS == {"jina": 1024, "gemini": 3072, "local": 768}


def test_documents_and_questions_use_different_jina_tasks(monkeypatch):
    seen = []

    def fake_post(url, headers=None, json=None, timeout=None):
        seen.append(json["task"])
        return FakeResponse({"data": [{"index": i, "embedding": [0.0] * 1024} for i in range(len(json["input"]))]})

    monkeypatch.setattr(emb.requests, "post", fake_post)
    monkeypatch.setattr(emb.settings, "EMBEDDING_MODEL", "jina")
    monkeypatch.setattr(emb, "_model_type", "jina")
    emb.embed_query("q")
    emb.embed_texts(["d1", "d2"])
    assert seen == ["retrieval.query", "retrieval.passage"]


def test_jina_rerank_returns_jina_order(monkeypatch):
    monkeypatch.setattr(rank.settings, "JINA_API_KEY", "test-jina")
    monkeypatch.setattr(rank.requests, "post",
                        lambda *a, **k: FakeResponse({"results": [{"index": 1}, {"index": 0}]}))
    assert rank.rerank_documents("q", ["A", "B"], top_n=2) == ["B", "A"]


def test_rerank_falls_back_to_qdrant_order_when_jina_fails(monkeypatch):
    def fail(*a, **k):
        raise RuntimeError("jina down")

    monkeypatch.setattr(rank.settings, "JINA_API_KEY", "test-jina")
    monkeypatch.setattr(rank.requests, "post", fail)
    monkeypatch.setattr(rank._rerank.retry, "wait", lambda *a, **k: 0)   # no real sleeping between retries
    assert rank.rerank_documents("q", ["A", "B", "C"], top_n=2) == ["A", "B"]


def test_rerank_skips_jina_without_a_key(monkeypatch):
    monkeypatch.setattr(rank.settings, "JINA_API_KEY", "")
    assert rank.rerank_documents("q", ["A", "B", "C"], top_n=2) == ["A", "B"]


# ── Hybrid search (Stage 8) ────────────────────────────────────────────────────
import app.services.retrieval.qdrant_service as qs
import app.services.retrieval.sparse as sp
from qdrant_client.http import models as qm


class FakePoints:
    points = [type("P", (), {"payload": {"text": "chunk", "source": "doc.md"}, "score": 0.5})()]


def _capture_query(monkeypatch, mode):
    calls = []
    monkeypatch.setattr(qs.settings, "RETRIEVAL_MODE", mode)
    monkeypatch.setattr(qs, "embed_query", lambda q: [0.1] * 4)
    monkeypatch.setattr(sp, "sparse_embed_query", lambda q: qm.SparseVector(indices=[7], values=[1.0]))
    monkeypatch.setattr(qs.client, "query_points", lambda **kw: calls.append(kw) or FakePoints())
    return calls


def test_dense_mode_queries_the_unnamed_vector(monkeypatch):
    calls = _capture_query(monkeypatch, "dense")
    out = qs.search_enterprise_knowledge("q", limit=15)
    assert calls[0]["query"] == [0.1] * 4 and "prefetch" not in calls[0]
    assert out == [{"content": "chunk", "source": "doc.md", "score": 0.5}]


def test_hybrid_mode_fuses_dense_and_bm25_with_rrf(monkeypatch):
    calls = _capture_query(monkeypatch, "hybrid")
    qs.search_enterprise_knowledge("q", limit=15)
    kw = calls[0]
    assert [p.using for p in kw["prefetch"]] == [sp.DENSE_VECTOR, sp.SPARSE_VECTOR]
    assert [p.limit for p in kw["prefetch"]] == [30, 30]
    assert kw["query"].fusion == qm.Fusion.RRF and kw["limit"] == 15


def test_hybrid_collection_has_dense_and_idf_sparse_vectors():
    cfg = sp.hybrid_collection_config(1024)
    assert cfg["vectors_config"][sp.DENSE_VECTOR].size == 1024
    assert cfg["sparse_vectors_config"][sp.SPARSE_VECTOR].modifier == qm.Modifier.IDF


def test_collection_name_follows_the_retrieval_mode():
    from tests.conftest import fresh_settings

    assert fresh_settings(RETRIEVAL_MODE="dense").QDRANT_COLLECTION == "enterprise_rag"
    assert fresh_settings(RETRIEVAL_MODE="hybrid").QDRANT_COLLECTION == "enterprise_rag_hybrid"
    assert fresh_settings(RETRIEVAL_MODE="hybrid", QDRANT_COLLECTION="mine").QDRANT_COLLECTION == "mine"
    with pytest.raises(ValueError):
        fresh_settings(RETRIEVAL_MODE="sideways")
