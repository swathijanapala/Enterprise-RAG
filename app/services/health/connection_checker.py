"""Connectivity checks for every external service the API depends on.

Used at startup, by the /ready endpoint, and from the command line:
    python -m app.services.health.connection_checker

"required" services must work for the app to answer questions. Optional ones only
degrade it (e.g. no Redis = per-container rate limits) and never mark the app unready.
"""
from __future__ import annotations

import sys
import time
from typing import Callable

import logfire
import requests

from app.config import settings


class ConnectionResult:
    """Result of one connectivity check."""

    def __init__(self, name: str, healthy: bool, message: str = "", required: bool = True):
        self.name, self.healthy, self.message, self.required = name, healthy, message, required

    def to_dict(self) -> dict:
        return {"status": "ok" if self.healthy else "unavailable", "message": self.message, "required": self.required}


def _check_postgres() -> ConnectionResult:
    if not settings.POSTGRES_URI:
        return ConnectionResult("postgres", True, "not configured: conversation memory is in RAM", required=False)
    try:
        import psycopg

        with psycopg.connect(settings.POSTGRES_URI, connect_timeout=5) as conn:
            conn.execute("SELECT 1")
        return ConnectionResult("postgres", True, "Neon Postgres reachable")
    except Exception as e:
        return ConnectionResult("postgres", False, str(e)[:160])


def _check_redis() -> ConnectionResult:
    if not settings.redis_url:
        return ConnectionResult("redis", True, "not configured: rate limits are per container", required=False)
    try:
        import redis

        redis.Redis.from_url(settings.redis_url, socket_connect_timeout=5, socket_timeout=5).ping()
        return ConnectionResult("redis", True, "Upstash Redis reachable")
    except Exception as e:
        return ConnectionResult("redis", False, str(e)[:160])


def _check_qdrant() -> ConnectionResult:
    try:
        from qdrant_client import QdrantClient

        client = QdrantClient(url=settings.QDRANT_URL, api_key=settings.QDRANT_API_KEY, timeout=5)
        if not client.collection_exists(settings.QDRANT_COLLECTION):
            return ConnectionResult("qdrant", False, f"collection '{settings.QDRANT_COLLECTION}' not found: run ingestion")
        vectors = client.get_collection(settings.QDRANT_COLLECTION).config.params.vectors
        if settings.RETRIEVAL_MODE == "hybrid":
            # Hybrid collections have named vectors: {"dense": VectorParams} plus a sparse "bm25".
            from app.services.retrieval.sparse import DENSE_VECTOR
            if not isinstance(vectors, dict) or DENSE_VECTOR not in vectors:
                return ConnectionResult("qdrant", False, f"'{settings.QDRANT_COLLECTION}' is not a hybrid collection: "
                                        "run python -m app.ingestion.build_hybrid")
            vectors = vectors[DENSE_VECTOR]
        elif isinstance(vectors, dict):
            return ConnectionResult("qdrant", False, f"'{settings.QDRANT_COLLECTION}' has named vectors: "
                                    "set RETRIEVAL_MODE=hybrid or use the dense collection")
        size = vectors.size
        from app.services.retrieval.embedding import get_embedding_dim

        if size != get_embedding_dim():
            # The bug from Stage 4: vectors stored with one model, queries embedded with another.
            return ConnectionResult(
                "qdrant", False,
                f"collection is {size}-dim but EMBEDDING_MODEL={settings.EMBEDDING_MODEL} makes "
                f"{get_embedding_dim()}-dim vectors: re-run ingestion with --wipe",
            )
        return ConnectionResult("qdrant", True, f"Qdrant reachable ({size}-dim, {settings.RETRIEVAL_MODE} collection)")
    except Exception as e:
        return ConnectionResult("qdrant", False, str(e)[:160])


def _probe_llm(name: str, target_name: str, required: bool) -> ConnectionResult:
    """One tiny completion through the gateway. Cloudflare caches it, so repeated checks cost no tokens.
    A rate-limited model counts as reachable: being busy for a minute is not an outage."""
    try:
        import app.gateway as gw   # imported here: it raises at import time when its settings are missing
    except Exception as e:
        return ConnectionResult(name, False, str(e)[:160], required=required)
    try:
        reply = gw.complete("Reply with the single word: ok", feature="healthcheck",
                            chain=(getattr(gw, target_name),))
        return ConnectionResult(name, True, f"reachable via Cloudflare gateway (model={reply.model}, "
                                f"cache_hit={reply.cache_hit})", required=required)
    except gw.LLMBusyError:
        return ConnectionResult(name, True, "reachable, but rate-limited right now", required=required)
    except Exception as e:
        return ConnectionResult(name, False, str(e)[:160], required=required)


def _check_llm_groq() -> ConnectionResult:
    # Not required: the planner falls back to Nemotron when Groq is down.
    return _probe_llm("llm_groq", "GROQ_PRIMARY", required=False)


def _check_llm_openrouter() -> ConnectionResult:
    # Required: the responder uses Nemotron only.
    return _probe_llm("llm_openrouter", "NEMOTRON", required=True)


def _jina(url: str, body: dict) -> dict:
    r = requests.post(
        url,
        headers={"Authorization": f"Bearer {settings.JINA_API_KEY}", "Content-Type": "application/json"},
        json=body,
        timeout=15,
    )
    r.raise_for_status()
    return r.json()


def _check_jina_embeddings() -> ConnectionResult:
    if settings.EMBEDDING_MODEL != "jina":
        return ConnectionResult("jina_embeddings", True, f"not used: EMBEDDING_MODEL={settings.EMBEDDING_MODEL}", required=False)
    if not settings.JINA_API_KEY:
        return ConnectionResult("jina_embeddings", False, "JINA_API_KEY not set")
    try:
        data = _jina("https://api.jina.ai/v1/embeddings",
                     {"model": "jina-embeddings-v3", "task": "retrieval.query", "normalized": True, "input": ["probe"]})
        return ConnectionResult("jina_embeddings", bool(data.get("data")), "Jina Embeddings API reachable")
    except Exception as e:
        return ConnectionResult("jina_embeddings", False, str(e)[:160])


def _check_jina_reranker() -> ConnectionResult:
    # Optional: if Jina reranking fails, the app falls back to Qdrant's order.
    if not settings.JINA_API_KEY:
        return ConnectionResult("jina_reranker", False, "JINA_API_KEY not set: results keep Qdrant's order", required=False)
    try:
        data = _jina("https://api.jina.ai/v1/rerank",
                     {"model": "jina-reranker-v3", "query": "health check", "documents": ["one", "two"], "top_n": 2})
        return ConnectionResult("jina_reranker", "results" in data, "Jina Reranker API reachable", required=False)
    except Exception as e:
        return ConnectionResult("jina_reranker", False, str(e)[:160], required=False)


_CHECKERS: list[Callable[[], ConnectionResult]] = [
    _check_postgres, _check_redis, _check_qdrant, _check_llm_groq, _check_llm_openrouter,
    _check_jina_embeddings, _check_jina_reranker,
]

_CACHE_SECONDS = 60   # a load balancer probing /ready every few seconds must not hammer Groq, OpenRouter, Jina and Qdrant
_cache: tuple[float, dict[str, ConnectionResult]] | None = None


def check_all_connections(use_cache: bool = True) -> dict[str, ConnectionResult]:
    global _cache
    if use_cache and _cache and time.time() - _cache[0] < _CACHE_SECONDS:
        return _cache[1]
    results = {r.name: r for r in (checker() for checker in _CHECKERS)}
    _cache = (time.time(), results)
    return results


def required_ok(results: dict[str, ConnectionResult]) -> bool:
    return all(r.healthy for r in results.values() if r.required)


def log_connection_summary(results: dict[str, ConnectionResult]) -> bool:
    for name, r in results.items():
        icon = "✅" if r.healthy else ("❌" if r.required else "⚠️")
        logfire.info(f"{icon} {name}: {r.message}")
    ok = required_ok(results)
    if ok:
        logfire.info("🟢 All required connections healthy.")
    else:
        logfire.warning("🟠 A required connection is unavailable.")
    return ok


if __name__ == "__main__":
    res = check_all_connections(use_cache=False)
    print("\nExternal connection report\n" + "=" * 70)
    for name, r in res.items():
        print(f"{'OK  ' if r.healthy else ('FAIL' if r.required else 'warn')} {name:16} {r.message}")
    ok = required_ok(res)
    print("=" * 70 + ("\nAll required connections healthy." if ok else "\nA required connection failed."))
    sys.exit(0 if ok else 1)
