"""
Reranking with the Jina Reranker v3 API: re-scores the chunks Qdrant found against the
question with a cross-encoder (slower than vector search, but much more precise).
No model runs inside the container, which keeps the API stateless and the image small.

If reranking is unavailable or fails, the original Qdrant order is used so the user
still gets an answer.
"""
import time

import logfire
import requests
from tenacity import retry, stop_after_attempt, wait_exponential

from app.config import settings

_JINA_RERANK_URL = "https://api.jina.ai/v1/rerank"
_JINA_RERANK_MODEL = "jina-reranker-v3"


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=5), reraise=True)
def _rerank(query: str, documents: list[str], top_n: int) -> list[str]:
    """Jina Reranker API call, retried on transient failures."""
    response = requests.post(
        _JINA_RERANK_URL,
        headers={"Authorization": f"Bearer {settings.JINA_API_KEY}", "Content-Type": "application/json"},
        json={
            "model": _JINA_RERANK_MODEL,
            "query": query,
            "documents": documents,
            "top_n": top_n,
            "return_documents": False,   # we already have the texts; results carry their index
        },
        timeout=60,
    )
    response.raise_for_status()
    results = response.json().get("results", [])   # sorted by relevance, best first
    reranked = [documents[r["index"]] for r in results[:top_n] if 0 <= r.get("index", -1) < len(documents)]
    if not reranked:
        raise RuntimeError("Jina returned no results")
    return reranked


def rerank_documents(query: str, documents: list[str], top_n: int = 5) -> list[str]:
    """Return the top_n most relevant documents, best first."""
    if not documents:
        return []

    if not settings.JINA_API_KEY:
        logfire.warning("⚠️ JINA_API_KEY not set — skipping reranking (using Qdrant order).")
        return documents[:top_n]

    start_time = time.time()
    logfire.info(f"📡 [Reranker] Sending {len(documents)} docs to Jina Reranker API...")
    try:
        reranked = _rerank(query, documents, top_n)
        logfire.info(f"✅ [Reranker] Done in {time.time() - start_time:.2f}s.")
        return reranked
    except Exception as e:
        logfire.error(f"❌ [Reranker] Reranking failed after retries: {e}")
        return documents[:top_n]   # fall back to Qdrant's order
