"""BM25 keyword vectors for hybrid search (RETRIEVAL_MODE=hybrid).

FastEmbed's "Qdrant/bm25" runs locally (no API key). It turns text into a sparse vector:
one entry per word stem, weighted by how often the word appears in the chunk (adjusted for
chunk length). Qdrant adds the IDF part (rare words count more) at query time, because the
hybrid collection's sparse vector is created with modifier=IDF.

Why hybrid: dense (Jina) vectors match meaning, but can miss exact terms such as
"job-wq-2", "--cpu-percent" or an error code. BM25 matches those words exactly.
"""
import threading

from qdrant_client.http import models

BM25_MODEL = "Qdrant/bm25"
DENSE_VECTOR = "dense"    # named vector for the Jina embedding in the hybrid collection
SPARSE_VECTOR = "bm25"    # named sparse vector for BM25 in the hybrid collection

_model = None
_lock = threading.Lock()


def _get_model():
    """Load the BM25 model once (thread-safe: API requests run in worker threads)."""
    global _model
    if _model is None:
        with _lock:
            if _model is None:
                from fastembed import SparseTextEmbedding
                _model = SparseTextEmbedding(BM25_MODEL)
    return _model


def _to_qdrant(embedding) -> models.SparseVector:
    return models.SparseVector(indices=embedding.indices.tolist(), values=embedding.values.tolist())


def sparse_embed_texts(texts: list[str]) -> list[models.SparseVector]:
    """BM25 vectors for chunks (document side)."""
    return [_to_qdrant(e) for e in _get_model().embed(texts)]


def sparse_embed_query(text: str) -> models.SparseVector:
    """BM25 vector for a question (query side: each word counts once)."""
    return _to_qdrant(next(iter(_get_model().query_embed(text))))


def hybrid_collection_config(dense_dim: int) -> dict:
    """create_collection() arguments for a collection holding both vectors."""
    return {
        "vectors_config": {
            DENSE_VECTOR: models.VectorParams(size=dense_dim, distance=models.Distance.COSINE),
        },
        "sparse_vectors_config": {
            SPARSE_VECTOR: models.SparseVectorParams(modifier=models.Modifier.IDF),
        },
    }
