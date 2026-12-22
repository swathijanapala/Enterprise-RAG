import logfire
from qdrant_client import QdrantClient
from qdrant_client.http import models
from app.config import settings
from app.services.retrieval.embedding import embed_query


# Initialize Qdrant Client
client = QdrantClient(
    url=settings.QDRANT_URL,
    api_key=settings.QDRANT_API_KEY
)

def search_enterprise_knowledge(query: str, limit: int = 8):
    """
    Search the enterprise knowledge base with query_points.

    dense:  nearest Jina vectors.
    hybrid: Qdrant runs a Jina search and a BM25 keyword search (limit * 2 candidates each),
            then merges the two ranked lists with Reciprocal Rank Fusion (RRF) and returns the
            top `limit`. In hybrid mode `score` is the RRF score, not cosine similarity.
    """
    try:
        query_vector = embed_query(query)

        if settings.RETRIEVAL_MODE == "hybrid":
            from app.services.retrieval.sparse import DENSE_VECTOR, SPARSE_VECTOR, sparse_embed_query
            response = client.query_points(
                collection_name=settings.QDRANT_COLLECTION,
                prefetch=[
                    models.Prefetch(query=query_vector, using=DENSE_VECTOR, limit=limit * 2),
                    models.Prefetch(query=sparse_embed_query(query), using=SPARSE_VECTOR, limit=limit * 2),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=limit,
                with_payload=True,
            )
        else:
            response = client.query_points(
                collection_name=settings.QDRANT_COLLECTION,
                query=query_vector,
                limit=limit,
                with_payload=True # JSON
            )

        results = []
        for res in response.points:
            results.append({
                "content": res.payload.get("text", ""),
                "source": res.payload.get("source", "Unknown"),
                "score": res.score
            })
        
        return results
    except Exception as e:
        logfire.error(f"❌ Qdrant Search Failed: {e}")
        return []