"""Build the hybrid collection from the existing dense collection.

Copies every point (same id, same payload, same Jina vector) and adds a BM25 sparse vector
computed locally from the chunk text. No Jina calls, so the dense side is identical to the
dense collection and any retrieval difference comes from BM25 + fusion alone.

Usage (from the repo root):
    python -m app.ingestion.build_hybrid                       # enterprise_rag -> enterprise_rag_hybrid
    python -m app.ingestion.build_hybrid --wipe                # drop and rebuild the target first
    python -m app.ingestion.build_hybrid SOURCE TARGET [--wipe]

Then set RETRIEVAL_MODE=hybrid in .env. To ingest new files straight into a hybrid collection
instead, run the normal ingestion with RETRIEVAL_MODE=hybrid.
"""
import sys

from qdrant_client import QdrantClient
from qdrant_client.http import models

from app.config import settings
from app.services.retrieval.sparse import (
    DENSE_VECTOR, SPARSE_VECTOR, hybrid_collection_config, sparse_embed_texts,
)

BATCH = 64


def build(source: str, target: str, wipe: bool = False) -> int:
    client = QdrantClient(url=settings.QDRANT_URL, api_key=settings.QDRANT_API_KEY, timeout=60)

    src_vectors = client.get_collection(source).config.params.vectors
    if not isinstance(src_vectors, models.VectorParams):
        sys.exit(f"STOP: '{source}' does not have a single unnamed dense vector ({src_vectors!r}).")

    if client.collection_exists(target):
        if not wipe:
            sys.exit(f"STOP: '{target}' already exists. Re-run with --wipe to rebuild it.")
        client.delete_collection(target)
    client.create_collection(collection_name=target, **hybrid_collection_config(src_vectors.size))

    copied, offset = 0, None
    while True:
        points, offset = client.scroll(
            collection_name=source, limit=BATCH, offset=offset, with_payload=True, with_vectors=True,
        )
        if not points:
            break
        sparse = sparse_embed_texts([p.payload.get("text", "") for p in points])
        client.upsert(
            collection_name=target,
            points=[
                models.PointStruct(id=p.id, payload=p.payload, vector={DENSE_VECTOR: p.vector, SPARSE_VECTOR: s})
                for p, s in zip(points, sparse)
            ],
        )
        copied += len(points)
        print(f"copied {copied} points", flush=True)
        if offset is None:
            break

    src_count = client.count(source, exact=True).count
    dst_count = client.count(target, exact=True).count
    print(f"done: {source}={src_count} points, {target}={dst_count} points")
    if src_count != dst_count:
        sys.exit("STOP: point counts differ")
    return dst_count


if __name__ == "__main__":
    wipe = "--wipe" in sys.argv
    args = [a for a in sys.argv[1:] if a != "--wipe"]
    src = args[0] if len(args) > 0 else "enterprise_rag"
    dst = args[1] if len(args) > 1 else "enterprise_rag_hybrid"
    build(src, dst, wipe=wipe)
