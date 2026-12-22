# One image for both the API and the Streamlit UI (docker compose / ECS choose the command).
# Same Python version as the local .venv, so the pinned versions behave the same.
FROM python:3.11-slim-bookworm

# uv: much faster than pip for installing the pinned requirements.
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# Security patches for the base OS; libgomp1 is needed by onnxruntime (NeMo's embedding model).
RUN apt-get update && apt-get upgrade -y && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Layer: dependencies only. Rebuilt only when requirements-prod.txt changes, not on code edits.
COPY requirements-prod.txt .
RUN uv pip install --system --no-cache -r requirements-prod.txt

# Bake NeMo's small embedding model (~90 MB) and the BM25 model used by RETRIEVAL_MODE=hybrid
# into the image so startup doesn't download them.
ENV FASTEMBED_CACHE_PATH=/app/.cache/fastembed
RUN python -c "from fastembed import TextEmbedding, SparseTextEmbedding; TextEmbedding('sentence-transformers/all-MiniLM-L6-v2'); SparseTextEmbedding('Qdrant/bm25')"

# Layer: source code.
COPY app/ ./app/
COPY ui/ ./ui/

# Run as a non-root user (if someone breaks into the app, they don't get root in the container).
RUN useradd -m appuser && chown -R appuser /app
USER appuser

EXPOSE 8080

# --proxy-headers: behind a load balancer, rate-limit by the real client IP from X-Forwarded-For.
# Uvicorn only trusts that header from the addresses in $FORWARDED_ALLOW_IPS (default 127.0.0.1,
# i.e. nobody here). On AWS set FORWARDED_ALLOW_IPS to the VPC range (e.g. 10.0.0.0/16) so only the
# load balancer is trusted. Never "*": then any client can send a fake X-Forwarded-For and get
# a fresh rate limit on every request (tested: it bypassed the limit).
ENV FORWARDED_ALLOW_IPS=127.0.0.1
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080", "--proxy-headers", "--timeout-graceful-shutdown", "5"]
