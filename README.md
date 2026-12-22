# Enterprise Agentic RAG

An IT-support assistant that answers questions about **Kubernetes, Databricks jobs, Intel hardware
and enterprise networking** from a private document set. It's built as a LangGraph agent behind a
FastAPI backend, with a Streamlit chat UI, and it shows its sources and reasoning steps with every answer.

The project was built **one stage at a time, one branch per stage**, from local ingestion up to a
production deployment on AWS. Each stage was merged into `main` through a pull request.

---

## What it does

- **Answers from your documents.** Questions are embedded, searched in Qdrant, reranked, and answered with sources.
- **Holds a conversation.** Follow-ups like "summarize that" use the chat history without searching again. The history is stored in Postgres, so it survives restarts.
- **Stays on topic and safe.** Off-topic questions, jailbreaks and prompt injections are stopped before they reach the agent.
- **Survives free-tier limits.** Each LLM call tries a chain of models through Cloudflare AI Gateway, which also caches and retries. If every model is busy, the API says so instead of failing.
- **Is measured.** It has a golden dataset, RAGAS-style metrics (faithfulness, answer relevancy, context precision) and a guardrails eval.
- **Is production-ready.** It has API-key auth, rate limits, health and readiness checks, Docker, CI, and CD to AWS ECS Fargate.

## Architecture

```mermaid
graph TD
    User((User)) --> UI[Streamlit UI]
    UI --> API[FastAPI /query<br/>API key + rate limits]
    API --> Guard{Guardrails<br/>NeMo + Prompt Guard}
    Guard -->|Blocked| UI
    Guard -->|Pass| Planner{Planner}
    Planner -->|Conversational| Responder
    Planner -->|Off-topic| Responder
    Planner -->|Technical| Retriever[Retriever<br/>Qdrant dense or hybrid]
    Retriever --> Rerank[Jina reranker]
    Rerank --> Responder
    Responder --> UI
    Planner & Responder -.LLM calls.-> GW[Cloudflare AI Gateway<br/>cache · retries]
    GW --> Groq[Groq gpt-oss-120b / 20b]
    GW --> OR[OpenRouter Nemotron]
    Responder -.-> Mem[(Neon Postgres<br/>conversation memory)]
    API -.-> Redis[(Upstash Redis<br/>rate limits)]
```

| Node | Job | Model chain |
|---|---|---|
| Planner | Classifies the question (technical / conversational / off-topic) and writes a search term | Groq `gpt-oss-120b` → Groq `gpt-oss-20b` → Nemotron |
| Retriever | Searches Qdrant (dense Jina embeddings, or dense + BM25 with RRF fusion) and reranks with Jina | — |
| Responder | Writes the answer from the retrieved context and chat history | Nemotron (`nvidia/nemotron-3.5-super-vl:free` on OpenRouter) |

## Stages

| Stage | Branch | What was added |
|---|---|---|
| 1 | — (first commit) | Data ingestion: load, chunk, embed and index documents into Qdrant |
| 2 | `feature/stage-2-basic-rag` | LangGraph agent (planner → retriever → responder), FastAPI backend, Streamlit UI |
| 3 | `feature/stage-3-rerank-memory` | FlashRank reranking and multi-turn memory |
| 4 | `feature/stage-4-guardrails` | NeMo Guardrails + Prompt Guard input gate, scoped responder, off-topic routing |
| 5 | `feature/stage-5-llm-gateway` | Cloudflare AI Gateway: caching, retries, model fallback |
| 6 | `feature/stage-6-evals` | Golden dataset, live eval pipeline, guardrails eval, RAGAS dashboard |
| 7 | `feature/stage-7-deployment` | Production prep (Jina, Neon memory, Upstash rate limits, API key, health checks, Docker, tests, CI), then AWS ECS Fargate deployment and CD through GitHub OIDC |
| 8 | `feature/stage-8-improvements` | OpenRouter Nemotron routing, reliability fixes, sentence-aware chunking, optional hybrid search |

Details for each part are in [DOCS/](DOCS/), and the Stage 8 changes are in
[DOCS/09_STAGE8_IMPROVEMENTS.md](DOCS/09_STAGE8_IMPROVEMENTS.md).

## Tech stack

| Area | Tools |
|---|---|
| Agent | LangGraph, LangChain |
| API / UI | FastAPI, slowapi, Streamlit |
| LLMs | Groq (`gpt-oss-120b`, `gpt-oss-20b`, Prompt Guard), OpenRouter (Nemotron), all through Cloudflare AI Gateway |
| Retrieval | Qdrant Cloud, Jina embeddings + reranker, FastEmbed BM25 (hybrid mode) |
| Safety | NeMo Guardrails, Llama Prompt Guard |
| Memory / limits | Neon Postgres (LangGraph checkpointer), Upstash Redis |
| Observability | Logfire, LangSmith |
| Delivery | Docker, docker compose, GitHub Actions (CI + CD), AWS ECS Fargate, ECR, ALB, Secrets Manager, CloudWatch |

---

## Run it locally

All the data services are hosted (Qdrant, Neon, Upstash, Jina, Cloudflare), so there's no database to start.

### 1. Configure

```powershell
copy .env.example .env     # then fill in your own keys
```

[DOCS/05_ENVIRONMENT_VARIABLES.md](DOCS/05_ENVIRONMENT_VARIABLES.md) explains every variable.
The required keys are `RAG_API_KEY`, the Cloudflare gateway settings (`CF_ACCOUNT_ID`, `CF_GATEWAY_ID`,
`CF_AIG_TOKEN`), `GROQ_API_KEY`, `OPENROUTER_API_KEY`, `JINA_API_KEY`, `QDRANT_*`, `POSTGRES_URI`
and `UPSTASH_REDIS_*`. Never commit `.env`.

### 2. Index the documents (once)

```powershell
uv pip install -r requirements.txt
python -m app.ingestion.processor DATA --wipe
python -m app.ingestion.build_hybrid          # optional: builds the hybrid (BM25) collection
```

### 3a. Start with Docker (recommended)

```powershell
docker compose up --build
```

- API: http://localhost:8000 (`/health` is open; `/ready`, `/graph` and `POST /query` need `Authorization: Bearer <RAG_API_KEY>`)
- UI: http://localhost:8501

The API waits until every required service answers (`STRICT_STARTUP`), so the first start takes 1.5 to 2.5 minutes.

### 3b. Or start without Docker

```powershell
uvicorn app.main:app --reload --port 8000
streamlit run ui/app.py
```

### Try it

```powershell
$headers = @{ "Authorization" = "Bearer <your RAG_API_KEY>" }
$body = @{ q = "How does the Horizontal Pod Autoscaler decide how many replicas to run?"; thread_id = "demo" } | ConvertTo-Json
Invoke-RestMethod -Uri http://localhost:8000/query -Method Post -Headers $headers -Body $body -ContentType "application/json"
```

Each response includes `answer`, `sources`, `thought_process` and `status`. The status is one of
`Response generated.`, `Blocked by guardrails.`, `Off-topic request...`, `busy` or `error`.

## Tests and evals

```powershell
pytest -q                               # 65 unit tests, no keys or network needed
python -m streamlit run evals/app.py    # eval dashboard (needs the API running on :8000)
```

CI ([.github/workflows/ci.yml](.github/workflows/ci.yml)) runs the tests and a Docker build on every push and pull request.

## Deployment

[deploy/aws/README.md](deploy/aws/README.md) describes the AWS setup. The API and the UI run as two
ECS Fargate services built from one image, in private subnets behind an Application Load Balancer.
Secrets come from Secrets Manager and logs go to CloudWatch.
[.github/workflows/cd.yml](.github/workflows/cd.yml) deploys every merge to `main`. It signs in to AWS
with GitHub OIDC, so no AWS keys are stored in GitHub.

The AWS environment has since been torn down to avoid costs. The task definitions, the deploy guide
and the CD workflow are kept so it can be rebuilt.

## Project layout

```
app/
  agents/          LangGraph graph, state, planner / retriever / responder nodes
  gateway/         Cloudflare AI Gateway client, model chains, busy handling
  guardrails/      NeMo Guardrails flows + Prompt Guard
  ingestion/       loaders, chunking, indexing, hybrid collection builder
  services/        Qdrant retrieval (dense / hybrid), BM25, health checks
  main.py          FastAPI app: auth, rate limits, /query
ui/                Streamlit chat UI
evals/             golden dataset, eval pipeline, metrics, dashboard
tests/             pytest suite
deploy/aws/        ECS task definitions and deployment guide
DOCS/              per-topic deep dives
```
