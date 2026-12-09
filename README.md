# Enterprise Agentic RAG

A production-style **agentic RAG assistant** for technical documentation (Kubernetes Jobs, CronJobs, autoscaling and work queues). A LangGraph agent plans, retrieves, reranks and answers, behind safety guardrails, an LLM gateway, authentication and rate limits. It is measured with a RAGAS evaluation suite, and it was **deployed on AWS ECS Fargate with a GitHub Actions CI/CD pipeline**.

The project was built in seven stages, one branch and one PR per stage.

<!-- Screenshots: add your images to docs/screenshots/ and they will show here -->
<!-- ![Chat UI](docs/screenshots/ui.png) -->
<!-- ![CD pipeline](docs/screenshots/cd-run.png) -->

## Highlights

- **Agentic pipeline (LangGraph):** a Planner routes each question to retrieval, a conversational reply, or a polite decline when the question is off-topic.
- **Two-stage retrieval:** Qdrant vector search (Jina embeddings v3, 1024-dim) → Jina reranker → top 5 chunks, with sources shown in the UI.
- **Guardrails:** Llama Prompt Guard 2 catches prompt injection, and NeMo Guardrails catches jailbreaks and off-topic requests, before any agent LLM call is made.
- **LLM gateway:** every agent LLM call goes through Cloudflare AI Gateway, with caching, retries and automatic fallback from `gpt-oss-120b` to `gpt-oss-20b` (Groq).
- **Memory:** multi-turn conversations persist in Neon Postgres (LangGraph checkpointer).
- **Production hardening:**
  - bearer-token API key
  - per-client rate limits shared across containers (Upstash Redis)
  - `/health` and `/ready` checks
  - strict startup
- **Evaluation:** a golden dataset and the live pipeline, scored with RAGAS metrics and a guardrails test suite, shown on a Streamlit dashboard.
- **Observability:** LangSmith traces of the LLM calls, Logfire spans for every pipeline step, and CloudWatch logs on AWS.
- **Cloud deployment:**
  - ECS Fargate in private subnets behind an ALB
  - secrets in AWS Secrets Manager
  - least-privilege IAM
  - CI/CD through GitHub OIDC, with no AWS keys stored anywhere

## Architecture

```mermaid
graph TB
    User((User)) --> UI["Streamlit UI"]
    UI -->|"Bearer API key"| API["FastAPI /query<br/>auth · rate limit (Upstash)"]
    API --> PG{"🛡️ Prompt Guard<br/>+ NeMo Guardrails"}
    PG -->|blocked| UI
    PG -->|pass| PL["🗺️ Planner"]
    PL -->|technical| RT["🔍 Retriever"]
    PL -->|conversational / off-topic| RS["💬 Responder"]
    RT --> QD[("Qdrant Cloud<br/>Jina embeddings")]
    QD --> RR["Jina Reranker"]
    RR --> RS
    PL & RS --> GW["Cloudflare AI Gateway<br/>cache · retries · fallback"]
    GW --> GROQ["Groq<br/>gpt-oss-120b → 20b"]
    RS -.-> MEM[("Neon Postgres<br/>conversation memory")]
    MEM -.-> PL
    RS --> API --> UI
```

## Tech stack

| Area | Tools |
|---|---|
| Agent and API | LangGraph, LangChain, FastAPI, Uvicorn |
| UI | Streamlit |
| LLMs | Groq (`openai/gpt-oss-120b`, `gpt-oss-20b`, `llama-prompt-guard-2-86m`) via Cloudflare AI Gateway |
| Retrieval | Qdrant Cloud, Jina Embeddings v3, Jina Reranker |
| Safety | NeMo Guardrails, Llama Prompt Guard 2 |
| State | Neon Postgres (memory), Upstash Redis (rate limits) |
| Evaluation | RAGAS, golden dataset, guardrails test suite |
| Observability | LangSmith, Pydantic Logfire, AWS CloudWatch |
| Delivery | Docker, docker-compose, pytest, GitHub Actions (CI + CD) |
| Cloud | AWS: ECS Fargate, ECR, ALB, VPC, NAT, Secrets Manager, IAM, CloudWatch |

## AWS deployment

```mermaid
flowchart LR
    U((User)) -->|HTTP| ALB[Application Load Balancer<br/>public subnets]
    ALB -->|/ui*| UI[rag-ui · Fargate]
    ALB -->|/query, /health…| API[rag-api · Fargate]
    subgraph VPC["VPC 10.0.0.0/16 — private subnets"]
        UI
        API
    end
    API --> NAT[NAT gateway] --> EXT[Groq · Cloudflare · Jina<br/>Qdrant · Neon · Upstash]
    SM[(Secrets Manager)] -.-> API & UI
```

- **One Docker image, two services.** The API uses the image's default command. The UI's task definition overrides it to start Streamlit.
- **Network:**
  - Containers run in **private subnets** with no public IPs.
  - Only the ALB is internet-facing.
  - Security groups allow ports 8080 and 8501 **only from the ALB**.
- **Secrets:** a single Secrets Manager secret is injected into the containers at startup. The execution role can read **only that one secret**.
- **Real client IPs:** uvicorn trusts `X-Forwarded-For` only from the VPC range, so rate limits apply per real client IP, not per load balancer.

Details, resources, cost and teardown order are in [deploy/aws/README.md](deploy/aws/README.md). The task definitions are in [deploy/aws/task-definitions/](deploy/aws/task-definitions/).

### CI/CD

```
PR → CI (pytest + docker build) → merge to main
   → CD: pytest → build image → push to ECR as :<commit-sha>
        → register new task definitions → rolling ECS deploy → wait for health checks
```

- **CI:** [.github/workflows/ci.yml](.github/workflows/ci.yml). **CD:** [.github/workflows/cd.yml](.github/workflows/cd.yml).
- **Sign-in:** GitHub's OIDC token is exchanged for a short-lived AWS role session. The role's trust policy accepts **only this repository's `main` branch**.
- **Permissions:** the role can only push to one ECR repo and update two ECS services.
- **Safe rollouts:** deployments have zero downtime, and the ECS deployment circuit breaker rolls back automatically if a new version fails its health check.

## Run locally

**Requirements:** Python 3.11, Docker (optional), and accounts for Groq, Qdrant Cloud and Jina. Neon, Upstash, Cloudflare AI Gateway, LangSmith and Logfire are optional or have fallbacks.

```powershell
# 1. Configure
copy .env.example .env        # fill in your keys

# 2. Install
uv venv; uv pip install -r requirements.txt

# 3. Index the documents into Qdrant
python -m app.ingestion.processor DATA --wipe

# 4. Run the API and the UI (two terminals)
uvicorn app.main:app --port 8000
streamlit run ui/app.py
```

Or with Docker: `docker compose up --build`, which serves the API on http://localhost:8000 and the UI on http://localhost:8501.

**Tests:** `pytest -q`. They need no secrets or external services.
**Evaluation dashboard:** `streamlit run evals/app.py`, with the API running.

## API

| Endpoint | Auth | Purpose |
|---|---|---|
| `POST /query` | Bearer key | Ask a question. Body: `{"q": "...", "thread_id": "..."}` |
| `GET /health` | none | Liveness, used by the ALB |
| `GET /ready` | Bearer key | Checks Qdrant, Groq, Neon, Upstash and the other dependencies |
| `GET /graph` | Bearer key | The LangGraph structure |

## Stages

| # | Branch | What was added |
|---|---|---|
| 1 | initial commits on `main` | Parse PDF, DOCX, PPTX, HTML and TXT → chunk → embed → index into Qdrant |
| 2 | `feature/stage-2-basic-rag` | LangGraph agent + FastAPI + Streamlit |
| 3 | `feature/stage-3-rerank-memory` | Reranking and multi-turn memory |
| 4 | `feature/stage-4-guardrails` | NeMo Guardrails + Prompt Guard, scoped responder, off-topic routing |
| 5 | `feature/stage-5-llm-gateway` | Cloudflare AI Gateway: cache, retries, model fallback |
| 6 | `feature/stage-6-evals` | Golden dataset, live-pipeline evals, guardrails eval, RAGAS dashboard |
| 7 | `feature/stage-7-deployment` | Production prep (auth, rate limits, health checks, Neon, Upstash, Docker, tests, CI), then AWS ECS deployment and CD |

More detail is in [DOCS/](DOCS/): ingestion, agent nodes, tracing, environment variables, known gotchas, reranking and guardrails.
