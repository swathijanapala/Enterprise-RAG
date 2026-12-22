# Architecture

This document shows how the app is built today (after Stage 8), how one question moves through it,
and how the design grew stage by stage. Details for each part are in [DOCS/](DOCS/).

## System overview (Stage 8)

```mermaid
graph TB

    subgraph UI ["1. User Interface"]
        direction LR
        CHAT["Streamlit Chat UI"]
    end

    subgraph EDGE ["2. API + Safety Gate"]
        direction LR
        API["⚡ FastAPI /query\nBearer API key · rate limits"]
        PG{"🛡️ Prompt Guard\njailbreak score"}
        GR{"🛡️ NeMo Guardrails\ngreetings · capabilities · off-topic · known jailbreaks"}
    end

    subgraph AGENT ["3. Agent Engine (LangGraph)"]
        direction LR
        PL["🗺️ Planner\nintent + search term"]
        RT["🔍 Retriever\nsearch 15 → rerank to 5"]
        RS["💬 Responder\nanswer from context + history"]
    end

    subgraph LLM ["4. LLM Gateway (Cloudflare AI Gateway)"]
        direction LR
        GW["🛣️ cache · retries · metadata"]
        G1["Groq gpt-oss-120b"]
        G2["Groq gpt-oss-20b"]
        NM["OpenRouter Nemotron"]
    end

    subgraph KNOWLEDGE ["5. Knowledge"]
        direction LR
        EMB["Jina embeddings v3"]
        QD[("🗄️ Qdrant Cloud\ndense or hybrid (BM25 + RRF)")]
        RR["Jina reranker v3"]
    end

    subgraph STATE ["6. State"]
        direction LR
        MEM[("💾 Neon Postgres\nconversation memory")]
        RL[("⏱️ Upstash Redis\nrate-limit counters")]
    end

    CHAT -->|question| API
    API -.-> RL
    API --> PG
    PG -->|"❌ blocked"| CHAT
    PG -->|pass| GR
    GR -->|"❌ fired"| CHAT
    GR -->|"✅ pass"| PL
    PL -->|technical| RT
    PL -->|conversational / off-topic| RS
    RT --> EMB --> QD --> RR --> RS
    RS --> API --> CHAT
    PL -.-> GW
    RS -.-> GW
    GW -->|planner| G1
    G1 -.->|busy| G2
    G2 -.->|busy| NM
    GW -->|responder| NM
    RS -.-> MEM
    MEM -.-> PL

    classDef ui        fill:#2563EB,stroke:#1E40AF,color:#fff
    classDef safety    fill:#DC2626,stroke:#991B1B,color:#fff
    classDef agent     fill:#7C3AED,stroke:#5B21B6,color:#fff
    classDef llm       fill:#0F766E,stroke:#134E4A,color:#fff
    classDef knowledge fill:#D97706,stroke:#92400E,color:#fff
    classDef state     fill:#4B5563,stroke:#1F2937,color:#fff

    class CHAT ui
    class API,PG,GR safety
    class PL,RT,RS agent
    class GW,G1,G2,NM llm
    class EMB,QD,RR knowledge
    class MEM,RL state
```

## One question, step by step

1. **Auth and limits** ([app/main.py](app/main.py)). `/query` needs `Authorization: Bearer <RAG_API_KEY>`.
   Each client is limited to `BURST_LIMIT_PER_MINUTE` (20) and `RATE_LIMIT_PER_DAY` (100) requests,
   with the counters kept in Upstash Redis. If Redis drops, counting falls back to memory.
2. **Guardrails** ([app/guardrails/rails.py](app/guardrails/rails.py)) run in `main.py` before the
   graph, on the raw message only. The answer is never re-checked.
   - *Layer 1:* Prompt Guard (`llama-prompt-guard-2-86m` on Groq, called directly, not through the
     gateway) scores the message, and anything over 0.5 is refused.
   - *Layer 2:* NeMo Guardrails Colang flows answer greetings, capability questions, farewells and
     known jailbreaks with fixed replies.
3. **Planner** ([planner.py](app/agents/nodes/planner.py)) classifies the question as `TECHNICAL`,
   `CONVERSATIONAL` or `OFF_TOPIC` and writes a search term. It sees only the last 6 messages, each
   cut to 500 characters.
4. **Retriever** ([retriever.py](app/agents/nodes/retriever.py)) runs for technical questions only.
   It embeds the search term with Jina and takes the top 15 chunks from Qdrant, then reranks them
   with Jina down to 5.
   - `RETRIEVAL_MODE=dense` uses the `enterprise_rag` collection.
   - `RETRIEVAL_MODE=hybrid` uses `enterprise_rag_hybrid`. It runs a dense search and a BM25 search
     and merges them with Reciprocal Rank Fusion.
5. **Responder** ([responder.py](app/agents/nodes/responder.py)) answers from up to 25,000 characters
   of context plus the full chat history. Off-topic questions get a fixed scoped refusal.
6. **Memory.** The conversation is saved once per question (`durability="exit"`) to Neon Postgres,
   keyed by `thread_id`. Without `POSTGRES_URI` it falls back to in-RAM `MemorySaver`.

### LLM routing and "busy"

Every planner and responder call goes through [app/gateway/client.py](app/gateway/client.py),
which talks to Cloudflare AI Gateway's per-provider endpoints. The gateway caches responses,
retries, and tags each call with metadata.

| Node | Chain (next model tried on 429 / 503 / timeout) | Why |
|---|---|---|
| Planner | Groq `gpt-oss-120b` → Groq `gpt-oss-20b` → Nemotron | Short prompt; Groq is fast but counts tokens per minute |
| Responder | Nemotron (`nvidia/nemotron-3.5-super-vl:free`) | Long prompt; OpenRouter's free tier counts requests, not tokens |

If every model in a chain is rate-limited, `LLMBusyError` is raised. `/query` then returns HTTP 200
with `status: "busy"` and a "try again in a minute" reply. A real failure still returns `status: "error"`.

## Ingestion (offline)

```mermaid
flowchart LR
    D[DATA/ · pdf, docx, pptx, html, md] --> L[Loaders] --> C[Chunker<br/>paragraphs → lines → sentences → words]
    C --> E[Jina embeddings] --> Q[(Qdrant enterprise_rag)]
    Q -->|build_hybrid.py| H[(enterprise_rag_hybrid<br/>+ BM25 sparse vectors)]
```

- Run `python -m app.ingestion.processor DATA --wipe` to index. Run
  `python -m app.ingestion.build_hybrid` to copy the collection and add BM25 vectors (no Jina calls).
- Text is split at blank lines, then at line breaks. A piece that is still too big is cut at a sentence end (if that keeps it at least half full), else at a space, else at a hard cut, so no chunk goes over the size limit.

## Health and startup

- `/health` is open. It answers once startup has finished (the load balancer and Docker health check use it).
- `/ready` needs the API key. It checks Postgres, Redis, Qdrant, Groq (optional), OpenRouter, Jina embeddings and the Jina reranker (optional).
- With `STRICT_STARTUP=true`, as in Docker and AWS, the API refuses to start if a required service is down.

## Deployment

```mermaid
flowchart LR
    Dev[git push / PR] --> CI[GitHub Actions CI<br/>pytest + docker build]
    CI -->|merge to main| CD[CD workflow<br/>GitHub OIDC → IAM role]
    CD --> ECR[(ECR image)]
    ECR --> ECS
    User((User)) --> ALB[ALB :80]
    subgraph ECS [ECS Fargate · private subnets]
        API2[rag-api :8080]
        UI2[rag-ui :8501]
    end
    ALB -->|/ui*| UI2
    ALB -->|default| API2
    SM[(Secrets Manager)] -.-> ECS
    ECS -.logs.-> CW[(CloudWatch)]
    ECS -->|NAT| EXT[Groq · OpenRouter · Cloudflare · Jina<br/>Qdrant · Neon · Upstash]
```

One Docker image runs both services: the API is the default `CMD`, and the UI overrides the command.
Locally, `docker compose up --build` runs the same two containers. See [deploy/aws/README.md](deploy/aws/README.md).
The AWS environment has been torn down to avoid costs. The files to rebuild it are kept.

## How it grew

| Stage | Architecture change |
|---|---|
| 1 | Offline ingestion: loaders → chunker → embeddings → Qdrant |
| 2 | LangGraph agent (planner → retriever → responder) behind FastAPI, with a Streamlit UI; LLMs called directly on Groq |
| 3 | FlashRank local reranker after retrieval; `MemorySaver` conversation memory |
| 4 | Guardrails gate in front of the graph (NeMo + Prompt Guard); off-topic route that skips retrieval |
| 5 | Planner and responder moved onto Cloudflare AI Gateway (cache, retries, model fallback). Prompt Guard stays direct |
| 6 | Evals sit outside the app and call `/query` with a golden dataset, scoring faithfulness, relevancy and context precision |
| 7 | Hosted services replace local ones: Jina embeddings and reranker (replacing FlashRank), Neon memory, Upstash rate limits. Adds API key, health checks, Docker, CI, then ECS Fargate and CD |
| 8 | Per-node model chains with OpenRouter Nemotron and a "busy" status; reliability fixes (Redis retry, Neon idle check, single checkpoint save); sentence-aware chunking; optional hybrid search |
