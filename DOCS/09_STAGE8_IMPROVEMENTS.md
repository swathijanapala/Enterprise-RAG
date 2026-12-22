# 🚀 Stage 8: Improvements (LLM routing, reliability, chunking, hybrid search)

Stage 8 fixes the bottlenecks that showed up once the app ran in production and under evals.
It is a port of the same stage in the reference repo (`kiranman1729/enterprise-rag`, branch
`stage-8-improvements`), adapted to this codebase.

---

## 1. LLM routing: Nemotron on OpenRouter

**The problem.** Planner and responder both ran on Groq's free tier: **8,000 tokens per minute**
per model. One question used ~5-7k tokens (most of it the responder's RAG context), so two
questions in a minute already hit `429 Too Many Requests`, and evals ran into it constantly.

**The fix.** Each node calls a *chain* of models through the Cloudflare gateway; when one is
rate-limited, overloaded or times out, the next is tried.

```mermaid
flowchart LR
    P[Planner] --> G1[Groq gpt-oss-120b] -->|429/503/timeout| G2[Groq gpt-oss-20b] -->|429/503/timeout| N1[Nemotron · OpenRouter]
    R[Responder] --> N2[Nemotron · OpenRouter]
    N1 & N2 -->|all busy| B["/query → status 'busy'<br/>'try again in a minute'"]
```

| Node | Chain | Why |
|---|---|---|
| Planner | Groq 120b → Groq 20b → Nemotron | Short prompt (~1k tokens). Groq is fast and counts tokens |
| Responder | Nemotron only | Long prompt (up to 25k characters of context). OpenRouter's free tier counts **requests** (20/minute), not tokens |

- **Nemotron** is `nvidia/nemotron-3.5-super-vl:free` (NVIDIA's open model, served free by OpenRouter, 1M-token context). Its reasoning mode is switched off (`{"reasoning": {"enabled": False}}`), because reasoning is slower and can use up the reply.
- **OpenRouter's free limits** are 20 requests/minute, and 50 requests/day, or 1,000/day once the account has bought $10 of credits.
- **Busy, not broken:** when every model in a chain is rate-limited, `complete()` raises `LLMBusyError`. `/query` then answers HTTP 200 with `status: "busy"` and *"The assistant is busy right now. Please try again in a minute."* A real error (bad request, wrong key) is still reported as `error`.
- **The planner sees less history:** only the last 6 messages, each cut to 500 characters, so a long chat can't push it past Groq's limit. The responder still gets the full history.
- **Tolerant labels:** `OFF_TOPIC.`, `"Conversational"` and `off-topic` all count as the label. Different models word them slightly differently.
- **NUL characters (`\x00`)** are removed from every model reply. Postgres can't store them, and one in a planner reply made saving the conversation fail.
- **Health checks:** `llm_groq` is optional (the planner can fall back) and `llm_openrouter` is required. A rate-limited model counts as reachable.

Code: [app/gateway/client.py](../app/gateway/client.py), [planner.py](../app/agents/nodes/planner.py), [responder.py](../app/agents/nodes/responder.py).

## 2. Reliability

| Change | Before | After |
|---|---|---|
| Burst limit | 10/minute (`RATE_LIMIT_PER_MINUTE`) | 20/minute (`BURST_LIMIT_PER_MINUTE`; the old name still works) |
| Redis limiter | One connection closed by Upstash → HTTP 500 | PING idle connections (30 s), retry twice, fall back to in-memory counting |
| Neon memory | First question after a 5-minute pause failed (Neon closed every connection) | After 4 idle minutes the pool checks all its connections at once |
| Checkpoint saves | After every graph step (several DB calls per question) | Once per question (`durability="exit"`) |
| Prompt Guard rate limit | Check silently skipped | Wait as long as Groq asks, retry once, then "busy". If the daily limit is used up, skip the check |
| Evals | A rate-limited answer was scored as wrong | `busy`/`error` replies are retried up to 3 times, 60 s apart |

## 3. Chunking

The reference repo found chunks of up to **656,603 characters**: HTML/PDF text with no blank lines
became one chunk. This repo had already fixed that in Stage 7 (lines, then words). Stage 8 adds
**sentence ends** as a preferred cut point, and the responder now **skips only a chunk that
doesn't fit** the context budget instead of dropping every chunk after it.
The current data was checked: no chunk is over 1,500 characters, so no re-ingestion is needed.

## 4. Hybrid search (optional)

Dense vectors (Jina) match *meaning*, but can miss exact terms like `job-wq-2`, `--cpu-percent` or
`concurrencyPolicy`. BM25 matches the words themselves. Hybrid mode runs both and merges them:

```
question ─┬─ Jina embedding ─► dense search (top 2×limit) ─┐
          └─ BM25 (local)   ─► keyword search (top 2×limit) ┴─► Reciprocal Rank Fusion ─► top limit ─► Jina reranker
```

- BM25 comes from FastEmbed's `Qdrant/bm25`. It runs locally, needs no key, and is baked into the Docker image. Qdrant adds IDF at query time.
- The default stays `dense`. To try hybrid:
  ```powershell
  python -m app.ingestion.build_hybrid        # copies enterprise_rag -> enterprise_rag_hybrid, adds BM25 (no Jina calls)
  # then in .env:  RETRIEVAL_MODE = hybrid
  ```
- In hybrid mode `score` is the RRF score, not cosine similarity.

Code: [sparse.py](../app/services/retrieval/sparse.py), [qdrant_service.py](../app/services/retrieval/qdrant_service.py), [build_hybrid.py](../app/ingestion/build_hybrid.py).
