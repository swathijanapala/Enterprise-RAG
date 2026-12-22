# 🔑 Environment Variables & Configuration

The project uses a `.env` file for local development. Copy `.env.example` to
`.env` and fill in your values before running anything.

This is a **living reference** — it grows one section at a time as each
lesson introduces new configuration.

---

## 🌐 Gemini Embeddings

| Variable | Description | Example |
| :--- | :--- | :--- |
| `GEMINI_API_KEY` | Google Gemini API key used to generate 3072-dim embeddings via `gemini-embedding-2-preview` | `AIza...` |

---

## 🗄️ Vector Database

| Variable | Description | Example |
| :--- | :--- | :--- |
| `QDRANT_API_KEY` | Qdrant Cloud access token | `xyz...` |
| `QDRANT_CLUSTER_ENDPOINT` | Full URL of your Qdrant Cloud cluster | `https://your-cluster.cloud.qdrant.io:6333` |
| `RETRIEVAL_MODE` | Stage 8. `dense` (Jina only, collection `enterprise_rag`) or `hybrid` (Jina + BM25 fused with RRF, collection `enterprise_rag_hybrid`) | `dense` |
| `QDRANT_COLLECTION` | Optional override of the collection name | `enterprise_rag` |

---

## 🧠 LLMs (Stage 8 routing)

| Variable | Description | Example |
| :--- | :--- | :--- |
| `GROQ_API_KEY` | Groq key: planner's first choice (gpt-oss-120b → 20b) and the guardrails | `gsk_...` |
| `GROQ_FALLBACK_API_KEY` | Optional second Groq key for gpt-oss-20b, so the fallback has its own limits | `gsk_...` |
| `OPENROUTER_API_KEY` | **Required.** OpenRouter key: Nemotron answers every question and is the planner's last fallback | `sk-or-v1-...` |
| `NEMOTRON_MODEL` | Optional override of the OpenRouter model | `nvidia/nemotron-3.5-super-vl:free` |
| `PLANNER_HISTORY_MESSAGES` / `PLANNER_HISTORY_CHARS` | How much history the planner sees (default: last 6 messages, 500 characters each) | `6` / `500` |
| `BURST_LIMIT_PER_MINUTE` | Questions per minute per client IP (was `RATE_LIMIT_PER_MINUTE`, still accepted) | `20` |
| `RATE_LIMIT_PER_DAY` | Questions per day per client IP | `100` |

---

## 🕵️ Observability

| Variable | Description | Example |
| :--- | :--- | :--- |
| `LOGFIRE_TOKEN` | Pydantic Logfire token — traces every parsing and indexing step | `logfire_...` |

---

## 🔒 Security Best Practices
1.  **Never** commit your `.env` file to Git — it is in `.gitignore`.
2.  Use `.env.example` as the template when onboarding new developers.
