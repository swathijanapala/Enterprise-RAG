import os
from urllib.parse import quote

from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class Settings:
    # --- GEMINI EMBEDDINGS ---
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

    # --- EMBEDDING MODEL (pinned) ---
    # Ingestion and queries MUST use the same model, so there is no automatic fallback.
    #   "jina"   -> jina-embeddings-v3 via API, 1024-dim (default: stateless, no PyTorch in the image)
    #   "gemini" -> gemini-embedding-2-preview, 3072-dim
    #   "local"  -> sentence-transformers all-mpnet-base-v2, 768-dim
    # If you change this, re-run ingestion with --wipe (vectors from different models don't mix).
    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "jina").strip().lower()

    # --- JINA AI (embeddings + reranker) ---
    JINA_API_KEY = (os.getenv("JINA_API_KEY") or "").strip()

    # --- VECTOR DB (QDRANT) ---
    QDRANT_URL = os.getenv("QDRANT_CLUSTER_ENDPOINT")
    QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
    # Retrieval mode:
    #   "dense"  -> Jina vectors only (collection "enterprise_rag")
    #   "hybrid" -> Jina vectors + BM25 keyword vectors, merged with Reciprocal Rank Fusion
    #               (collection "enterprise_rag_hybrid"; build it with: python -m app.ingestion.build_hybrid)
    RETRIEVAL_MODE = (os.getenv("RETRIEVAL_MODE") or "dense").strip().lower()
    if RETRIEVAL_MODE not in ("dense", "hybrid"):
        raise ValueError(f"RETRIEVAL_MODE must be 'dense' or 'hybrid', got {RETRIEVAL_MODE!r}.")
    QDRANT_COLLECTION = (os.getenv("QDRANT_COLLECTION") or "").strip() or (
        "enterprise_rag_hybrid" if RETRIEVAL_MODE == "hybrid" else "enterprise_rag"
    )

    # --- REASONING ENGINE (GROQ) ---
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    GROQ_MODEL = "openai/gpt-oss-120b"
    GROQ_GUARD_MODEL = "openai/gpt-oss-20b"  # LLM handed to NeMo (intent matching itself is embeddings-only)
    GROQ_FALLBACK_API_KEY = os.getenv("GROQ_FALLBACK_API_KEY")

    # --- ASSISTANT SCOPE ---
    # What the assistant answers about. Must match the documents in DATA/true_data: if a topic
    # is in the knowledge base but missing here, the planner wrongly refuses it as off-topic
    # (found by the Stage 6 evals: Databricks and Redis-work-queue questions were refused).
    ASSISTANT_SCOPE = (
        "Kubernetes (workloads, Jobs and CronJobs, parallel work queues, pod autoscaling, "
        "job monitoring, local clusters, and tools used with it such as kubectl, Minikube, "
        "Redis-based work queues and the Metrics Server), Databricks job management "
        "(CLI, SDK, REST API), Intel hardware, and enterprise networking"
    )

    # --- PROMPT-INJECTION CLASSIFIER (GROQ) ---
    # Llama Prompt Guard 2 returns a jailbreak probability (0..1) instead of chat text.
    PROMPT_GUARD_MODEL = "meta-llama/llama-prompt-guard-2-86m"
    PROMPT_GUARD_THRESHOLD = 0.5  # block when score > this

    # --- LLM GATEWAY (CLOUDFLARE AI GATEWAY) ---
    # The course uses Portkey; its signup was closed, so we use Cloudflare AI Gateway.
    CF_ACCOUNT_ID = os.getenv("CF_ACCOUNT_ID")
    CF_GATEWAY_ID = os.getenv("CF_GATEWAY_ID")
    CF_AIG_TOKEN = os.getenv("CF_AIG_TOKEN")            # gateway auth token (cf-aig-authorization)
    GATEWAY_PRIMARY_MODEL = GROQ_MODEL                  # openai/gpt-oss-120b
    GATEWAY_FALLBACK_MODEL = "openai/gpt-oss-20b"
    GATEWAY_MAX_ATTEMPTS = 3                            # 1 try + 2 retries per model (Cloudflare max: 5)
    GATEWAY_RETRY_DELAY_MS = 1000                       # first retry delay, grows exponentially
    GATEWAY_CACHE_TTL = 3600                            # seconds a cached response stays valid (min 60)

    # --- LLM ROUTING (Stage 8, app/gateway/client.py) ---
    #   planner:   Groq gpt-oss-120b -> Groq gpt-oss-20b -> Nemotron on OpenRouter
    #   responder: Nemotron on OpenRouter only (its long prompts don't fit Groq's 8,000 tokens/minute)
    # When every model of a call is rate-limited, /query answers "busy, try again in a minute".
    OPENROUTER_API_KEY = (os.getenv("OPENROUTER_API_KEY") or "").strip()
    # Free model: 20 requests/minute and 1,000/day for the whole OpenRouter account
    # (1,000/day only after buying $10 of credits once; 50/day before that).
    NEMOTRON_MODEL = os.getenv("NEMOTRON_MODEL", "nvidia/nemotron-3.5-super-vl:free")
    # The planner sees only the last messages of the conversation, each cut short, so a long chat
    # cannot push it past Groq's 8,000 tokens/minute. The responder still gets the full history.
    PLANNER_HISTORY_MESSAGES = int(os.getenv("PLANNER_HISTORY_MESSAGES", "6"))   # last 3 questions + 3 answers
    PLANNER_HISTORY_CHARS = int(os.getenv("PLANNER_HISTORY_CHARS", "500"))       # per message

    # --- EVALS (Stage 6) ---
    # The judge LLM scores answers. A separate key (JUDGE_GROQ) keeps eval runs from using up
    # the live app's Groq rate limit; the main key is used if it isn't set.
    JUDGE_API_KEY = os.getenv("JUDGE_GROQ") or GROQ_API_KEY
    # Course used llama-3.1-8b-instant (not on this account). Override in .env, e.g. when a
    # model's daily token quota is used up: JUDGE_MODEL=openai/gpt-oss-120b
    JUDGE_MODEL = os.getenv("JUDGE_MODEL", "openai/gpt-oss-20b")
    EVAL_API_URL = os.getenv("EVAL_API_URL", "http://localhost:8000/query")

    # --- CONVERSATION MEMORY (Neon Postgres) ---
    # Neon connection string. Empty = in-memory MemorySaver (lost on restart, not shared
    # between containers). Set it for any deployment.
    POSTGRES_URI = (os.getenv("POSTGRES_URI") or "").strip()

    # --- RATE-LIMIT STORE (Upstash Redis) ---
    # Counters shared by every API container behind a load balancer. Empty = in-memory counters.
    UPSTASH_REDIS_REST_URL = (os.getenv("UPSTASH_REDIS_REST_URL") or "").strip().rstrip("/")
    UPSTASH_REDIS_REST_TOKEN = (os.getenv("UPSTASH_REDIS_REST_TOKEN") or "").strip()

    @property
    def redis_url(self) -> str:
        """TLS Redis URL built from the Upstash REST credentials (same host; the token is the password)."""
        if not (self.UPSTASH_REDIS_REST_URL and self.UPSTASH_REDIS_REST_TOKEN):
            return ""
        host = self.UPSTASH_REDIS_REST_URL.removeprefix("https://").removeprefix("http://")
        return f"rediss://default:{quote(self.UPSTASH_REDIS_REST_TOKEN, safe='')}@{host}:6379"

    # --- API SECURITY ---
    # Clients must send "Authorization: Bearer <RAG_API_KEY>" to /query, /graph and /ready.
    # There is no "no key = open API" mode: main.py refuses to start without it, so a
    # deployment that forgets the key fails loudly instead of being open to everyone.
    RAG_API_KEY = (os.getenv("RAG_API_KEY") or "").strip()
    # Per-client (IP) limits on /query.
    # Burst limit: the most questions in one minute (stops sudden spikes). Rate limit: the total per day.
    # 20/minute fits the free tiers: the planner (~1,000 tokens with the history limit) runs on Groq
    # (8,000 tokens/minute per model), and the responder on Nemotron (OpenRouter: 20 requests/minute).
    # Every user of the Streamlit UI reaches the API from the UI's one IP, so they share these limits.
    # RATE_LIMIT_PER_MINUTE is the Stage 7 name, still accepted.
    BURST_LIMIT_PER_MINUTE = int(os.getenv("BURST_LIMIT_PER_MINUTE") or os.getenv("RATE_LIMIT_PER_MINUTE") or "20")
    RATE_LIMIT_PER_DAY = int(os.getenv("RATE_LIMIT_PER_DAY", "100"))

    # --- STARTUP BEHAVIOUR ---
    # true = the API refuses to start when a required service is unreachable.
    # Use it in deployments so a broken container never receives traffic.
    STRICT_STARTUP = os.getenv("STRICT_STARTUP", "false").strip().lower() == "true"

    # --- OBSERVABILITY ---
    LANGSMITH_TRACING = os.getenv("LANGSMITH_TRACING", "true")
    LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY", "")
    LANGSMITH_PROJECT = os.getenv("LANGSMITH_PROJECT", "rag_scale_test")
    LANGSMITH_ENDPOINT = os.getenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")


settings = Settings()

# Apply LangChain environment variables for automatic tracing.
# Tracing is only switched on when a key exists: without one, LangSmith logs a 401 on every step.
_tracing_on = settings.LANGSMITH_TRACING.lower() == "true" and bool(settings.LANGSMITH_API_KEY)
os.environ["LANGCHAIN_TRACING_V2"] = "true" if _tracing_on else "false"
os.environ["LANGCHAIN_API_KEY"] = settings.LANGSMITH_API_KEY
os.environ["LANGCHAIN_PROJECT"] = settings.LANGSMITH_PROJECT
os.environ["LANGCHAIN_ENDPOINT"] = settings.LANGSMITH_ENDPOINT
