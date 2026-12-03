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
    QDRANT_COLLECTION = "enterprise_rag"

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
    # Per-client (IP) limits on /query. They protect the free Groq budget
    # (8,000 tokens/min and 200,000 tokens/day per model; one question uses ~5-7k tokens).
    RATE_LIMIT_PER_MINUTE = int(os.getenv("RATE_LIMIT_PER_MINUTE", "10"))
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
