import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class Settings:
    # --- GEMINI EMBEDDINGS ---
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

    # --- EMBEDDING MODEL (pinned) ---
    # Ingestion and queries MUST use the same model, so there is no automatic fallback.
    #   "gemini" -> gemini-embedding-2-preview, 3072-dim
    #   "local"  -> sentence-transformers all-mpnet-base-v2, 768-dim
    # If you change this, re-run ingestion with --wipe.
    # "local" is the default because it runs on this machine: no API key, quota or outage
    # can break retrieval at query time.
    EMBEDDING_MODEL = "local"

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

    # --- OBSERVABILITY ---
    LANGSMITH_TRACING = os.getenv("LANGSMITH_TRACING", "true")
    LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY", "")
    LANGSMITH_PROJECT = os.getenv("LANGSMITH_PROJECT", "rag_scale_test")
    LANGSMITH_ENDPOINT = os.getenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")


settings = Settings()

# Apply LangChain environment variables for automatic tracing
os.environ["LANGCHAIN_TRACING_V2"] = settings.LANGSMITH_TRACING
os.environ["LANGCHAIN_API_KEY"] = settings.LANGSMITH_API_KEY
os.environ["LANGCHAIN_PROJECT"] = settings.LANGSMITH_PROJECT
os.environ["LANGCHAIN_ENDPOINT"] = settings.LANGSMITH_ENDPOINT
