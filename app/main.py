# ============================================================
# CRITICAL: logfire MUST be configured before ALL other imports
# so that spans from all modules are captured from the start.
# ============================================================
import logfire
import os
from dotenv import load_dotenv

load_dotenv()
# "if-token-present": send traces only when a token exists. Without one (e.g. in a container
# with no LOGFIRE_TOKEN) the app still starts and just logs to the console.
logfire.configure(token=os.getenv("LOGFIRE_TOKEN"), send_to_logfire="if-token-present")

# Now safe to import app modules - logfire is already active
import secrets
import uuid
from typing import Optional

from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from app.config import settings
from app.agents.graph import rag_agent, refresh_memory_pool
from app.gateway import LLMBusyError
from app.guardrails import initialize_rails, guard
from app.health import ready_router, router as health_router
from app.logging import set_request_id
from app.services.health.connection_checker import check_all_connections, log_connection_summary, required_ok

# ── API key ────────────────────────────────────────────────────────────────────
# Refuse to start without one, so a deployment can never be open to everyone by accident.
if not settings.RAG_API_KEY:
    raise RuntimeError(
        "RAG_API_KEY is not set. Add a long random value to .env (generate one with: "
        "python -c \"import secrets; print(secrets.token_urlsafe(32))\") and send it from "
        "clients as 'Authorization: Bearer <key>'."
    )

_bearer = HTTPBearer(auto_error=False)


def verify_api_key(credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer)) -> None:
    """Require 'Authorization: Bearer <RAG_API_KEY>'. compare_digest takes the same time for any
    wrong key, so an attacker can't guess the key character by character from response times."""
    if credentials is None or not secrets.compare_digest(
        credentials.credentials.encode(), settings.RAG_API_KEY.encode()
    ):
        logfire.warning("🔒 Rejected request: missing or invalid API key.")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key",
            headers={"WWW-Authenticate": "Bearer"},
        )


# ── Rate limiting (per client IP) ──────────────────────────────────────────────
# Counters live in Upstash Redis when configured: shared by all containers behind a load
# balancer and kept across restarts. Otherwise they are in memory (per container).
def _make_limiter() -> Limiter:
    if settings.redis_url:
        try:
            import redis
            from redis.backoff import ExponentialBackoff
            from redis.retry import Retry

            redis.Redis.from_url(settings.redis_url, socket_connect_timeout=5).ping()   # really reachable?
            logfire.info("🚦 Rate limiting: Upstash Redis (shared counters).")
            # Upstash closes idle connections, and redis-py does not retry by default, so one closed
            # connection became an HTTP 500. Now: PING a connection idle for 30+ s before using it,
            # retry a failed command on a fresh connection, and count in memory if Redis is really down.
            options = {"health_check_interval": 30, "retry": Retry(ExponentialBackoff(), 2)}
            return Limiter(key_func=get_remote_address, storage_uri=settings.redis_url,
                           storage_options=options, in_memory_fallback_enabled=True)
        except Exception as e:
            logfire.warning(f"⚠️ Redis unavailable ({e}); rate limiting falls back to in-memory counters.")
    else:
        logfire.info("🚦 Rate limiting: in-memory counters (Upstash not configured).")
    return Limiter(key_func=get_remote_address)


limiter = _make_limiter()
QUERY_LIMITS = f"{settings.BURST_LIMIT_PER_MINUTE}/minute;{settings.RATE_LIMIT_PER_DAY}/day"
BUSY_REPLY = "The assistant is busy right now. Please try again in a minute."


# ── App ────────────────────────────────────────────────────────────────────────
app = FastAPI(title="Enterprise Agentic RAG API")
app.state.limiter = limiter


@app.exception_handler(RateLimitExceeded)
def rate_limit_exceeded(request: Request, exc: RateLimitExceeded):
    retry_after = exc.limit.limit.get_expiry()   # length of the window that was exceeded, in seconds
    logfire.warning(f"🚦 Rate limit hit: {exc.detail} | client={get_remote_address(request)}")
    return JSONResponse(
        status_code=429,
        content={"detail": f"Rate limit exceeded ({exc.detail}). Try again later."},
        headers={"Retry-After": str(retry_after)},
    )


@app.middleware("http")
async def request_id_middleware(request: Request, call_next):
    """One id per request (reused from X-Request-ID if the caller sends one), echoed in the response,
    so a user's error report can be matched to the exact log lines."""
    rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
    set_request_id(rid)
    with logfire.span("request {rid}", rid=rid):
        response = await call_next(request)
    response.headers["X-Request-ID"] = rid
    return response


@app.on_event("startup")
def startup_event():
    initialize_rails()
    logfire.info(f"🔒 API key required on /query, /graph and /ready | rate limits per client: {QUERY_LIMITS}")
    results = check_all_connections(use_cache=False)
    log_connection_summary(results)
    if settings.STRICT_STARTUP and not required_ok(results):
        raise RuntimeError("STRICT_STARTUP is on and a required external service is unavailable (see log above).")


app.include_router(health_router)
app.include_router(ready_router(verify_api_key))


class QueryRequest(BaseModel):
    q: str
    thread_id: Optional[str] = "default_user"


@app.get("/")
def home():
    # Open on purpose: uptime checks call it without a key.
    return {"message": "Enterprise LangGraph RAG API is live."}


@app.get("/graph", dependencies=[Depends(verify_api_key)])
def get_graph_image():
    """
    Returns the Mermaid image of the agent's workflow.
    """
    try:
        png_bytes = rag_agent.get_graph().draw_mermaid_png()
        return Response(content=png_bytes, media_type="image/png")
    except Exception as e:
        return {"error": f"Could not generate graph image: {e}"}


@app.post("/query", dependencies=[Depends(verify_api_key)])
@limiter.limit(QUERY_LIMITS)
def query(request: Request, body: QueryRequest):
    """
    Executes the LangGraph RAG flow with memory.
    The API key is checked first (a rejected request doesn't use up the limit), then the rate limit.
    slowapi needs the `request` parameter to find the client's IP.
    """
    q = body.q
    thread_id = body.thread_id

    initial_state = {
        "messages": [{"role": "user", "content": q}],
        "current_query": q,
        "documents": [],
        "plan": ["Start"],
        "status": "Initializing Graph..."
    }

    # Configuration for Memory (Thread ID)
    config = {"configurable": {"thread_id": thread_id}}

    try:
        # Gate 1: guardrails — blocks jailbreaks and handles greetings / capabilities / farewells
        rail_fired, rail_response = guard(q)
        if rail_fired:
            logfire.info(f"🛡️ Request blocked by guardrails | thread={thread_id}")
            return {
                "question": q,
                "answer": rail_response,
                "thought_process": ["Intent: Guardrails Fired", "Retrieval: Skipped"],
                "status": "Blocked by guardrails.",
                "sources": []
            }

        # Gate 2: LangGraph RAG pipeline
        refresh_memory_pool()
        # Run the graph synchronously to preserve Logfire context variables.
        # durability="exit": save the conversation once, when the run ends. The default saves after
        # every step (several database calls per question), and LangGraph's Postgres saver runs one
        # database call at a time for the whole app, so with many users the saves queued up.
        final_output = rag_agent.invoke(initial_state, config=config, durability="exit")

        return {
            "question": q,
            "answer": final_output.get("final_answer"),
            "thought_process": final_output.get("plan"),
            "status": final_output.get("status"),
            "sources": final_output.get("documents", [])
        }
    except LLMBusyError as e:
        # Every model of a call hit its rate limit (Groq and OpenRouter free tiers), or Prompt Guard
        # is still full after waiting. Not a bug: the limits reset within a minute.
        # Status "busy" lets the eval scripts wait and retry.
        logfire.warning(f"⏳ All models busy, asked the user to retry | {e}")
        return {
            "question": q,
            "answer": BUSY_REPLY,
            "thought_process": ["All models are busy (rate limits reached)"],
            "status": "busy",
            "sources": []
        }
    except Exception as e:
        logfire.error(f"❌ Backend Execution Failed: {e}")
        return {
            "question": q,
            "answer": "I apologize, but I encountered an internal error while processing your request. Please try again later.",
            "thought_process": ["Error encountered during execution."],
            "status": "error",
            "sources": []
        }
