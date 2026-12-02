"""
LLM Gateway (Stage 5) built on Cloudflare AI Gateway.

Every agent LLM call (planner + responder) goes through Cloudflare instead of straight to Groq:

    app  ->  https://gateway.ai.cloudflare.com/v1/{account}/{gateway}/groq  ->  Groq

Cloudflare sits in the middle and adds:
  - Cache:    identical requests are answered from Cloudflare's cache (header cf-aig-cache-ttl).
              Response header cf-aig-cache-status tells us HIT or MISS.
              Note: the cache is written a few seconds after the first answer, so an
              immediate repeat can still be a MISS.
  - Retry:    Cloudflare retries a failed request on the same model
              (headers cf-aig-max-attempts / cf-aig-retry-delay / cf-aig-backoff).
  - Logs:     every request (tokens, latency, cache status, errors) appears in the
              Cloudflare dashboard under AI > AI Gateway > your gateway > Logs.

Fallback (primary -> fallback model) is done here in Python: if the primary model still
fails after Cloudflare's retries, we send the same request to the fallback model, also
through the gateway. (Cloudflare's own fallback feature needs the deprecated Universal
endpoint or a dashboard-configured dynamic route, so code is the simplest clear option.)

The gateway speaks Groq's OpenAI-compatible API, so we use the standard `openai` SDK
pointed at the gateway URL. Not routed through here: the guardrails (rails.py) still call
Groq directly, same as the course.
"""
from dataclasses import dataclass

import logfire
from openai import APIError, OpenAI

from app.config import settings

GATEWAY_URL = (
    f"https://gateway.ai.cloudflare.com/v1/"
    f"{settings.CF_ACCOUNT_ID}/{settings.CF_GATEWAY_ID}/groq"
)

# Sent with every request: gateway auth + Cloudflare cache and retry settings.
GATEWAY_HEADERS = {
    "cf-aig-authorization": f"Bearer {settings.CF_AIG_TOKEN}",
    "cf-aig-cache-ttl": str(settings.GATEWAY_CACHE_TTL),
    "cf-aig-max-attempts": str(settings.GATEWAY_MAX_ATTEMPTS),
    "cf-aig-retry-delay": str(settings.GATEWAY_RETRY_DELAY_MS),
    "cf-aig-backoff": "exponential",
}


def _client(groq_key: str) -> OpenAI:
    # max_retries=0: retries are Cloudflare's job, so the SDK must not retry on top of it.
    return OpenAI(api_key=groq_key, base_url=GATEWAY_URL, max_retries=0, default_headers=GATEWAY_HEADERS)


# Tried in order. The fallback can use a second Groq key so it has its own rate limits.
TARGETS = [
    ("primary", _client(settings.GROQ_API_KEY)),
    ("fallback", _client(settings.GROQ_FALLBACK_API_KEY or settings.GROQ_API_KEY)),
]


@dataclass
class GatewayResponse:
    content: str
    cache_hit: bool       # True if Cloudflare answered from its cache (no LLM call made)
    model: str            # the model that actually answered
    used_fallback: bool   # True if the primary failed and the fallback model answered


def _model_for(target: str) -> str:
    # Read at call time so tests can change the model names in settings.
    return settings.GATEWAY_PRIMARY_MODEL if target == "primary" else settings.GATEWAY_FALLBACK_MODEL


def _call(client: OpenAI, model: str, prompt: str, temperature: float, skip_cache: bool = False):
    """One request through the gateway. Returns (content, cache_hit, model_that_answered)."""
    # with_raw_response gives us the HTTP headers (cache status) as well as the parsed body.
    raw = client.chat.completions.with_raw_response.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
        extra_headers={"cf-aig-skip-cache": "true"} if skip_cache else None,
    )
    response = raw.parse()
    return (
        response.choices[0].message.content or "",
        raw.headers.get("cf-aig-cache-status", "").upper() == "HIT",
        response.model or model,
    )


def complete(prompt: str, temperature: float = 0, feature: str = "rag") -> GatewayResponse:
    """
    Send one user prompt through Cloudflare AI Gateway and return the answer plus routing details.
    feature: which part of the app is calling ("planner", "responder"), for the logs.
    """
    last_error: Exception | None = None

    for i, (target, client) in enumerate(TARGETS):
        model = _model_for(target)
        try:
            content, cache_hit, answered_by = _call(client, model, prompt, temperature)

            # gpt-oss models occasionally spend their whole output on hidden reasoning and
            # return no text, and Cloudflare caches that empty answer like any other.
            # Don't serve a cached empty answer: ask the model again, bypassing the cache.
            if not content.strip() and cache_hit:
                logfire.warning(f"⚠️ Gateway | cached empty answer for {model}; retrying without cache.")
                content, cache_hit, answered_by = _call(client, model, prompt, temperature, skip_cache=True)
        except APIError as e:
            # Covers HTTP errors (429, 5xx, 404 bad model...) and connection errors / timeouts.
            logfire.warning(f"⚠️ Gateway | {target} model {model} failed: {e}")
            last_error = e
            continue

        # Still empty: treat it as a failure and try the next model (raises below if none is left).
        if not content.strip():
            logfire.warning(f"⚠️ Gateway | {target} model {model} returned an empty answer.")
            last_error = RuntimeError(f"{model} returned an empty answer")
            continue

        result = GatewayResponse(
            content=content,
            cache_hit=cache_hit,
            model=answered_by,
            used_fallback=i > 0,
        )
        logfire.info(
            f"🛣️ Gateway | feature={feature} model={result.model} "
            f"cache_hit={result.cache_hit} fallback={result.used_fallback}"
        )
        return result

    raise RuntimeError(f"All gateway targets failed. Last error: {last_error}") from last_error
