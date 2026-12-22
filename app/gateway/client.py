"""
LLM Gateway built on Cloudflare AI Gateway (Stage 5), with Stage 8's model chains.

Every agent LLM call (planner + responder) goes through Cloudflare, which forwards it to a provider:

    app  ->  https://gateway.ai.cloudflare.com/v1/{account}/{gateway}/groq        ->  Groq
    app  ->  https://gateway.ai.cloudflare.com/v1/{account}/{gateway}/openrouter  ->  OpenRouter

Cloudflare sits in the middle and adds:
  - Cache:    identical requests are answered from Cloudflare's cache (header cf-aig-cache-ttl).
              Response header cf-aig-cache-status tells us HIT or MISS.
              Note: the cache is written a few seconds after the first answer, so an
              immediate repeat can still be a MISS.
  - Retry:    Cloudflare retries a failed request on the same model
              (headers cf-aig-max-attempts / cf-aig-retry-delay / cf-aig-backoff).
  - Logs:     every request (tokens, latency, cache status, errors) appears in the
              Cloudflare dashboard under AI > AI Gateway > your gateway > Logs.

Stage 8: each node calls a CHAIN of models in order; when one fails, the next one is tried.
  planner     Groq gpt-oss-120b -> Groq gpt-oss-20b -> Nemotron   (short prompts: Groq counts tokens)
  responder   Nemotron                                           (long prompts: OpenRouter counts requests)
Before Stage 8 both nodes ran on Groq only, and Groq's free 8,000 tokens/minute was the bottleneck:
one question (~5-7k tokens) nearly used up a minute on its own.

When every model in a chain is rate-limited, overloaded or times out, complete() raises
LLMBusyError and the API asks the user to try again in a minute instead of showing an error.

The gateway speaks each provider's OpenAI-compatible API, so we use the standard `openai` SDK
pointed at the gateway URL. Not routed through here: the guardrails (rails.py) still call
Groq directly, same as the course.
"""
import json
from dataclasses import dataclass
from typing import NamedTuple, Sequence

import logfire
from openai import APIStatusError, APITimeoutError, OpenAI

from app.config import settings


def _check_settings() -> None:
    missing = [name for name in ("CF_ACCOUNT_ID", "CF_GATEWAY_ID", "CF_AIG_TOKEN", "GROQ_API_KEY", "OPENROUTER_API_KEY")
               if not getattr(settings, name)]
    if missing:
        raise RuntimeError(
            f"LLM gateway is not configured: set {', '.join(missing)} in .env "
            "(Cloudflare dashboard > AI > AI Gateway > your gateway; OpenRouter: openrouter.ai > Keys)."
        )


_check_settings()

_GATEWAY = f"https://gateway.ai.cloudflare.com/v1/{settings.CF_ACCOUNT_ID}/{settings.CF_GATEWAY_ID}"

# Sent with every request: gateway auth + Cloudflare cache and retry settings.
GATEWAY_HEADERS = {
    "cf-aig-authorization": f"Bearer {settings.CF_AIG_TOKEN}",
    "cf-aig-cache-ttl": str(settings.GATEWAY_CACHE_TTL),
    "cf-aig-max-attempts": str(settings.GATEWAY_MAX_ATTEMPTS),
    "cf-aig-retry-delay": str(settings.GATEWAY_RETRY_DELAY_MS),
    "cf-aig-backoff": "exponential",
}


def _client(provider: str, api_key: str) -> OpenAI:
    # max_retries=0: retries are Cloudflare's job, so the SDK must not retry on top of it.
    # timeout: a stuck provider must hand over to the next model, not hang the request for 10 minutes.
    return OpenAI(api_key=api_key, base_url=f"{_GATEWAY}/{provider}", max_retries=0,
                  timeout=90, default_headers=GATEWAY_HEADERS)


class LLMTarget(NamedTuple):
    name: str                  # shown in logs and in the UI's reasoning steps
    provider: str              # "groq" or "openrouter"
    client: OpenAI
    model: str
    extra_body: dict | None    # provider-specific request fields


GROQ_PRIMARY = LLMTarget("groq", "groq", _client("groq", settings.GROQ_API_KEY),
                         settings.GATEWAY_PRIMARY_MODEL, None)
# The fallback can use a second Groq key so it has its own rate limits.
GROQ_FALLBACK = LLMTarget("groq-fallback", "groq",
                          _client("groq", settings.GROQ_FALLBACK_API_KEY or settings.GROQ_API_KEY),
                          settings.GATEWAY_FALLBACK_MODEL, None)
NEMOTRON = LLMTarget("nemotron", "openrouter", _client("openrouter", settings.OPENROUTER_API_KEY),
                     settings.NEMOTRON_MODEL,
                     # Without this, Nemotron reasons before it answers: slower, and the reasoning
                     # can use up the reply.
                     {"reasoning": {"enabled": False}})

PLANNER_CHAIN: tuple[LLMTarget, ...] = (GROQ_PRIMARY, GROQ_FALLBACK, NEMOTRON)
RESPONDER_CHAIN: tuple[LLMTarget, ...] = (NEMOTRON,)


class LLMBusyError(RuntimeError):
    """Every model in the chain is rate-limited or overloaded right now (not a bug: retry in a minute)."""


def _is_busy(error: Exception) -> bool:
    """429 (rate limit), 503 (overloaded) or a timeout: the model is full, not broken."""
    if isinstance(error, APITimeoutError):
        return True
    if isinstance(error, APIStatusError) and error.status_code in (429, 503):
        return True
    text = str(error).lower()
    return "rate limit" in text or "rate-limit" in text


def clean_text(text: str | None) -> str:
    """Remove NUL characters (\\x00) from model output.

    gpt-oss-120b sometimes ends a reply with one. Postgres cannot store \\x00 in text/JSONB, so
    saving the conversation checkpoint failed and the user got no answer.
    """
    return (text or "").replace("\x00", "")


@dataclass
class GatewayResponse:
    content: str
    cache_hit: bool       # True if Cloudflare answered from its cache (no LLM call made)
    model: str            # the model that actually answered
    used_fallback: bool   # True if the first model of the chain did not answer
    provider: str = ""    # "groq" or "openrouter"


def _call(target: LLMTarget, prompt: str, temperature: float, feature: str, skip_cache: bool = False):
    """One request through the gateway. Returns (content, cache_hit, model_that_answered)."""
    headers = {"cf-aig-metadata": json.dumps({"feature": feature})}   # tags the call in the gateway logs
    if skip_cache:
        headers["cf-aig-skip-cache"] = "true"
    # with_raw_response gives us the HTTP headers (cache status) as well as the parsed body.
    raw = target.client.chat.completions.with_raw_response.create(
        model=target.model,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
        extra_headers=headers,
        extra_body=target.extra_body,
    )
    response = raw.parse()
    return (
        clean_text(response.choices[0].message.content),
        raw.headers.get("cf-aig-cache-status", "").upper() == "HIT",
        response.model or target.model,
    )


def complete(prompt: str, temperature: float = 0, feature: str = "rag",
             chain: Sequence[LLMTarget] = PLANNER_CHAIN) -> GatewayResponse:
    """
    Send one user prompt through Cloudflare AI Gateway, trying the models of `chain` in order,
    and return the first answer plus routing details.
    feature: which part of the app is calling ("planner", "responder"), for the logs.
    Raises LLMBusyError when every model was rate-limited, overloaded or timed out.
    """
    errors: list[Exception] = []

    for i, target in enumerate(chain):
        try:
            content, cache_hit, answered_by = _call(target, prompt, temperature, feature)

            # gpt-oss models occasionally spend their whole output on hidden reasoning and
            # return no text, and Cloudflare caches that empty answer like any other.
            # Don't serve a cached empty answer: ask the model again, bypassing the cache.
            if not content.strip() and cache_hit:
                logfire.warning(f"⚠️ Gateway | cached empty answer for {target.model}; retrying without cache.")
                content, cache_hit, answered_by = _call(target, prompt, temperature, feature, skip_cache=True)
        except Exception as e:
            # HTTP errors (429, 5xx, 404 bad model...), connection errors and timeouts.
            logfire.warning(f"↪️ Gateway | {target.name} ({target.model}) failed | feature={feature} | "
                            f"{type(e).__name__}: {str(e)[:160]}")
            errors.append(e)
            continue

        # Still empty: treat it as a failure and try the next model (raises below if none is left).
        if not content.strip():
            logfire.warning(f"⚠️ Gateway | {target.name} ({target.model}) returned an empty answer.")
            errors.append(RuntimeError(f"{target.model} returned an empty answer"))
            continue

        result = GatewayResponse(
            content=content,
            cache_hit=cache_hit,
            model=answered_by,
            used_fallback=i > 0,
            provider=target.provider,
        )
        logfire.info(
            f"🛣️ Gateway | feature={feature} provider={result.provider} model={result.model} "
            f"cache_hit={result.cache_hit} fallback={result.used_fallback}"
        )
        return result

    if errors and all(_is_busy(e) for e in errors):
        raise LLMBusyError(f"every model is busy ({feature})") from errors[-1]
    raise RuntimeError(f"All gateway targets failed ({feature}). Last error: {errors[-1] if errors else None}") \
        from (errors[-1] if errors else None)
