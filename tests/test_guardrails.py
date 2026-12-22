"""Prompt Guard on Groq's free tier has small per-minute and per-day limits. These tests fake Groq's replies."""
import types

import httpx
import pytest
from groq import RateLimitError

import app.guardrails.rails as rails
from app.gateway import LLMBusyError


def _limited(retry_after: str | None) -> RateLimitError:
    """A 429 like the one Groq sends, with its 'retry-after' header (seconds to wait)."""
    headers = {"retry-after": retry_after} if retry_after else {}
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    return RateLimitError("Rate limit reached", response=httpx.Response(429, headers=headers, request=request), body=None)


@pytest.fixture()
def groq_replies(monkeypatch):
    """Queue Groq's replies (an error, or a score like '0.0012'); waits are recorded instead of slept."""
    replies, waits = [], []

    def create(**kwargs):
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        message = types.SimpleNamespace(content=reply)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)])

    monkeypatch.setattr(rails._groq.chat.completions, "create", create)
    monkeypatch.setattr(rails, "time", types.SimpleNamespace(sleep=waits.append))
    return replies, waits


def test_minute_full_waits_as_long_as_groq_asks_then_checks(groq_replies):
    replies, waits = groq_replies
    replies += [_limited("6"), "0.0012"]
    assert rails.prompt_guard_score("what is hpa") == pytest.approx(0.0012)
    assert waits == [6.0]


def test_still_full_after_waiting_means_busy(groq_replies):
    replies, waits = groq_replies
    replies += [_limited("6"), _limited("6")]
    with pytest.raises(LLMBusyError):
        rails.prompt_guard_score("what is hpa")
    assert waits == [6.0]


def test_no_wait_hint_waits_two_seconds(groq_replies):
    replies, waits = groq_replies
    replies += [_limited(None), "0.0012"]
    assert rails.prompt_guard_score("what is hpa") == pytest.approx(0.0012)
    assert waits == [2]


def test_daily_limit_used_up_skips_the_check(groq_replies):
    replies, waits = groq_replies
    replies += [_limited("864")]          # Groq: wait 14 minutes -> the 100-a-day limit, not the minute
    assert rails.prompt_guard_score("what is hpa") == 0.0
    assert waits == [] and replies == []


def test_other_failures_skip_the_check(groq_replies):
    replies, waits = groq_replies
    replies += [RuntimeError("groq down")]
    assert rails.prompt_guard_score("what is hpa") == 0.0
    assert waits == []
