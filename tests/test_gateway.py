"""Gateway routing (Stages 5 + 8): model chains, fallback, 'busy', cache handling. The network is faked."""
from types import SimpleNamespace

import httpx
import openai
import pytest

import app.gateway as gateway_pkg
import app.gateway.client as gw
from app.services.health import connection_checker as cc

_REQUEST = httpx.Request("POST", "https://gateway.example/chat/completions")


def _rate_limited():
    return openai.RateLimitError("429 Too Many Requests", response=httpx.Response(429, request=_REQUEST), body=None)


def _bad_request():
    return openai.BadRequestError("400 Bad Request", response=httpx.Response(400, request=_REQUEST), body=None)


def _target(name: str) -> gw.LLMTarget:
    return gw.LLMTarget(name, "groq" if name.startswith("groq") else "openrouter", None, f"{name}-model", None)


def _fake_calls(monkeypatch, replies: dict):
    """replies: target name -> list of results for its calls, each (content, cache_hit, model) or an exception."""
    calls = []

    def fake_call(target, prompt, temperature, feature, skip_cache=False):
        calls.append((target.name, skip_cache))
        reply = replies[target.name].pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(gw, "_call", fake_call)
    return calls


GROQ, GROQ_FB, NEMO = _target("groq"), _target("groq-fallback"), _target("nemotron")


def test_first_model_answering_is_not_a_fallback(monkeypatch):
    _fake_calls(monkeypatch, {"groq": [("Pod", False, "openai/gpt-oss-120b")]})
    r = gw.complete("q", chain=(GROQ, GROQ_FB, NEMO))
    assert r.content == "Pod" and not r.used_fallback and r.provider == "groq"


def test_next_model_answers_when_the_first_is_rate_limited(monkeypatch):
    calls = _fake_calls(monkeypatch, {"groq": [_rate_limited()], "groq-fallback": [_rate_limited()],
                                      "nemotron": [("CONVERSATIONAL", False, "nemotron")]})
    r = gw.complete("hi", feature="planner", chain=(GROQ, GROQ_FB, NEMO))
    assert r.content == "CONVERSATIONAL" and r.used_fallback and r.provider == "openrouter"
    assert [c[0] for c in calls] == ["groq", "groq-fallback", "nemotron"]


def test_busy_when_every_model_is_rate_limited_or_times_out(monkeypatch):
    _fake_calls(monkeypatch, {"groq": [openai.APITimeoutError(request=_REQUEST)], "nemotron": [_rate_limited()]})
    with pytest.raises(gw.LLMBusyError):
        gw.complete("hi", chain=(GROQ, NEMO))


def test_a_real_error_is_not_reported_as_busy(monkeypatch):
    _fake_calls(monkeypatch, {"groq": [_rate_limited()], "nemotron": [_bad_request()]})
    with pytest.raises(RuntimeError) as err:
        gw.complete("hi", chain=(GROQ, NEMO))
    assert not isinstance(err.value, gw.LLMBusyError)


def test_cached_empty_answer_is_retried_without_cache(monkeypatch):
    calls = _fake_calls(monkeypatch, {"groq": [("", True, "m"), ("Pod", False, "m")]})
    r = gw.complete("q", chain=(GROQ,))
    assert r.content == "Pod" and calls[1] == ("groq", True)   # second call skipped the cache


def test_an_empty_reply_moves_to_the_next_model(monkeypatch):
    _fake_calls(monkeypatch, {"groq": [("", False, "m")], "nemotron": [("answer", False, "nemotron")]})
    assert gw.complete("q", chain=(GROQ, NEMO)).content == "answer"


def test_all_targets_empty_raises(monkeypatch):
    _fake_calls(monkeypatch, {"groq": [("", False, "m")], "groq-fallback": [("", False, "m")]})
    with pytest.raises(RuntimeError):
        gw.complete("q", chain=(GROQ, GROQ_FB))


def test_nul_characters_are_removed_from_the_reply(monkeypatch):
    # Only the SDK call is faked: the real _call runs, so its clean_text runs too.
    completion = SimpleNamespace(model="m", choices=[SimpleNamespace(message=SimpleNamespace(content="job-wq-2\x00"))])
    raw = SimpleNamespace(headers={}, parse=lambda: completion)
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        with_raw_response=SimpleNamespace(create=lambda **kw: raw))))
    target = gw.LLMTarget("groq", "groq", client, "m", None)
    assert gw.complete("q", chain=(target,)).content == "job-wq-2"
    assert gw.clean_text(None) == "" and gw.clean_text("a\x00b\x00") == "ab"


def test_chains_and_nemotron_settings():
    assert gw.PLANNER_CHAIN == (gw.GROQ_PRIMARY, gw.GROQ_FALLBACK, gw.NEMOTRON)
    assert gw.RESPONDER_CHAIN == (gw.NEMOTRON,)
    assert gw.NEMOTRON.model == "nvidia/nemotron-3.5-super-vl:free" and gw.NEMOTRON.provider == "openrouter"
    assert gw.NEMOTRON.extra_body == {"reasoning": {"enabled": False}}
    assert str(gw.NEMOTRON.client.base_url).rstrip("/").endswith("/test-gateway/openrouter")


def test_health_check_counts_a_busy_model_as_reachable(monkeypatch):
    def busy(*args, **kwargs):
        raise gateway_pkg.LLMBusyError("every model is busy (healthcheck)")
    monkeypatch.setattr(gateway_pkg, "complete", busy)
    result = cc._check_llm_openrouter()
    assert result.healthy and result.required and "rate-limited" in result.message


def test_groq_is_optional_for_readiness(monkeypatch):
    def down(*args, **kwargs):
        raise RuntimeError("groq down")
    monkeypatch.setattr(gateway_pkg, "complete", down)
    result = cc._check_llm_groq()
    assert not result.healthy and not result.required
