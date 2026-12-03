"""Gateway routing logic (Stage 5), with the network call replaced by a fake."""
import httpx
import pytest
from openai import APIConnectionError

import app.gateway.client as gw


def _fake_calls(monkeypatch, replies: list):
    """Each call to _call returns (or raises) the next item: (content, cache_hit, model)."""
    calls = []

    def fake_call(client, model, prompt, temperature, skip_cache=False):
        calls.append((model, skip_cache))
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(gw, "_call", fake_call)
    return calls


def test_primary_answer_is_used(monkeypatch):
    _fake_calls(monkeypatch, [("Pod", False, "openai/gpt-oss-120b")])
    r = gw.complete("q")
    assert r.content == "Pod" and not r.used_fallback


def test_primary_failure_falls_back(monkeypatch):
    err = APIConnectionError(request=httpx.Request("POST", "https://gateway.example"))   # e.g. network down
    _fake_calls(monkeypatch, [err, ("Pod", False, "openai/gpt-oss-20b")])
    r = gw.complete("q")
    assert r.used_fallback and r.model == "openai/gpt-oss-20b"


def test_cached_empty_answer_is_retried_without_cache(monkeypatch):
    calls = _fake_calls(monkeypatch, [("", True, "m"), ("Pod", False, "m")])
    r = gw.complete("q")
    assert r.content == "Pod" and calls[1][1] is True   # second call skipped the cache


def test_all_targets_empty_raises(monkeypatch):
    _fake_calls(monkeypatch, [("", False, "m"), ("", False, "m")])
    with pytest.raises(RuntimeError):
        gw.complete("q")
