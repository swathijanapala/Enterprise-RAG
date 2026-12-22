"""Responder: Nemotron answers, and a chunk too big for the context limit doesn't drop the smaller ones after it."""
from app.agents.nodes import responder
from app.gateway import GatewayResponse


def _fake(monkeypatch, prompts, **reply):
    def fake_complete(prompt, **kwargs):
        prompts.append((prompt, kwargs))
        return GatewayResponse(**{"content": "answer", "cache_hit": False, "model": "nemotron",
                                  "used_fallback": False, "provider": "openrouter", **reply})
    monkeypatch.setattr(responder, "complete", fake_complete)


def test_oversized_chunk_is_skipped_and_later_chunks_are_kept(monkeypatch):
    prompts = []
    _fake(monkeypatch, prompts)
    responder.generate_node({
        "messages": [{"role": "user", "content": "HPA vs VPA?"}],
        "current_query": "HPA vs VPA",
        "documents": ["B" * 30_000, "SMALL CHUNK ONE", "SMALL CHUNK TWO"],
        "plan": [],
        "status": "",
    })
    prompt, kwargs = prompts[0]
    assert "SMALL CHUNK ONE" in prompt and "SMALL CHUNK TWO" in prompt
    assert "BBBB" not in prompt
    assert kwargs["chain"] == responder.RESPONDER_CHAIN


def test_cache_hit_and_fallback_are_shown_in_the_plan(monkeypatch):
    _fake(monkeypatch, [], cache_hit=True, used_fallback=True, model="openai/gpt-oss-20b")
    out = responder.generate_node({
        "messages": [{"role": "user", "content": "hi"}], "current_query": "CONVERSATIONAL",
        "documents": [], "plan": ["Intent: Conversational/Memory"], "status": "",
    })
    assert "Cache: Hit ⚡" in out["plan"] and "Fallback model: openai/gpt-oss-20b" in out["plan"]
