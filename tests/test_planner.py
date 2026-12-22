"""Planner: limited history in its prompt, and labels read the same way whichever model answers."""
from app.agents.nodes import planner
from app.gateway import GatewayResponse


def _run(monkeypatch, messages, reply_text="CONVERSATIONAL", fallback=False):
    calls = []

    def fake_complete(prompt, **kwargs):
        calls.append((prompt, kwargs))
        return GatewayResponse(content=reply_text, cache_hit=False, model="nemotron",
                               used_fallback=fallback, provider="openrouter")

    monkeypatch.setattr(planner, "complete", fake_complete)
    out = planner.planner_node({"messages": messages, "plan": [], "documents": [], "current_query": ""})
    return out, calls[0]


def test_planner_sees_only_the_last_six_messages_each_cut_short(monkeypatch):
    messages = []
    for i in range(10):
        messages.append({"role": "user", "content": f"question {i}"})
        messages.append({"role": "assistant", "content": f"answer {i} " + "x" * 2000})
    messages.append({"role": "user", "content": "latest question"})

    _, (prompt, kwargs) = _run(monkeypatch, messages)

    assert "question 6" not in prompt and "answer 6" not in prompt       # older than the last 6 messages
    assert "question 7" in prompt and "answer 9" in prompt and "latest question" in prompt
    assert "x" * 501 not in prompt                                     # each message cut to 500 characters
    assert kwargs["chain"] == planner.PLANNER_CHAIN


def test_small_variations_of_a_label_still_count(monkeypatch):
    cases = {
        "OFF_TOPIC.": "OFF_TOPIC",
        '"Conversational"': "CONVERSATIONAL",
        "off-topic": "OFF_TOPIC",
        "**OFF_TOPIC**": "OFF_TOPIC",
        "OFF_TOPIC\nThe user asks about cooking.": "OFF_TOPIC",
    }
    for text, expected in cases.items():
        out, _ = _run(monkeypatch, [{"role": "user", "content": "x"}], reply_text=text)
        assert out["current_query"] == expected, text


def test_a_search_query_is_kept_as_it_is(monkeypatch):
    out, _ = _run(monkeypatch, [{"role": "user", "content": "how does hpa scale"}],
                  reply_text="HPA scaling behaviour with kubectl autoscale")
    assert out["current_query"] == "HPA scaling behaviour with kubectl autoscale"


def test_planner_fallback_is_shown_in_the_plan(monkeypatch):
    out, _ = _run(monkeypatch, [{"role": "user", "content": "hi"}], fallback=True)
    assert "Planner fallback: nemotron" in out["plan"]
