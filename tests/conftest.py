"""Test setup: dummy settings so no test touches a real service, even when a real .env exists.

The variables are set BEFORE any app code is imported. python-dotenv never overrides a variable
that already exists in the environment (not even an empty one), so your real .env can't leak in.
"""
import os

os.environ.update({
    "RAG_API_KEY": "test-key",
    "GROQ_API_KEY": "test-groq",
    "GROQ_FALLBACK_API_KEY": "",
    "OPENROUTER_API_KEY": "test-openrouter",
    "CF_ACCOUNT_ID": "0" * 32,
    "CF_GATEWAY_ID": "test-gateway",
    "CF_AIG_TOKEN": "test-token",
    "EMBEDDING_MODEL": "jina",          # nothing is called unless a test embeds something
    "JINA_API_KEY": "test-jina",
    "POSTGRES_URI": "",                 # in-memory conversation memory
    "UPSTASH_REDIS_REST_URL": "",       # in-memory rate limiting
    "UPSTASH_REDIS_REST_TOKEN": "",
    "QDRANT_CLUSTER_ENDPOINT": "http://localhost:1",
    "QDRANT_API_KEY": "test-qdrant",
    "RETRIEVAL_MODE": "dense",
    "QDRANT_COLLECTION": "",
    "LANGSMITH_TRACING": "false",
    "LANGSMITH_API_KEY": "",
    "LOGFIRE_TOKEN": "",
    "BURST_LIMIT_PER_MINUTE": "5",
    "RATE_LIMIT_PER_MINUTE": "",
    "RATE_LIMIT_PER_DAY": "1000",
    "STRICT_STARTUP": "false",
})

import pytest
from fastapi.testclient import TestClient

AUTH = {"Authorization": "Bearer test-key"}


class FakeAgent:
    """Stands in for the LangGraph agent so /query tests never call an LLM."""

    def invoke(self, state, config=None, **kwargs):
        return {"final_answer": "fake answer", "plan": ["Intent: Technical"],
                "status": "Response generated.", "documents": ["doc1"]}


@pytest.fixture()
def client(monkeypatch):
    import app.main as main

    monkeypatch.setattr(main, "rag_agent", FakeAgent())
    monkeypatch.setattr(main, "guard", lambda q: (False, None))   # guardrails off unless a test turns them on
    main.limiter.reset()                                           # every test starts with fresh rate-limit counters
    return TestClient(main.app)                                    # no `with`: startup (NeMo, health checks) doesn't run


def fresh_settings(**env):
    """A NEW Settings class built from config.py with these environment variables. The app's own
    `settings` object is left alone (reloading app.config would leave other modules holding a stale one)."""
    import importlib.util
    import os
    from unittest import mock

    path = os.path.join(os.path.dirname(__file__), "..", "app", "config.py")
    with mock.patch.dict(os.environ, env):
        spec = importlib.util.spec_from_file_location("config_copy", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module.Settings
