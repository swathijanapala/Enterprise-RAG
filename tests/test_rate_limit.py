import types

import app.main as main
from tests.conftest import AUTH

BODY = {"q": "hello", "thread_id": "t"}


def test_limit_is_enforced_with_retry_after(client):
    codes = [client.post("/query", json=BODY, headers=AUTH).status_code for _ in range(6)]   # limit: 5/minute
    assert codes == [200] * 5 + [429]
    r = client.post("/query", json=BODY, headers=AUTH)
    assert r.status_code == 429 and r.headers["Retry-After"] == "60"


def test_rejected_requests_do_not_use_up_the_limit(client):
    for _ in range(10):
        assert client.post("/query", json=BODY).status_code == 401   # no key: rejected before the limiter
    assert client.post("/query", json=BODY, headers=AUTH).status_code == 200


def test_redis_limiter_reconnects_and_falls_back_to_memory(monkeypatch):
    """Upstash closes idle connections: retry on a fresh one, PING idle ones, count in memory if Redis is down."""
    import redis
    from app.config import settings

    monkeypatch.setattr(settings, "UPSTASH_REDIS_REST_URL", "https://example.upstash.io")
    monkeypatch.setattr(settings, "UPSTASH_REDIS_REST_TOKEN", "token")
    monkeypatch.setattr(redis.Redis, "from_url", classmethod(lambda cls, *a, **k: types.SimpleNamespace(ping=lambda: True)))
    monkeypatch.setattr(main, "Limiter", lambda **kwargs: kwargs)
    kwargs = main._make_limiter()
    assert kwargs["in_memory_fallback_enabled"] is True
    assert kwargs["storage_options"]["health_check_interval"] == 30
    assert kwargs["storage_options"]["retry"].get_retries() == 2


def test_old_variable_name_still_sets_the_burst_limit():
    from tests.conftest import fresh_settings

    assert fresh_settings(BURST_LIMIT_PER_MINUTE="", RATE_LIMIT_PER_MINUTE="7").BURST_LIMIT_PER_MINUTE == 7
    assert fresh_settings(BURST_LIMIT_PER_MINUTE="", RATE_LIMIT_PER_MINUTE="").BURST_LIMIT_PER_MINUTE == 20
