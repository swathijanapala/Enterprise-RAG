import app.services.health.connection_checker as cc
from app.services.health.connection_checker import ConnectionResult, required_ok
from tests.conftest import AUTH


def test_required_ok_ignores_optional_failures():
    results = {"a": ConnectionResult("a", True), "b": ConnectionResult("b", False, required=False)}
    assert required_ok(results)


def test_required_ok_fails_on_required_failure():
    assert not required_ok({"a": ConnectionResult("a", False)})


def test_ready_is_503_when_a_required_service_is_down(client, monkeypatch):
    monkeypatch.setattr(cc, "_cache", None)
    monkeypatch.setattr(cc, "_CHECKERS", [lambda: ConnectionResult("qdrant", False, "down")])
    r = client.get("/ready", headers=AUTH)
    assert r.status_code == 503 and r.json()["status"] == "not_ready"


def test_ready_is_200_when_required_services_are_up(client, monkeypatch):
    monkeypatch.setattr(cc, "_cache", None)
    monkeypatch.setattr(cc, "_CHECKERS", [lambda: ConnectionResult("qdrant", True)])
    assert client.get("/ready", headers=AUTH).status_code == 200


def test_results_are_cached_so_probes_do_not_hammer_services(monkeypatch):
    calls = []
    monkeypatch.setattr(cc, "_cache", None)
    monkeypatch.setattr(cc, "_CHECKERS", [lambda: calls.append(1) or ConnectionResult("x", True)])
    cc.check_all_connections()
    cc.check_all_connections()
    assert len(calls) == 1
