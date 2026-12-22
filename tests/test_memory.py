"""Neon's free plan closes every connection after 5 idle minutes, so the pool is checked after a long pause."""
import time

import app.agents.graph as graph


class FakePool:
    def __init__(self):
        self.checks = 0

    def check(self):
        self.checks += 1


def test_pool_is_checked_after_a_long_pause(monkeypatch):
    pool = FakePool()
    monkeypatch.setattr(graph, "_memory_pool", pool)
    monkeypatch.setattr(graph, "_last_question", time.monotonic() - 5 * 60)
    graph.refresh_memory_pool()
    assert pool.checks == 1


def test_pool_is_not_checked_between_close_questions(monkeypatch):
    pool = FakePool()
    monkeypatch.setattr(graph, "_memory_pool", pool)
    monkeypatch.setattr(graph, "_last_question", time.monotonic() - 30)
    graph.refresh_memory_pool()
    graph.refresh_memory_pool()
    assert pool.checks == 0


def test_a_failing_check_does_not_fail_the_question(monkeypatch):
    class BrokenPool:
        def check(self):
            raise RuntimeError("neon unreachable")
    monkeypatch.setattr(graph, "_memory_pool", BrokenPool())
    monkeypatch.setattr(graph, "_last_question", time.monotonic() - 5 * 60)
    graph.refresh_memory_pool()          # logs a warning; the pool's own check still guards each connection


def test_in_memory_memory_has_no_pool_to_check(monkeypatch):
    monkeypatch.setattr(graph, "_memory_pool", None)
    monkeypatch.setattr(graph, "_last_question", time.monotonic() - 5 * 60)
    graph.refresh_memory_pool()
