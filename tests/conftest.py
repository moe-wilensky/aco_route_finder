"""Keep the suite network-free: data acquisition is automatic, so geodata uses an offline session
unless a test passes its own. Subprocesses (the browser test's server) inherit the variable."""
import pytest


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("TRAIL_PLANNER_OFFLINE", "1")
