import io
import urllib.error
import urllib.request

import pytest

import datadigger
from datadigger import preflight
from datadigger.providers import ServerError
from test_datadigger import FakeAgent, FakeClient, q

LLM_HEALTH = "http://llm.mock:8000/health"
SYSTEM_ONE_HEALTH = "http://system-one.mock:8000/health"


@pytest.fixture(autouse=True)
def provider_settings(monkeypatch):
    settings = {
        "LLM_PROVIDER_URL": "http://llm.mock:8000",
        "LLM_MODEL": "mock-llm",
        "LLM_API_KEY": "llm-key",
        "SYSTEM_ONE_PROVIDER_URL": "http://system-one.mock:8000",
        "SYSTEM_ONE_MODEL": "mock-system-one",
        "SYSTEM_ONE_API_KEY": "system-one-key",
    }
    for name, value in settings.items():
        monkeypatch.setenv(name, value)


class HealthReply(io.BytesIO):
    """An io.BytesIO with the one attribute a real response adds: status."""

    status = 200


def health(monkeypatch, answers):
    """Fake urlopen: the health URL gets a reply (bytes or exception). Records calls."""
    sent = []

    def urlopen(url, timeout):
        sent.append((url, timeout))
        answer = answers[url] if isinstance(answers, dict) else answers
        if isinstance(answer, Exception):
            raise answer
        return HealthReply(answer if isinstance(answer, bytes) else b'{"status":"ok"}')

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    return sent


def test_check_probes_each_provider_with_a_short_timeout(monkeypatch):
    sent = health(monkeypatch, {
        LLM_HEALTH: b'{"status":"ok"}',
        SYSTEM_ONE_HEALTH: b'{"status":"ok"}',
    })
    assert len(preflight.check()) == 2
    assert [url for url, _ in sent] == [LLM_HEALTH, SYSTEM_ONE_HEALTH]
    assert all(timeout == preflight.HEALTH_TIMEOUT for _, timeout in sent)


def test_a_dead_provider_is_named(monkeypatch):
    health(monkeypatch, urllib.error.URLError("timed out"))
    with pytest.raises(ServerError, match="preflight failed") as excinfo:
        preflight.check()
    assert LLM_HEALTH in str(excinfo.value)
    assert SYSTEM_ONE_HEALTH in str(excinfo.value)


def test_the_provider_answers_are_reported(monkeypatch):
    health(monkeypatch, {
        LLM_HEALTH: b'{"status":"ok"}',
        SYSTEM_ONE_HEALTH: b'{"status":"ok"}',
    })
    lines = preflight.check()
    assert any("LLM" in line for line in lines)
    assert any("System One" in line for line in lines)


def test_a_missing_health_route_still_counts_as_up(monkeypatch):
    """404 means no /health route, not a dead host; only transport failures fail."""
    health(monkeypatch, {
        LLM_HEALTH: urllib.error.HTTPError("u", 404, "x", {}, io.BytesIO(b"")),
        SYSTEM_ONE_HEALTH: urllib.error.HTTPError("u", 404, "x", {}, io.BytesIO(b"")),
    })
    assert len(preflight.check()) == 2


def test_preflight_flag_stops_before_any_work(monkeypatch, tmp_path):
    def dead():
        raise ServerError(f"preflight failed, model providers unreachable:\n  LLM: {LLM_HEALTH}")

    monkeypatch.setattr(datadigger.preflight, "check", dead)
    src = tmp_path / "in.txt"
    src.write_text("bill me\n")
    out = tmp_path / "run"
    with pytest.raises(SystemExit):
        datadigger.main(["run", str(src), "--out", str(out), "--preflight"],
                        FakeClient([q("a")]), FakeAgent())
    assert not out.exists()  # failed before touching the filesystem or the providers


def test_preflight_flag_runs_on_when_all_up(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(datadigger.preflight, "check", lambda: calls.append("up") or [])
    src = tmp_path / "in.txt"
    src.write_text("bill me\n")
    out = tmp_path / "run"
    datadigger.main(["run", str(src), "--out", str(out), "--preflight"],
                    FakeClient([q("a")]), FakeAgent())
    assert calls == ["up"] and (out / "2_results.jsonl").exists()


def test_without_the_flag_no_health_check_happens(monkeypatch, tmp_path):
    monkeypatch.setattr(datadigger.preflight, "check",
                        lambda: pytest.fail("preflight must not run without the flag"))
    src = tmp_path / "in.txt"
    src.write_text("bill me\n")
    out = tmp_path / "run"
    datadigger.main(["run", str(src), "--out", str(out)], FakeClient([q("a")]), FakeAgent())
    assert (out / "2_results.jsonl").exists()
