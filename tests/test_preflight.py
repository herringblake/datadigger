import io
import urllib.error
import urllib.request

import pytest

import datadigger
from datadigger import preflight
from datadigger.kitt import ServerError
from test_datadigger import FakeAgent, FakeClient, q

LLM_HEALTH = "http://kitt:8000/health"
LAYA_HEALTH = "http://10.0.0.181:8001/health"


class HealthReply(io.BytesIO):
    """An io.BytesIO with the one attribute a real response adds: status."""

    status = 200


def health(monkeypatch, answers):
    """Fake urlopen: each health URL gets a reply (bytes or exception). Records calls."""
    sent = []

    def urlopen(url, timeout):
        sent.append((url, timeout))
        answer = answers[url] if isinstance(answers, dict) else answers
        if isinstance(answer, Exception):
            raise answer
        return HealthReply(answer if isinstance(answer, bytes) else b'{"status":"ok"}')

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    return sent


def test_check_probes_both_services_with_a_short_timeout(monkeypatch):
    sent = health(monkeypatch, b'{"status":"ok"}')
    assert len(preflight.check()) == 2
    assert [url for url, _ in sent] == [LLM_HEALTH, LAYA_HEALTH]
    assert all(timeout == preflight.HEALTH_TIMEOUT for _, timeout in sent)


def test_one_dead_service_names_it_and_checks_the_other_too(monkeypatch):
    sent = health(monkeypatch, {LLM_HEALTH: b'{"status":"ok"}',
                                LAYA_HEALTH: urllib.error.URLError("timed out")})
    with pytest.raises(ServerError, match="preflight failed") as excinfo:
        preflight.check()
    assert LAYA_HEALTH in str(excinfo.value) and LLM_HEALTH not in str(excinfo.value)
    assert len(sent) == 2  # one message can name every dead server, so probe both first


def test_every_service_answers_ok(monkeypatch):
    health(monkeypatch, b'{"status":"ok"}')
    lines = preflight.check()
    assert any("LLM" in line for line in lines) and any("Laya" in line for line in lines)


def test_a_missing_health_route_still_counts_as_up(monkeypatch):
    """404 means no /health route, not a dead host; only transport failures fail."""
    health(monkeypatch, urllib.error.HTTPError("u", 404, "x", {}, io.BytesIO(b"")))
    assert len(preflight.check()) == 2


def test_preflight_flag_stops_before_any_work(monkeypatch, tmp_path):
    def dead():
        raise ServerError(f"preflight failed, model server unreachable:\n  Laya: {LAYA_HEALTH}")

    monkeypatch.setattr(datadigger.preflight, "check", dead)
    src = tmp_path / "in.txt"
    src.write_text("bill me\n")
    out = tmp_path / "run"
    with pytest.raises(SystemExit):
        datadigger.main(["run", str(src), "--out", str(out), "--preflight"],
                        FakeClient([q("a")]), FakeAgent())
    assert not out.exists()  # failed before touching the filesystem or the servers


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