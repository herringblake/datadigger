import io
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request

import pytest

from datadigger import kitt
from datadigger.classify import RemoteLaya, classify
from datadigger.llm import ask_llm


def reply(monkeypatch, body):
    """Fake urlopen: records each request, returns or raises `body`."""
    sent = []

    def urlopen(request, timeout):
        sent.append(request)
        if isinstance(body, Exception):
            raise body
        return io.BytesIO(json.dumps(body).encode())

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    return sent


def http_error(code, detail='{"detail":"nope"}'):
    return urllib.error.HTTPError("u", code, "x", {}, io.BytesIO(detail.encode()))


def oversized_error():
    """What KITT's /v1/systemone returns for a state over the physical batch."""
    return http_error(400, '{"error":{"message":"input (9000 tokens) is too large to process"}}')


@pytest.fixture(autouse=True)
def keys(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("KIPP_API_KEY", raising=False)
    (tmp_path / "env").write_text("KIPP_API_KEY=k1\n")


@pytest.fixture(autouse=True)
def no_backoff_sleep(monkeypatch):
    """Retries still happen in tests, they just do not wait."""
    monkeypatch.setattr(kitt, "RETRY_BACKOFF", 0)


def test_ask_llm(monkeypatch):
    content = json.dumps({"questions": [{"id": "a", "type": "noul", "instructions": "?", "options": []}]})
    sent = reply(monkeypatch, {"choices": [{"finish_reason": "stop", "message": {"content": content}}]})
    assert ask_llm("hi").questions[0].id == "a"
    assert sent[0].full_url == "http://kitt:8000/v1/chat/completions"
    assert sent[0].get_header("Authorization") == "Bearer k1"


def test_ask_llm_cut_off(monkeypatch):
    reply(monkeypatch, {"choices": [{"finish_reason": "length", "message": {"content": ""}}]})
    with pytest.raises(RuntimeError, match="length"):
        ask_llm("hi")


def test_remote_laya(monkeypatch):
    sent = reply(monkeypatch, {"answers": {}, "usage": {}})
    RemoteLaya().predict("line", {"q": {}})
    assert sent[0].full_url == "http://kitt:8000/v1/systemone"
    assert sent[0].get_header("Authorization") == "Bearer k1"
    # the KITT router requires the model name on every /v1/systemone request
    assert json.loads(sent[0].data) == {
        "model": "laya-bf16", "state": "line", "questions": {"q": {}}}


def test_missing_key_is_reported(monkeypatch, tmp_path):
    reply(monkeypatch, {"answers": {}, "usage": {}})
    monkeypatch.delenv("KIPP_API_KEY", raising=False)
    (tmp_path / "env").write_text("")
    with pytest.raises(RuntimeError, match="KIPP_API_KEY"):
        RemoteLaya().predict("line", {})


def test_line_too_large_is_marked_oversized(monkeypatch):
    """Laya rejects an oversized state with 400 'too large': a row error, not a dead run."""
    reply(monkeypatch, oversized_error())
    row = next(classify(["x"], {}, RemoteLaya(), 0.8))
    assert row["status"] == "error" and row["oversized"] and "too large" in row["error"]


def test_413_counts_as_oversized(monkeypatch):
    reply(monkeypatch, http_error(413))
    row = next(classify(["x"], {}, RemoteLaya(), 0.8))
    assert row["status"] == "error" and row["oversized"]


def test_server_error_is_a_row_error(monkeypatch):
    reply(monkeypatch, http_error(500))
    row = next(classify(["x"], {}, RemoteLaya(), 0.8))
    assert row["status"] == "error" and not row["oversized"] and "nope" in row["error"]


def test_other_400s_stop_the_run(monkeypatch):
    """A 400 that is not an oversized input is a request-format bug: every line
    would fail the same way, so fail fast instead of marking them all bad."""
    reply(monkeypatch, http_error(400))
    with pytest.raises(RuntimeError):
        list(classify(["x"], {}, RemoteLaya(), 0.8))


@pytest.mark.parametrize("failure", [http_error(401), urllib.error.URLError("down")])
def test_server_failure_stops_the_run(monkeypatch, failure):
    reply(monkeypatch, failure)
    with pytest.raises(RuntimeError):
        list(classify(["x"], {}, RemoteLaya(), 0.8))


def test_transient_outage_is_retried(monkeypatch):
    """A dropped connection is retried; the run continues once the host answers."""
    calls = []

    def flaky(request, timeout):
        calls.append(request)
        if len(calls) == 1:
            raise urllib.error.URLError("connection timed out")
        return io.BytesIO(json.dumps({"answers": {}, "usage": {}}).encode())

    monkeypatch.setattr(urllib.request, "urlopen", flaky)
    assert RemoteLaya().predict("line", {"q": {}}) == {"answers": {}, "usage": {}}
    assert len(calls) == 2


def test_setting_reads_env_then_file_then_default(monkeypatch, tmp_path):
    monkeypatch.setenv("DD_TEST_VAR", "from-env")
    (tmp_path / "env").write_text("DD_TEST_VAR=from-file\nDD_FILE_ONLY=from-file\n")
    assert kitt.setting("DD_TEST_VAR") == "from-env"
    assert kitt.setting("DD_FILE_ONLY") == "from-file"
    assert kitt.setting("DD_ABSENT", "fallback") == "fallback"
    monkeypatch.delenv("DD_TEST_VAR")
    assert kitt.setting("DD_TEST_VAR") == "from-file"
    with pytest.raises(RuntimeError, match="DD_ABSENT"):
        kitt.setting("DD_ABSENT")


def test_env_overrides_reach_the_urls_and_models():
    """KITT_URL / LLM_MODEL / LAYA_MODEL override the constants, end to end.

    Run in a subprocess: the constants are read at import time, and reloading
    the module in-process would hand every other module a fresh ServerError class.
    """
    env = {**os.environ, "KITT_URL": "http://mock:9999/", "LLM_MODEL": "mock-llm",
           "LAYA_MODEL": "mock-laya"}
    out = subprocess.run(
        [sys.executable, "-c",
         "from datadigger import kitt, llm; "
         "print(kitt.LLM_URL); print(kitt.LAYA_URL); print(llm.MODEL); print(kitt.LAYA_MODEL)"],
        env=env, capture_output=True, text=True, check=True, cwd=os.curdir)
    assert out.stdout.split() == ["http://mock:9999/v1/chat/completions",
                                  "http://mock:9999/v1/systemone", "mock-llm", "mock-laya"]
