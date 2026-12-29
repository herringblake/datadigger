import io
import json
import urllib.error
import urllib.request

import pytest

from datadigger import providers
from datadigger.classify import RemoteLaya, classify
from datadigger.llm import ask_llm


@pytest.fixture(autouse=True)
def provider_settings(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    settings = {
        "LLM_PROVIDER_URL": "http://llm.mock:8000/",
        "LLM_MODEL": "mock-llm",
        "LLM_API_KEY": "llm-key",
        "SYSTEM_ONE_PROVIDER_URL": "http://system-one.mock:8000/",
        "SYSTEM_ONE_MODEL": "mock-system-one",
        "SYSTEM_ONE_API_KEY": "system-one-key",
    }
    for name, value in settings.items():
        monkeypatch.setenv(name, value)


@pytest.fixture(autouse=True)
def no_backoff_sleep(monkeypatch):
    """Retries still happen in tests, they just do not wait."""
    monkeypatch.setattr(providers, "RETRY_BACKOFF", 0)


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
    """What a System One endpoint returns for a state over the physical batch."""
    return http_error(400, '{"error":{"message":"input (9000 tokens) is too large to process"}}')


def test_ask_llm_uses_the_llm_provider(monkeypatch):
    content = json.dumps({"questions": [{"id": "a", "type": "noul", "instructions": "?", "options": []}]})
    sent = reply(monkeypatch, {"choices": [{"finish_reason": "stop", "message": {"content": content}}]})
    assert ask_llm("hi").questions[0].id == "a"
    assert sent[0].full_url == "http://llm.mock:8000/v1/chat/completions"
    assert sent[0].get_header("Authorization") == "Bearer llm-key"
    assert json.loads(sent[0].data)["model"] == "mock-llm"


def test_ask_llm_cut_off(monkeypatch):
    reply(monkeypatch, {"choices": [{"finish_reason": "length", "message": {"content": ""}}]})
    with pytest.raises(RuntimeError, match="length"):
        ask_llm("hi")


def test_remote_laya_uses_the_system_one_provider(monkeypatch):
    sent = reply(monkeypatch, {"answers": {}, "usage": {}})
    RemoteLaya().predict("line", {"q": {}})
    assert sent[0].full_url == "http://system-one.mock:8000/v1/systemone"
    assert sent[0].get_header("Authorization") == "Bearer system-one-key"
    assert json.loads(sent[0].data) == {
        "model": "mock-system-one", "state": "line", "questions": {"q": {}}}


def test_missing_key_is_reported(monkeypatch, tmp_path):
    reply(monkeypatch, {"answers": {}, "usage": {}})
    monkeypatch.delenv("SYSTEM_ONE_API_KEY")
    (tmp_path / "env").write_text("")
    with pytest.raises(RuntimeError, match="SYSTEM_ONE_API_KEY"):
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
    assert providers.setting("DD_TEST_VAR") == "from-env"
    assert providers.setting("DD_FILE_ONLY") == "from-file"
    assert providers.setting("DD_ABSENT", "fallback") == "fallback"
    monkeypatch.delenv("DD_TEST_VAR")
    assert providers.setting("DD_TEST_VAR") == "from-file"
    with pytest.raises(RuntimeError, match="DD_ABSENT"):
        providers.setting("DD_ABSENT")


def test_provider_settings_can_come_from_the_env_file(monkeypatch, tmp_path):
    names = (
        "LLM_PROVIDER_URL", "LLM_MODEL", "LLM_API_KEY",
        "SYSTEM_ONE_PROVIDER_URL", "SYSTEM_ONE_MODEL", "SYSTEM_ONE_API_KEY",
    )
    for name in names:
        monkeypatch.delenv(name)
    (tmp_path / "env").write_text(
        "LLM_PROVIDER_URL=http://llm-file:9000\n"
        "LLM_MODEL=file-llm\n"
        "LLM_API_KEY=file-llm-key\n"
        "SYSTEM_ONE_PROVIDER_URL=http://system-file:9001\n"
        "SYSTEM_ONE_MODEL=file-system-one\n"
        "SYSTEM_ONE_API_KEY=file-system-one-key\n"
    )
    llm = providers.llm_provider()
    system_one = providers.system_one_provider()
    assert llm.url == "http://llm-file:9000/v1/chat/completions"
    assert llm.model == "file-llm"
    assert llm.key_name == "LLM_API_KEY"
    assert system_one.url == "http://system-file:9001/v1/systemone"
    assert system_one.model == "file-system-one"
    assert system_one.key_name == "SYSTEM_ONE_API_KEY"
