"""HTTP calls to the model servers: the LLM on KITT, Laya on its own host."""
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

class ServerError(RuntimeError):
    def __init__(self, message: str, code: int | None = None):
        super().__init__(message)
        self.code = code


KIPP_KEY = "KIPP_API_KEY"  # the one key for every model on KITT


def setting(name: str, default: str | None = None) -> str:
    """The environment wins over ./env, then `default`.

    Raises ServerError when neither the environment nor ./env sets the name and
    no default was given.
    """
    if name in os.environ:
        return os.environ[name]
    path = Path("env")
    for line in path.read_text(encoding="utf-8").splitlines() if path.exists() else []:
        key, _, value = line.partition("=")
        if key.strip() == name:
            return value.strip().strip("\"'")
    if default is not None:
        return default
    raise ServerError(f"{name} is not set in the environment or ./env")


# The KITT URL and the model names are env-overridable so a host move (the Laya
# relocation was exactly such a move) or a mock server in tests needs no code change.
HOST = setting("KITT_URL", "http://kitt:8000").rstrip("/")
LLM_URL = f"{HOST}/v1/chat/completions"
LAYA_URL = f"{HOST}/v1/systemone"
# The [laya-bf16] section in ../local-ai-box/config/models.ini is the canonical id;
# the router requires it on every /v1/systemone request.
LAYA_MODEL = setting("LAYA_MODEL", "laya-bf16")

# KITT lazy-loads its models one at a time: a run swaps between the LLM and Laya,
# and a swap can stall a request while a model loads. Transport failures get
# patient retries so one run can ride out the gaps. A server that stays
# unreachable past the last attempt still raises and stops the run.
RETRY_ATTEMPTS = 12
RETRY_BACKOFF = 10  # seconds, grows with each attempt, capped at RETRY_BACKOFF_CAP
RETRY_BACKOFF_CAP = 60
REQUEST_TIMEOUT = 120


def post(url: str, payload: dict, key_name: str) -> dict:
    request = urllib.request.Request(url, json.dumps(payload).encode(), {
        "Authorization": f"Bearer {setting(key_name)}", "Content-Type": "application/json"})
    attempt = 0
    while True:
        try:
            with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            detail = exc.read()[:300].decode(errors="replace")
            raise ServerError(f"{url} returned {exc.code}: {detail}", exc.code) from exc
        except OSError as exc:  # unreachable host, timeout, dropped connection
            if attempt >= RETRY_ATTEMPTS:
                raise ServerError(f"cannot reach {url}: {exc}") from exc
            time.sleep(min(RETRY_BACKOFF * (attempt + 1), RETRY_BACKOFF_CAP))
            attempt += 1
