"""HTTP client and configuration for independent LLM and System One providers."""
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path


class ServerError(RuntimeError):
    def __init__(self, message: str, code: int | None = None):
        super().__init__(message)
        self.code = code


def setting(name: str, default: str | None = None) -> str:
    """Read a setting from the environment, then ./env, then `default`.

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


@dataclass(frozen=True)
class Provider:
    """The connection and model settings for one model provider."""

    base_url: str
    model: str
    key_name: str
    endpoint: str

    @property
    def url(self) -> str:
        return f"{self.base_url}{self.endpoint}"


def _provider(prefix: str, endpoint: str) -> Provider:
    return Provider(
        base_url=setting(f"{prefix}_PROVIDER_URL").rstrip("/"),
        model=setting(f"{prefix}_MODEL"),
        key_name=f"{prefix}_API_KEY",
        endpoint=endpoint,
    )


def llm_provider() -> Provider:
    """Return the independently configured question-writing LLM provider."""
    return _provider("LLM", "/v1/chat/completions")


def system_one_provider() -> Provider:
    """Return the independently configured System One provider."""
    return _provider("SYSTEM_ONE", "/v1/systemone")


# A provider may lazy-load its models one at a time, so a run can stall while a
# model loads. Transport failures get patient retries; a provider that stays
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
