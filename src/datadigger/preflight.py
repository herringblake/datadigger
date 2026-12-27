"""Fail-fast health check for the model server, before a run does any work.

A full run only discovers a dead server at the first LLM or Laya call, after
the patient transport retries in ``kitt.post`` have already burned minutes.
``check()`` asks KITT for /health first and stops the run with one clear
message when the server is down. KITT serves both models (the LLM and Laya),
so one probe covers the whole run.
"""
import urllib.error
import urllib.request
from urllib.parse import urlsplit

from .kitt import LLM_URL, ServerError

# KITT is a llama-server router and answers GET /health without auth.
SERVICE = "KITT"
API_URL = LLM_URL
HEALTH_TIMEOUT = 5  # seconds; a preflight that waits is no preflight


def _health_url(api_url: str) -> str:
    """The server root of an API URL: http://host:port/api/path -> http://host:port/health."""
    parts = urlsplit(api_url)
    return f"{parts.scheme}://{parts.netloc}/health"


def check(timeout: float = HEALTH_TIMEOUT) -> list[str]:
    """GET /health on the model server; raise ServerError when it is unreachable.

    Any HTTP answer counts as up: a 404 means the server has no /health route
    but is still reachable, and only transport failures (unreachable host,
    refused connection, timeout) fail the check. There are no retries — this
    exists to fail fast. Returns one line for the service.
    """
    url = _health_url(API_URL)
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            return [f"{SERVICE}: {url} ({response.status})"]
    except urllib.error.HTTPError as exc:  # answered, even with an error status
        return [f"{SERVICE}: {url} (HTTP {exc.code})"]
    except OSError as exc:  # unreachable host, refused connection, timeout
        raise ServerError(f"preflight failed, model server unreachable:\n  {SERVICE}: {url} ({exc})") from exc