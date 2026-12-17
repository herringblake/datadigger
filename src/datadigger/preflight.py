"""Fail-fast health check for the model servers, before a run does any work.

A full run only discovers a dead server at the first LLM or Laya call, after
the patient transport retries in ``kitt.post`` have already burned minutes.
``check()`` asks both services for /health first and stops the run with one
clear message naming every server that is down.
"""
import urllib.error
import urllib.request
from urllib.parse import urlsplit

from .kitt import LAYA_URL, LLM_URL, ServerError

# Both servers are llama-server and answer GET /health without auth.
SERVICES = (("LLM", LLM_URL), ("Laya", LAYA_URL))
HEALTH_TIMEOUT = 5  # seconds per service; a preflight that waits is no preflight


def _health_url(api_url: str) -> str:
    """The server root of an API URL: http://host:port/api/path -> http://host:port/health."""
    parts = urlsplit(api_url)
    return f"{parts.scheme}://{parts.netloc}/health"


def check(timeout: float = HEALTH_TIMEOUT) -> list[str]:
    """GET /health on both model servers; raise ServerError naming every dead one.

    Any HTTP answer counts as up: a 404 means the server has no /health route
    but is still reachable, and only transport failures (unreachable host,
    refused connection, timeout) fail the check. There are no retries — this
    exists to fail fast. Returns one line per reachable service.
    """
    down: list[str] = []
    up: list[str] = []
    for name, api_url in SERVICES:
        url = _health_url(api_url)
        try:
            with urllib.request.urlopen(url, timeout=timeout) as response:
                up.append(f"{name}: {url} ({response.status})")
        except urllib.error.HTTPError as exc:  # answered, even with an error status
            up.append(f"{name}: {url} (HTTP {exc.code})")
        except OSError as exc:  # unreachable host, refused connection, timeout
            down.append(f"{name}: {url} ({exc})")
    if down:
        raise ServerError("preflight failed, model server unreachable:\n  " + "\n  ".join(down))
    return up