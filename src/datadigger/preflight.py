"""Fail-fast health checks for the model providers, before a run does any work.

A full run only discovers a dead provider at the first LLM or System One call,
after the patient transport retries in ``providers.post`` have already burned
minutes. ``check()`` asks each configured provider for /health first and stops
the run with a clear message when a provider is down.
"""
import urllib.error
import urllib.request
from urllib.parse import urlsplit

from .providers import ServerError, llm_provider, system_one_provider

HEALTH_TIMEOUT = 5  # seconds; a preflight that waits is no preflight


def _health_url(api_url: str) -> str:
    """The server root of an API URL: http://host:port/api/path -> http://host:port/health."""
    parts = urlsplit(api_url)
    return f"{parts.scheme}://{parts.netloc}/health"


def check(timeout: float = HEALTH_TIMEOUT) -> list[str]:
    """GET /health on each provider; raise ServerError when one is unreachable.

    Any HTTP answer counts as up: a 404 means the server has no /health route
    but is still reachable, and only transport failures (unreachable host,
    refused connection, timeout) fail the check. There are no retries. Returns
    one line for each provider.
    """
    results = []
    failures = []
    providers = (("LLM", llm_provider()), ("System One", system_one_provider()))
    for service, provider in providers:
        url = _health_url(provider.url)
        try:
            with urllib.request.urlopen(url, timeout=timeout) as response:
                results.append(f"{service}: {url} ({response.status})")
        except urllib.error.HTTPError as exc:  # answered, even with an error status
            results.append(f"{service}: {url} (HTTP {exc.code})")
        except OSError as exc:  # unreachable host, refused connection, timeout
            failures.append(f"{service}: {url} ({exc})")
    if failures:
        raise ServerError(
            "preflight failed, model providers unreachable:\n  " + "\n  ".join(failures))
    return results
