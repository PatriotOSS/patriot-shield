"""One place for outbound HTTP: a stable User-Agent and credentials that never follow a redirect off-host."""

from __future__ import annotations

from typing import Any
import time
import urllib.error
import urllib.parse
import urllib.request

from . import __version__

USER_AGENT = f"PatriotShield/{__version__} (+https://github.com/PatriotOSS/patriot-shield)"
_RETRYABLE_STATUS = frozenset({429, 502, 503, 504})
_RETRY_BACKOFFS = (0.5, 1.5)


class _SameHostAuthRedirect(urllib.request.HTTPRedirectHandler):
    """Follow redirects, but drop Authorization / Cookie when the redirect leaves the original host.

    Hugging Face `resolve` URLs redirect to a CDN with a signed URL, and an OpenAI-compatible endpoint
    could redirect anywhere; neither should receive the user's token.
    """

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None:
            old_parts = urllib.parse.urlsplit(req.full_url)
            new_parts = urllib.parse.urlsplit(newurl)
            host_changed = old_parts.hostname != new_parts.hostname
            scheme_downgraded = old_parts.scheme.lower() == "https" and new_parts.scheme.lower() != "https"
            if host_changed or scheme_downgraded:
                for name in list(new.headers):
                    if name.lower() in ("authorization", "cookie"):
                        del new.headers[name]
                for name in list(new.unredirected_hdrs):
                    if name.lower() in ("authorization", "cookie"):
                        del new.unredirected_hdrs[name]
        return new


_OPENER = urllib.request.build_opener(_SameHostAuthRedirect)


def _retry_delay(exc: urllib.error.HTTPError, attempt: int) -> float:
    ra = exc.headers.get("Retry-After") if exc.headers else None
    if ra:
        try:
            return max(0.01, min(float(ra.strip()), 3.0))
        except ValueError:
            pass
    return _RETRY_BACKOFFS[min(attempt, len(_RETRY_BACKOFFS) - 1)]


def urlopen(
    req: urllib.request.Request | str,
    *,
    timeout: float,
    retries: int = 2,
    max_total_retry_wait: float = 4.0,
) -> Any:
    """urllib.request.urlopen with off-host credential stripping and bounded GET/HEAD retry on 429/5xx."""
    if isinstance(req, urllib.request.Request) and not req.has_header("User-agent"):
        req.add_header("User-Agent", USER_AGENT)
    method = req.get_method().upper() if isinstance(req, urllib.request.Request) else "GET"
    can_retry = method in ("GET", "HEAD")
    attempt = 0
    waited = 0.0
    while True:
        try:
            return _OPENER.open(req, timeout=timeout)
        except urllib.error.HTTPError as exc:
            remaining = max_total_retry_wait - waited
            if not can_retry or exc.code not in _RETRYABLE_STATUS or attempt >= retries or remaining <= 0.0:
                raise
            delay = min(_retry_delay(exc, attempt), remaining)
            exc.close()
            time.sleep(delay)
            waited += delay
            attempt += 1
