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
    """Follow redirects with explicit POST semantics and off-origin credential stripping.

    Credentials (`Authorization`, `Proxy-Authorization`, `Cookie`, `X-API-Key`, `API-Key`, `X-Goog-API-Key`,
    `X-Auth-Token`) are dropped whenever the redirect changes the origin: normalized hostname/port tuple, netloc,
    HTTPS-to-HTTP downgrade, or non-HTTP(S) scheme. Redirect semantics are explicit:
    301/302/303 follow urllib's POST->GET conversion (body dropped), while 307/308 preserve the
    original HTTP method (and request body for same-origin redirects only) per RFC 9110. Cross-origin
    307/308 non-GET/HEAD redirects and HTTPS downgrades raise HTTPError rather than replaying bodies
    (such as private probe prompts) to another origin.
    """

    _SENSITIVE_HEADERS = (
        "authorization",
        "proxy-authorization",
        "cookie",
        "x-api-key",
        "api-key",
        "x-goog-api-key",
        "x-auth-token",
    )

    @staticmethod
    def _norm_port(parts: urllib.parse.SplitResult) -> int | None:
        port = parts.port
        if port is not None:
            return port
        scheme = parts.scheme.lower()
        if scheme == "https":
            return 443
        if scheme == "http":
            return 80
        return None

    @classmethod
    def _origin_changed(cls, old_url: str, new_url: str) -> bool:
        try:
            old_parts = urllib.parse.urlsplit(old_url)
            new_parts = urllib.parse.urlsplit(new_url)
            old_scheme = old_parts.scheme.lower()
            new_scheme = new_parts.scheme.lower()
            host_port_changed = (old_parts.hostname, cls._norm_port(old_parts)) != (
                new_parts.hostname,
                cls._norm_port(new_parts),
            )
            scheme_downgraded = (old_scheme == "https" and new_scheme != "https") or new_scheme not in ("http", "https")
            return host_port_changed or (old_scheme != new_scheme) or scheme_downgraded
        except ValueError:
            return True

    @classmethod
    def _strip_credentials(cls, new: urllib.request.Request) -> None:
        for name in list(new.headers):
            if name.lower() in cls._SENSITIVE_HEADERS:
                del new.headers[name]
        for name in list(new.unredirected_hdrs):
            if name.lower() in cls._SENSITIVE_HEADERS:
                del new.unredirected_hdrs[name]

    http_error_308 = urllib.request.HTTPRedirectHandler.http_error_302

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        newurl = urllib.parse.urljoin(req.full_url, newurl)
        method = req.get_method()
        old_scheme = urllib.parse.urlsplit(req.full_url).scheme.lower()
        new_scheme = urllib.parse.urlsplit(newurl).scheme.lower()
        scheme_downgraded = old_scheme == "https" and new_scheme != "https"
        origin_changed = self._origin_changed(req.full_url, newurl)
        if code in (307, 308):
            if method not in ("GET", "HEAD") and (scheme_downgraded or origin_changed):
                raise urllib.error.HTTPError(req.full_url, code, msg, headers, fp)
            # RFC 9110: 307/308 preserve method (and body for non-GET/HEAD). Handle 308 explicitly
            # because Python 3.10's HTTPRedirectHandler lacks http_error_308 and rejects 308 GETs.
            # Never promote req.unredirected_hdrs into forwarded headers; drop Content-Length and Host.
            newurl = newurl.replace(" ", "%20")
            excluded = ("content-length", "host")
            newheaders: dict[str, str] = {}
            seen_low: set[str] = set()
            for k, v in req.headers.items():
                kl = k.lower()
                if kl not in excluded and kl not in seen_low:
                    newheaders[k] = v
                    seen_low.add(kl)
            new = urllib.request.Request(
                newurl,
                data=None if method in ("GET", "HEAD") else req.data,
                headers=newheaders,
                method=method,
                origin_req_host=req.origin_req_host,
                unverifiable=True,
            )
        else:
            new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and self._origin_changed(req.full_url, newurl):
            self._strip_credentials(new)
            for name in list(new.headers):
                if name.lower() == "host":
                    del new.headers[name]
            for name in list(new.unredirected_hdrs):
                if name.lower() == "host":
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
