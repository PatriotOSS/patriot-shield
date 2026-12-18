"""One place for outbound HTTP: a stable User-Agent and credentials that never follow a redirect off-host."""

from __future__ import annotations

from typing import Any
import urllib.parse
import urllib.request

from . import __version__

USER_AGENT = f"PatriotShield/{__version__} (+https://github.com/PatriotOSS/patriot-shield)"


class _SameHostAuthRedirect(urllib.request.HTTPRedirectHandler):
    """Follow redirects, but drop Authorization / Cookie when the redirect leaves the original host.

    Hugging Face `resolve` URLs redirect to a CDN with a signed URL, and an OpenAI-compatible endpoint
    could redirect anywhere; neither should receive the user's token.
    """

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None:
            old_host = urllib.parse.urlsplit(req.full_url).hostname
            new_host = urllib.parse.urlsplit(newurl).hostname
            if old_host != new_host:
                for name in list(new.headers):
                    if name.lower() in ("authorization", "cookie"):
                        del new.headers[name]
                for name in list(new.unredirected_hdrs):
                    if name.lower() in ("authorization", "cookie"):
                        del new.unredirected_hdrs[name]
        return new


_OPENER = urllib.request.build_opener(_SameHostAuthRedirect)


def urlopen(req: urllib.request.Request | str, *, timeout: float) -> Any:
    """urllib.request.urlopen with the off-host credential stripping above."""
    if isinstance(req, urllib.request.Request) and not req.has_header("User-agent"):
        req.add_header("User-Agent", USER_AGENT)
    return _OPENER.open(req, timeout=timeout)
