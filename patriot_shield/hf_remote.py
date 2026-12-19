"""Zero-dependency Hugging Face Hub remote inspector (API + HTTP-Range GGUF scanner)."""

from __future__ import annotations

from dataclasses import dataclass, field
import io
import json
import os
import re
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

from . import net

HF_API_BASE = "https://huggingface.co/api"
HF_WEB_BASE = "https://huggingface.co"


@dataclass
class HFRepoFile:
    path: str
    size: int | None
    lfs_sha256: str | None = None
    blob_id: str | None = None


@dataclass
class HFRepoMetadata:
    repo_id: str
    revision: str
    private: bool
    gated: Any
    base_models: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    files: list[HFRepoFile] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def get_hf_headers(token: str | None = None) -> dict[str, str]:
    headers = {"User-Agent": net.USER_AGENT}
    tok = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if tok:
        headers["Authorization"] = f"Bearer {tok.strip()}"
    return headers


def parse_hf_target(target: str) -> tuple[str, str | None, str | None] | None:
    """Parse hf://org/repo[@rev][/file], https://huggingface.co/org/repo..., or org/repo.

    Returns (repo_id, revision, specific_file_path) or None if not a Hugging Face reference.
    """
    raw = target.strip()
    if raw.startswith("hf://"):
        try:
            parsed_u = urllib.parse.urlsplit(raw)
        except ValueError:
            return None
        if not parsed_u.netloc or "@" in parsed_u.netloc or ":" in parsed_u.netloc:
            return None
        rest = f"{parsed_u.netloc}{parsed_u.path}".strip("/")
        rev = None
        if "@" in rest:
            before, after = rest.split("@", 1)
            if "/" in after:
                rev, fpath = after.split("/", 1)
                return before, urllib.parse.unquote(rev), urllib.parse.unquote(fpath)
            return before, urllib.parse.unquote(after), None
        parts = rest.split("/")
        if len(parts) == 2:
            return f"{parts[0]}/{parts[1]}", None, None
        if len(parts) > 2:
            return f"{parts[0]}/{parts[1]}", None, urllib.parse.unquote("/".join(parts[2:]))
        return None

    if raw.lower().startswith(("http://", "https://")):
        try:
            parsed_u = urllib.parse.urlsplit(raw)
        except ValueError:
            return None
        if parsed_u.scheme.lower() in ("http", "https") and parsed_u.netloc.lower() in (
            "huggingface.co",
            "www.huggingface.co",
        ):
            m = re.match(
                r"^/([^/\s]+/[^/\s]+?)(?:/(?:blob|resolve|tree)/([^/\s]+)(?:/(.+))?)?/?$",
                parsed_u.path,
            )
            if m:
                repo_id = m.group(1)
                if repo_id.split("/")[0].lower() in (
                    "collections",
                    "datasets",
                    "spaces",
                    "settings",
                    "docs",
                    "organizations",
                    "login",
                    "join",
                    "pricing",
                    "blog",
                    "models",
                    "papers",
                ):
                    return None
                rev = urllib.parse.unquote(m.group(2)) if m.group(2) else None
                fpath = urllib.parse.unquote(m.group(3)).strip("/") if m.group(3) else None
                return repo_id, rev, (fpath or None)
        return None

    # Plain org/repo[@rev] shorthand (only if it does not look like a local path)
    if (
        "/" in raw
        and "\\" not in raw
        and not raw.startswith((".", "/", "~"))
        and not re.match(r"^[A-Za-z]:", raw)
    ):
        m2 = re.match(r"^([A-Za-z0-9._-]+/[A-Za-z0-9._-]+)(?:@([A-Za-z0-9._/-]+))?$", raw)
        if m2:
            return m2.group(1), m2.group(2), None
    return None


def _http_get_bytes(url: str, *, headers: dict[str, str], max_bytes: int = 4 * 1024 * 1024, timeout: int = 20) -> bytes:
    req = urllib.request.Request(url, headers=headers)
    with net.urlopen(req, timeout=timeout) as resp:
        return resp.read(max_bytes)


def fetch_hf_repo_metadata(
    repo_id: str,
    *,
    revision: str | None = None,
    token: str | None = None,
) -> HFRepoMetadata:
    """Fetch immutable commit SHA, cardData base_model, and full file tree (with LFS OIDs)."""
    headers = get_hf_headers(token)
    rev_q = f"/revision/{urllib.parse.quote(revision, safe='')}" if revision else ""
    model_url = f"{HF_API_BASE}/models/{repo_id}{rev_q}?blobs=true"
    raw = _http_get_bytes(model_url, headers=headers, max_bytes=8 * 1024 * 1024)
    info = json.loads(raw.decode("utf-8"))

    sha = str(info.get("sha") or revision or "main")
    card = info.get("cardData") or {}
    raw_base = card.get("base_model")
    base_models: list[str] = []
    if isinstance(raw_base, str) and raw_base.strip():
        base_models.append(raw_base.strip())
    elif isinstance(raw_base, list):
        base_models.extend(str(x).strip() for x in raw_base if isinstance(x, str) and x.strip())

    files: list[HFRepoFile] = []
    seen: set[str] = set()
    warnings: list[str] = []
    # The recursive tree endpoint gives sizes and LFS sha256 OIDs, one page at a time (Link: rel="next").
    tree_url: str | None = f"{HF_API_BASE}/models/{repo_id}/tree/{urllib.parse.quote(sha, safe='')}?recursive=true"
    try:
        for _page in range(200):
            if not tree_url:
                break
            req = urllib.request.Request(tree_url, headers=headers)
            with net.urlopen(req, timeout=20) as resp:
                tree_items = json.loads(resp.read(16 * 1024 * 1024).decode("utf-8"))
                link = resp.headers.get("Link", "")
            m = re.search(r'<([^>]+)>\s*;\s*rel="next"', link)
            tree_url = m.group(1) if m else None
            for item in tree_items:
                if item.get("type") != "file" or item["path"] in seen:
                    continue
                seen.add(item["path"])
                lfs = item.get("lfs") or {}
                files.append(
                    HFRepoFile(
                        path=item["path"],
                        size=item.get("size"),
                        lfs_sha256=lfs.get("oid") if isinstance(lfs, dict) else None,
                        blob_id=item.get("oid"),
                    )
                )
    except Exception as exc:
        warnings.append(
            f"Hugging Face recursive /tree API fell back to model siblings list ({type(exc).__name__}: {exc}); "
            "some file sizes or LFS SHA-256 hashes may be unavailable."
        )
    # The model info lists every file; add any the tree did not return so nothing is silently left out.
    for sib in info.get("siblings") or []:
        name = sib.get("rfilename", "")
        if not name or name in seen:
            continue
        seen.add(name)
        lfs = sib.get("lfs") or {}
        files.append(
            HFRepoFile(
                path=name,
                size=sib.get("size") or (lfs.get("size") if isinstance(lfs, dict) else None),
                lfs_sha256=lfs.get("sha256") if isinstance(lfs, dict) else None,
                blob_id=sib.get("blobId"),
            )
        )

    return HFRepoMetadata(
        repo_id=repo_id,
        revision=sha,
        private=bool(info.get("private", False)),
        gated=info.get("gated", False),
        base_models=base_models,
        tags=[str(t) for t in (info.get("tags") or [])],
        files=files,
        warnings=warnings,
    )


def hf_resolve_url(repo_id: str, revision: str, file_path: str) -> str:
    quoted_path = urllib.parse.quote(file_path, safe="/")
    quoted_rev = urllib.parse.quote(revision, safe="")
    return f"{HF_WEB_BASE}/{repo_id}/resolve/{quoted_rev}/{quoted_path}"


def fetch_hf_text_file(
    repo_id: str,
    revision: str,
    file_path: str,
    *,
    token: str | None = None,
    max_bytes: int = 2 * 1024 * 1024,
    expected_size: int | None = None,
) -> str | None:
    """Download a small text/JSON/script file from a Hugging Face repo revision."""
    url = hf_resolve_url(repo_id, revision, file_path)
    try:
        data = _http_get_bytes(url, headers=get_hf_headers(token), max_bytes=max_bytes)
        if expected_size is not None and expected_size > 0:
            want = min(expected_size, max_bytes)
            if len(data) < want:
                raise OSError(f"short read fetching `{file_path}` ({len(data)}/{want} bytes)")
        return data.decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None
        raise


class RemoteRangeFile(io.RawIOBase):
    """Read-only, seekable view of a remote file that fetches only the byte ranges actually read.

    Lets zipfile / pickle inspection open a multi-GB PyTorch checkpoint and read just its central
    directory and data.pkl. Stops with an error once `max_bytes` have been fetched, and refuses servers
    that ignore Range (they would stream the whole file).
    """

    def __init__(self, url: str, size: int, *, headers: dict[str, str], max_bytes: int = 96 * 1024 * 1024,
                 block: int = 256 * 1024, timeout: int = 25) -> None:
        super().__init__()
        self.url, self.size, self.headers = url, size, dict(headers)
        self.max_bytes, self.block, self.timeout = max_bytes, block, timeout
        self.pos = 0
        self.bytes_fetched = 0
        self._cache: dict[int, bytes] = {}

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = max(0, base + offset)
        return self.pos

    def _fetch(self, start: int, end: int) -> bytes:
        if self.bytes_fetched + (end - start) > self.max_bytes:
            raise OSError(f"remote read budget of {self.max_bytes // (1024 * 1024)} MiB exhausted")
        req = urllib.request.Request(self.url, headers={**self.headers, "Range": f"bytes={start}-{end - 1}"})
        with net.urlopen(req, timeout=self.timeout) as resp:
            status = getattr(resp, "status", 200)
            if status != 206 and not (start == 0 and end >= self.size):
                raise OSError("server ignored the HTTP Range request")
            if status == 206:
                cr = resp.headers.get("Content-Range", "").replace("bytes ", "").strip()
                if not cr.startswith(f"{start}-"):
                    raise OSError(f"server answered a different byte range ({cr!r}) than requested")
            data = resp.read(end - start)
            if len(data) != end - start:
                raise OSError(f"short HTTP Range read: expected {end - start} bytes, got {len(data)}")
        self.bytes_fetched += len(data)
        return data

    def readinto(self, buf: Any) -> int:
        if self.pos >= self.size:
            return 0
        want = min(len(buf), self.size - self.pos)
        first, last = self.pos // self.block, (self.pos + want - 1) // self.block
        missing = [b for b in range(first, last + 1) if b not in self._cache]
        if missing:
            lo, hi = missing[0] * self.block, min(self.size, (missing[-1] + 1) * self.block)
            data = self._fetch(lo, hi)
            for b in range(missing[0], missing[-1] + 1):
                k = b - missing[0]
                self._cache[b] = data[k * self.block:(k + 1) * self.block]
        out = b"".join(self._cache[b] for b in range(first, last + 1))
        skip = self.pos - first * self.block
        chunk = out[skip:skip + want]
        buf[:len(chunk)] = chunk
        self.pos += len(chunk)
        return len(chunk)

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            n = self.size - self.pos
        b = bytearray(max(0, min(n, self.size - self.pos)))
        got = self.readinto(b) if b else 0
        return bytes(b[:got])
