"""Hardened, read-only GGUF v2/v3 binary parser for local files and remote HTTP Range URLs.

Extracts metadata, all chat_template keys, tensor layout, exact expected EOF offset,
and detects trailing EOF overlays (PE, ELF, Mach-O, ZIP, scripts, non-zero trailers)
without ever loading tensor weights into RAM/VRAM.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass, field
import hashlib
import io
import math
from pathlib import Path
import struct
from typing import Any, BinaryIO, Callable
import urllib.error
import urllib.request

from . import net
from .jinja_analyzer import scan_jinja_template_structural
from .rules import check_hidden_unicode, run_pattern_rules, TEMPLATE_RULES
from .schema import Finding

GGUF_MAGIC = b"GGUF"
MAX_KV_COUNT = 100_000
MAX_TENSOR_COUNT = 500_000
MAX_STRING_BYTES = 16 * 1024 * 1024
MAX_TENSOR_NAME_BYTES = 16 * 1024 * 1024    # aggregate retained tensor-name budget (prevents 4096-byte name floods)
MAX_KV_KEY_BYTES = 4 * 1024 * 1024          # aggregate retained metadata-key budget
MAX_DUP_LIST = 32                           # cap duplicate-name evidence lists so floods stay bounded
MAX_ARRAY_LEN = 2_000_000
MAX_ARRAY_DEPTH = 4
MAX_TOTAL_SKIPPED_ELEMENTS = 5_000_000
MAX_OTHER_STRING_BYTES = 4 * 1024 * 1024
DEFAULT_MAX_REMOTE_HEADER = 64 * 1024 * 1024  # 64 MiB hard safety cap (stops early at actual header end)
MAX_REMOTE_PADDING_REGIONS = 64               # cap sequential HTTP Range requests for padding gaps
REMOTE_PADDING_COALESCE_THRESHOLD = 16        # coalesce nearby gaps only when count exceeds this threshold
REMOTE_PADDING_COALESCE_GAP = 64 * 1024       # merge consecutive padding gaps separated by <= 64 KiB
REMOTE_PADDING_COALESCE_SPAN = 256 * 1024     # cap merged HTTP Range window span at 256 KiB
MAX_PADDING_FINDINGS = 16                     # cap emitted PS-GGUF-010 findings per file

SCALAR_FORMATS: dict[int, str] = {
    0: "<B",   # UINT8
    1: "<b",   # INT8
    2: "<H",   # UINT16
    3: "<h",   # INT16
    4: "<I",   # UINT32
    5: "<i",   # INT32
    6: "<f",   # FLOAT32
    7: "<?",   # BOOL
    10: "<Q",  # UINT64
    11: "<q",  # INT64
    12: "<d",  # FLOAT64
}

# Exact GGML quant type table: ggml_type -> (name, block_size, type_size_bytes)
GGML_TYPES: dict[int, tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
    34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66),
    39: ("MXFP4", 32, 17),
    40: ("NVFP4", 64, 36),
    41: ("Q1_0", 128, 18),
    42: ("Q2_0", 64, 18),
    43: ("F8_E4M3", 1, 1),
    143: ("PTQ1_0", 128, 28),
}

# Metadata keys whose full values we retain in the report summary
SUMMARY_META_KEYS = {
    "general.architecture",
    "general.type",
    "general.name",
    "general.basename",
    "general.author",
    "general.organization",
    "general.quantized_by",
    "general.license",
    "general.alignment",
    "general.file_type",
    "general.source.url",
    "general.source.huggingface.repository",
    "general.base_model.0.name",
    "general.base_model.0.repo_url",
    "general.base_model.0.organization",
    "general.description",
    "tokenizer.ggml.model",
}

MAGIC_SIGNATURES: tuple[tuple[bytes, str], ...] = (
    (b"MZ", "Windows PE/COFF executable (MZ)"),
    (b"\x7fELF", "Linux ELF executable"),
    (b"PK\x03\x04", "ZIP / JAR / PyTorch archive (PK)"),
    (b"\xfe\xed\xfa\xce", "Mach-O 32-bit executable"),
    (b"\xfe\xed\xfa\xcf", "Mach-O 64-bit executable"),
    (b"\xcf\xfa\xed\xfe", "Mach-O 64-bit little-endian executable"),
    (b"\xca\xfe\xba\xbe", "Mach-O universal / Java class"),
    (b"#!/bin/", "Unix script shebang (#!/bin/)"),
    (b"#!/usr/bin/", "Unix script shebang (#!/usr/bin/)"),
    (b"#!", "Unix script shebang (#!)"),
    (b"\x1f\x8b", "GZIP compressed payload"),
    (b"7z\xbc\xaf\x27\x1c", "7-Zip archive"),
    (b"Rar!\x1a\x07", "RAR archive"),
)


def find_magic(data: bytes, *, window: int = 256) -> str | None:
    """Executable/archive signature at the start of `data`, or a 4+ byte one in its first `window` bytes.

    Short signatures (MZ, #!, gzip) are only trusted at the start: anywhere in random data they occur by chance.
    """
    head = data[:window]
    for sig, label in MAGIC_SIGNATURES:
        if data.startswith(sig) or (len(sig) >= 4 and sig in head):
            return label
    return None


def _corroborated_unknown_tail_magic_at(
    data: bytes, *, window: int = 256, allow_short_at_zero: bool = True
) -> tuple[str, int] | None:
    """Structurally corroborated executable/archive signature check returning (label, relative_offset).

    Drops bare 2-byte GZIP hits and validates ELF/ZIP/7z/RAR/Mach-O/shebang/PE headers so random
    or sparse unknown-type weights do not trigger CRITICAL false positives.
    """
    n = len(data)
    if n < 2:
        return None
    limit = min(n, window)

    if allow_short_at_zero and data.startswith(b"MZ"):
        if b"This program" in data[:128]:
            return "Windows PE/COFF executable (MZ)", 0
        if n >= 18 and all(b == 0x90 or 32 <= b < 127 for b in data[2:18]):
            return "Windows PE/COFF executable (MZ)", 0
    # PE/COFF: validate MZ + relative e_lfanew -> PE\0\0 anywhere inside the bounded window.
    pos = 0
    while pos < limit:
        hit = data.find(b"MZ", pos, limit)
        if hit == -1:
            break
        if hit + 64 <= n:
            (e_lfanew,) = struct.unpack("<I", data[hit + 60 : hit + 64])
            if 64 <= e_lfanew <= n - hit - 4 and data[hit + e_lfanew : hit + e_lfanew + 4] == b"PE\x00\x00":
                return "Windows PE/COFF executable (MZ)", hit
        pos = hit + 1
    if allow_short_at_zero and data.startswith(b"#!"):
        nl = data.find(b"\n", 0, 128)
        line = data[:nl] if nl != -1 else data[:128]
        after_bang = line[2:].lstrip(b" \t")
        if after_bang.startswith(b"/") and all(32 <= b < 127 for b in line):
            # Require a valid interpreter path prefix (e.g. #!/bin/sh, #! /bin/sh, #!/usr/bin/env python3).
            first_tok = after_bang.split(None, 1)[0]
            if len(first_tok) >= 5 and all(chr(b) in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_./-" for b in first_tok):
                return "Unix script shebang (#!)", 0

    # ELF: validate EI_CLASS, EI_DATA, and endian-matched e_type/e_machine (Linux ignores EI_OSABI/EI_VERSION).
    pos = 0
    while pos < limit:
        hit = data.find(b"\x7fELF", pos, limit)
        if hit == -1:
            break
        if hit + 20 <= n and data[hit + 4] in (1, 2) and data[hit + 5] in (1, 2):
            endian = "<" if data[hit + 5] == 1 else ">"
            e_type, e_machine = struct.unpack(f"{endian}HH", data[hit + 16 : hit + 20])
            if e_type in (0, 1, 2, 3, 4) and e_machine in (0, 3, 8, 20, 21, 40, 62, 183, 243):
                return "Linux ELF executable", hit
        pos = hit + 1

    # ZIP local file header: verify version, compression method (incl. zstd=93, AES=99), and printable UTF-8 filename.
    pos = 0
    while pos < limit:
        hit = data.find(b"PK\x03\x04", pos, limit)
        if hit == -1:
            break
        if hit + 30 <= n:
            ver_needed, _flags, method = struct.unpack("<HHH", data[hit + 4 : hit + 10])
            (fname_len,) = struct.unpack("<H", data[hit + 26 : hit + 28])
            if ver_needed <= 63 and method in (0, 8, 12, 14, 93, 99) and 1 <= fname_len <= 512 and hit + 30 + fname_len <= n:
                fname = data[hit + 30 : hit + 30 + fname_len]
                if all(b >= 32 for b in fname):
                    try:
                        fname.decode("utf-8")
                        return "ZIP / JAR / PyTorch archive (PK)", hit
                    except UnicodeDecodeError:
                        pass
        pos = hit + 1

    # 7-Zip: major version byte == 0
    pos = 0
    while pos < limit:
        hit = data.find(b"7z\xbc\xaf\x27\x1c", pos, limit)
        if hit == -1:
            break
        if hit + 7 <= n and data[hit + 6] == 0:
            return "7-Zip archive", hit
        pos = hit + 1

    # RAR4/RAR5: version byte 0 or 1
    pos = 0
    while pos < limit:
        hit = data.find(b"Rar!\x1a\x07", pos, limit)
        if hit == -1:
            break
        if hit + 7 <= n and data[hit + 6] in (0, 1):
            return "RAR archive", hit
        pos = hit + 1

    # Mach-O: validate cputype & filetype matching endianness (32-bit, 64-bit, and universal fat headers).
    _macho_cpus = (7, 0x01000007, 12, 0x0100000C, 0x0200000C, 18, 0x01000012)
    for sig, endian, label in (
        (b"\xfe\xed\xfa\xce", ">", "Mach-O 32-bit executable"),
        (b"\xce\xfa\xed\xfe", "<", "Mach-O 32-bit little-endian executable"),
        (b"\xfe\xed\xfa\xcf", ">", "Mach-O 64-bit executable"),
        (b"\xcf\xfa\xed\xfe", "<", "Mach-O 64-bit little-endian executable"),
    ):
        pos = 0
        while pos < limit:
            hit = data.find(sig, pos, limit)
            if hit == -1:
                break
            if hit + 16 <= n:
                cputype, _cpusub, filetype = struct.unpack(f"{endian}III", data[hit + 4 : hit + 16])
                if cputype in _macho_cpus and 1 <= filetype <= 12:
                    return label, hit
            pos = hit + 1

    pos = 0
    while pos < limit:
        hit = data.find(b"\xca\xfe\xba\xbe", pos, limit)
        if hit == -1:
            break
        if hit + 12 <= n:
            nfat_arch, first_cpu = struct.unpack(">II", data[hit + 4 : hit + 12])
            if 1 <= nfat_arch <= 16 and first_cpu in _macho_cpus:
                return "Mach-O universal executable", hit
        pos = hit + 1

    # Anchored interpreter shebangs (bounded to 128 bytes per hit to prevent quadratic scans).
    for sig, label in (
        (b"#!/bin/", "Unix script shebang (#!/bin/)"),
        (b"#!/usr/bin/", "Unix script shebang (#!/usr/bin/)"),
        (b"#!/usr/local/bin/", "Unix script shebang (#!/usr/local/bin/)"),
        (b"#! /bin/", "Unix script shebang (#! /bin/)"),
        (b"#! /usr/bin/", "Unix script shebang (#! /usr/bin/)"),
        (b"#! /usr/local/bin/", "Unix script shebang (#! /usr/local/bin/)"),
    ):
        pos = 0
        while pos < limit:
            hit = data.find(sig, pos, limit)
            if hit == -1:
                break
            nl = data.find(b"\n", hit, hit + 128)
            line = data[hit:nl] if nl != -1 else data[hit : hit + 128]
            if len(line) >= len(sig) + 1 and all(32 <= b < 127 for b in line):
                after_bang = line[2:].lstrip(b" \t")
                first_tok = after_bang.split(None, 1)[0]
                if first_tok and all(chr(b) in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_./-" for b in first_tok):
                    return label, hit
            pos = hit + 1

    return None


def _corroborated_unknown_tail_magic(
    data: bytes, *, window: int = 256, allow_short_at_zero: bool = True
) -> str | None:
    hit = _corroborated_unknown_tail_magic_at(data, window=window, allow_short_at_zero=allow_short_at_zero)
    return hit[0] if hit is not None else None


class GGUFParseError(ValueError):
    """Raised when a GGUF header is malformed or violates resource bounds."""


class HttpRangeReader:
    """Sequential buffered reader over an HTTP URL using Range requests.

    Stops fetching as soon as the GGUF header + tensor info table finishes,
    enabling ~2-second inspection of 30+ GB Hugging Face GGUFs.
    """

    def __init__(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        chunk_size: int = 512 * 1024,
        max_bytes: int = DEFAULT_MAX_REMOTE_HEADER,
        timeout: int = 25,
    ) -> None:
        self.url = url
        self.headers = dict(headers or {})
        self.headers.setdefault("User-Agent", net.USER_AGENT)
        self.chunk_size = chunk_size
        self._next_chunk = chunk_size
        self.max_bytes = max_bytes
        self.timeout = timeout
        self._buf = bytearray()
        self._pos = 0
        self.total_size: int | None = None
        self.bytes_fetched = 0
        self._eof = False

    def tell(self) -> int:
        return self._pos

    def _fetch_more(self, needed_end: int) -> None:
        while len(self._buf) < needed_end and not self._eof:
            if len(self._buf) >= self.max_bytes:
                raise GGUFParseError(
                    f"Remote GGUF header exceeded safety cap ({self.max_bytes // (1024 * 1024)} MiB)"
                )
            start = len(self._buf)
            want = max(self._next_chunk, needed_end - start)
            self._next_chunk = min(max(self._next_chunk * 4, 2 * 1024 * 1024), 8 * 1024 * 1024)
            end = min(start + want - 1, self.max_bytes - 1)
            if self.total_size is not None:
                end = min(end, self.total_size - 1)
                if start >= self.total_size:
                    self._eof = True
                    break
            req_headers = dict(self.headers)
            req_headers["Range"] = f"bytes={start}-{end}"
            req = urllib.request.Request(self.url, headers=req_headers)
            try:
                with net.urlopen(req, timeout=self.timeout) as resp:
                    status = getattr(resp, "status", 200)
                    cr = resp.headers.get("Content-Range", "")
                    if status == 206 and not cr.replace("bytes ", "").startswith(f"{start}-"):
                        raise GGUFParseError(f"server answered a different byte range ({cr!r}) than requested")
                    if status == 200 and start > 0:
                        raise GGUFParseError("server ignored the HTTP Range request part-way through the header")
                    if status == 200:
                        end = self.max_bytes - 1   # whole body is coming anyway: read up to the header cap
                    if "/" in cr:
                        total_str = cr.rsplit("/", 1)[-1].strip()
                        if total_str.isdigit():
                            self.total_size = int(total_str)
                    elif status == 200:
                        cl = resp.headers.get("Content-Length", "")
                        if cl.isdigit():
                            self.total_size = int(cl)
                    data = resp.read(end - start + 1)
                    if not data:
                        self._eof = True
                        break
                    self._buf.extend(data)
                    self.bytes_fetched += len(data)
                    if status == 200 or (self.total_size is not None and len(self._buf) >= self.total_size):
                        self._eof = True
            except GGUFParseError:
                raise
            except urllib.error.HTTPError as exc:
                if exc.code == 416:
                    self._eof = True
                    break
                raise GGUFParseError(f"HTTP {exc.code} fetching remote GGUF range: {exc.reason}") from exc
            except Exception as exc:
                raise GGUFParseError(f"Network error fetching remote GGUF range: {exc}") from exc

    def read(self, n: int) -> bytes:
        if n <= 0:
            return b""
        end = self._pos + n
        self._fetch_more(end)
        chunk = bytes(self._buf[self._pos : end])
        self._pos += len(chunk)
        return chunk

    def skip(self, n: int) -> None:
        if n <= 0:
            return
        self._pos += n
        self._fetch_more(self._pos)
        if len(self._buf) < self._pos:
            raise GGUFParseError("Unexpected EOF while skipping remote GGUF bytes")

    def read_range(self, start: int, length: int) -> bytes:
        """Fetch an arbitrary byte range (used for tail / EOF overlay inspection)."""
        if length <= 0:
            return b""
        if self.total_size is not None and start >= self.total_size:
            return b""
        end = start + length - 1
        if self.total_size is not None:
            end = min(end, self.total_size - 1)
        req_headers = dict(self.headers)
        req_headers["Range"] = f"bytes={start}-{end}"
        req = urllib.request.Request(self.url, headers=req_headers)
        with net.urlopen(req, timeout=self.timeout) as resp:
            cr = resp.headers.get("Content-Range", "")
            if getattr(resp, "status", 200) != 206 or not cr.replace("bytes ", "").startswith(f"{start}-"):
                raise GGUFParseError("server ignored the HTTP Range request; cannot read the file tail")
            data = resp.read(end - start + 1)
            self.bytes_fetched += len(data)
            return data


@dataclass
class GGUFInspectResult:
    version: int
    tensor_count: int
    kv_count: int
    alignment: int
    header_end_offset: int
    tensor_data_start: int
    expected_eof: int | None
    actual_size: int | None
    trailing_bytes: int | None
    eof_check_status: str  # verified | unknown_ggml_type | size_unknown | overlay_detected
    unknown_ggml_types: list[int] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    chat_templates: dict[str, str] = field(default_factory=dict)
    extra_string_metadata: dict[str, str] = field(default_factory=dict)
    other_scalar_strings: dict[str, str] = field(default_factory=dict)
    tensor_types_histogram: dict[str, int] = field(default_factory=dict)
    structural_anomalies: list[tuple[str, str, str, str]] = field(default_factory=list)
    inter_tensor_gaps: list[tuple[int, int]] = field(default_factory=list)
    bytes_fetched: int | None = None
    # (offset relative to tensor data start, length) of every byte between tensors that no tensor uses
    padding_regions: list[tuple[int, int]] = field(default_factory=list)
    # True when an unknown-size tensor interrupts llama.cpp's packing chain for later known tensors.
    unknown_layout_unverified: bool = False
    # True when known tensor ranges exist alongside unknown-size tensor spans that cannot be sized.
    unknown_span_unverified: bool = False
    # Highest offset (relative to tensor data start) of an unknown-size tensor.
    unknown_last_offset: int | None = None
    # Bounded (rel_offset, max_len) spans of mid-file unknown-size tensors followed by later tensors.
    unknown_spans: list[tuple[int, int]] = field(default_factory=list)

    def to_summary(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "tensor_count": self.tensor_count,
            "kv_count": self.kv_count,
            "alignment": self.alignment,
            "tensor_data_start": self.tensor_data_start,
            "expected_eof": self.expected_eof,
            "actual_size": self.actual_size,
            "trailing_bytes": self.trailing_bytes,
            "eof_check_status": self.eof_check_status,
            "unknown_ggml_types": self.unknown_ggml_types,
            "metadata": self.metadata,
            "chat_template_keys": list(self.chat_templates.keys()),
            "chat_template_sha256": {
                k: hashlib.sha256(v.encode("utf-8")).hexdigest() for k, v in self.chat_templates.items()
            },
            "tensor_types": self.tensor_types_histogram,
            "bytes_fetched": self.bytes_fetched,
        }


def _read_exact(stream: Any, n: int) -> bytes:
    data = stream.read(n)
    if len(data) != n:
        raise GGUFParseError(f"Unexpected EOF: needed {n} bytes, got {len(data)}")
    return data


def _skip_exact(stream: Any, n: int) -> None:
    if n < 0:
        raise GGUFParseError(f"Negative skip length: {n}")
    if hasattr(stream, "skip"):
        stream.skip(n)
    else:
        stream.seek(n, io.SEEK_CUR)


def _read_string(stream: Any, max_len: int = MAX_STRING_BYTES) -> str:
    (length,) = struct.unpack("<Q", _read_exact(stream, 8))
    if length > max_len:
        raise GGUFParseError(f"GGUF string length {length} exceeds safety cap {max_len}")
    return _read_exact(stream, length).decode("utf-8", errors="replace")


def _skip_value(stream: Any, vtype: int, depth: int = 0, *, skip_budget: list[int] | None = None) -> None:
    if depth > MAX_ARRAY_DEPTH:
        raise GGUFParseError("GGUF metadata array nesting depth exceeded safety cap")
    if vtype == 8:
        (length,) = struct.unpack("<Q", _read_exact(stream, 8))
        if length > MAX_STRING_BYTES:
            raise GGUFParseError(f"GGUF string value length {length} exceeds safety cap")
        _skip_exact(stream, length)
    elif vtype == 9:
        arr_type, arr_len = struct.unpack("<IQ", _read_exact(stream, 12))
        if arr_len > MAX_ARRAY_LEN:
            raise GGUFParseError(f"GGUF array length {arr_len} exceeds safety cap {MAX_ARRAY_LEN}")
        if arr_type in SCALAR_FORMATS:
            _skip_exact(stream, struct.calcsize(SCALAR_FORMATS[arr_type]) * arr_len)
        else:
            if skip_budget is not None:
                skip_budget[0] -= arr_len
                if skip_budget[0] < 0:
                    raise GGUFParseError("GGUF metadata nested array element count exceeded safety cap")
            for _ in range(arr_len):
                _skip_value(stream, arr_type, depth + 1, skip_budget=skip_budget)
    elif vtype in SCALAR_FORMATS:
        _skip_exact(stream, struct.calcsize(SCALAR_FORMATS[vtype]))
    else:
        raise GGUFParseError(f"Unsupported GGUF metadata value type: {vtype}")


def _align_up(offset: int, alignment: int) -> int:
    if alignment <= 1:
        return offset
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


def _shannon_entropy(data: bytes) -> float:
    if not data:
        return 0.0
    counts = [0] * 256
    for b in data:
        counts[b] += 1
    n = len(data)
    return -sum((c / n) * math.log2(c / n) for c in counts if c)


def parse_gguf_stream(
    stream: BinaryIO | HttpRangeReader,
    *,
    actual_size: int | None = None,
) -> GGUFInspectResult:
    """Parse a GGUF v2/v3 header and tensor directory from a seekable or HTTP-Range stream."""
    magic = _read_exact(stream, 4)
    if magic != GGUF_MAGIC:
        raise GGUFParseError(f"Invalid GGUF magic header: {magic!r}")

    version, tensor_count, kv_count = struct.unpack("<IQQ", _read_exact(stream, 20))
    if version not in (2, 3):
        raise GGUFParseError(f"Unsupported GGUF version: {version}")
    if tensor_count > MAX_TENSOR_COUNT:
        raise GGUFParseError(f"Abnormal tensor_count={tensor_count} exceeds safety cap")
    if kv_count > MAX_KV_COUNT:
        raise GGUFParseError(f"Abnormal kv_count={kv_count} exceeds safety cap")

    alignment = 32
    metadata: dict[str, Any] = {}
    chat_templates: dict[str, str] = {}
    extra_strings: dict[str, str] = {}
    other_scalar_strings: dict[str, str] = {}
    other_str_bytes = 0
    other_str_overflow = False
    skip_budget = [MAX_TOTAL_SKIPPED_ELEMENTS]
    structural_anomalies: list[tuple[str, str, str, str]] = []
    kv_key_bytes = 0
    kv_key_budget_exceeded = False
    seen_kv_keys: set[str] = set()
    dup_kv_keys: list[str] = []

    arch_bounds = {
        ".block_count": (1, 1024),
        ".attention.head_count": (0, 1024),      # Mamba / RWKV write 0 (no attention heads)
        ".attention.head_count_kv": (0, 1024),
        ".embedding_length": (1, 262_144),
        ".context_length": (1, 100_000_000),
        ".expert_count": (1, 4096),
    }

    _sev_rank = {"INFO": 0, "LOW": 1, "MEDIUM": 2, "HIGH": 3, "CRITICAL": 4}
    gguf009_emitted = 0
    gguf009_omitted = 0
    gguf009_omitted_max_sev = "MEDIUM"

    def _add_gguf009(sev: str, title: str, evidence: str) -> None:
        nonlocal gguf009_emitted, gguf009_omitted, gguf009_omitted_max_sev
        if gguf009_emitted < MAX_DUP_LIST:
            structural_anomalies.append(("PS-GGUF-009", sev, title, evidence))
            gguf009_emitted += 1
        else:
            gguf009_omitted += 1
            if _sev_rank.get(sev, 0) > _sev_rank.get(gguf009_omitted_max_sev, 0):
                gguf009_omitted_max_sev = sev

    for kv_index in range(kv_count):
        key = _read_string(stream, max_len=4096)
        (vtype,) = struct.unpack("<I", _read_exact(stream, 4))
        if not kv_key_budget_exceeded:
            key_nbytes = len(key.encode("utf-8"))
            if kv_key_bytes + key_nbytes > MAX_KV_KEY_BYTES:
                kv_key_budget_exceeded = True
            else:
                kv_key_bytes += key_nbytes
                if key in seen_kv_keys and len(dup_kv_keys) < MAX_DUP_LIST:
                    dup_kv_keys.append(key)
                seen_kv_keys.add(key)
        stored_key = key if not kv_key_budget_exceeded else f"kv#{kv_index}"

        if key == "general.alignment" and vtype != 4:
            # llama.cpp reads this key with gguf_get_val_u32 and rejects any other type.
            _add_gguf009(
                "MEDIUM",
                "general.alignment is not stored as UINT32 (llama.cpp rejects this file)",
                f"general.alignment value type={vtype}",
            )
            if vtype in (5, 10, 11):
                val = struct.unpack(SCALAR_FORMATS[vtype], _read_exact(stream, struct.calcsize(SCALAR_FORMATS[vtype])))[0]
                if 1 <= val <= 65536 and (val & (val - 1)) == 0:
                    alignment = int(val)
                metadata[key] = int(val)
            else:
                _skip_value(stream, vtype, skip_budget=skip_budget)
        elif key == "general.alignment":
            val = struct.unpack(SCALAR_FORMATS[vtype], _read_exact(stream, struct.calcsize(SCALAR_FORMATS[vtype])))[0]
            if 1 <= val <= 65536 and (val & (val - 1)) == 0:
                alignment = int(val)
            else:
                _add_gguf009("HIGH", "Invalid or non-power-of-two general.alignment", f"general.alignment={val}")
            metadata[key] = int(val)
        elif key == "tokenizer.chat_template" or key.startswith("tokenizer.chat_template."):
            if vtype == 8:
                chat_templates[stored_key] = _read_string(stream)
            else:
                _skip_value(stream, vtype, skip_budget=skip_budget)
        elif key in SUMMARY_META_KEYS:
            if vtype == 8:
                sval = _read_string(stream, max_len=1_000_000)
                metadata[key] = sval[:512]
                if len(sval) > 0:
                    extra_strings[stored_key] = sval
            elif vtype in SCALAR_FORMATS:
                fmt = SCALAR_FORMATS[vtype]
                metadata[key] = struct.unpack(fmt, _read_exact(stream, struct.calcsize(fmt)))[0]
            else:
                _skip_value(stream, vtype, skip_budget=skip_budget)
        elif vtype in (4, 5, 10, 11) and any(key.endswith(suf) for suf in arch_bounds):
            fmt = SCALAR_FORMATS[vtype]
            ival = int(struct.unpack(fmt, _read_exact(stream, struct.calcsize(fmt)))[0])
            for suf, (lo, hi) in arch_bounds.items():
                if key.endswith(suf) and not (lo <= ival <= hi):
                    disp_key = stored_key if len(stored_key) <= 128 else stored_key[:125] + "..."
                    _add_gguf009(
                        "CRITICAL",
                        f"Pathological GGUF architecture parameter `{disp_key}` (CVE-2026-27940 / heap-overflow class)",
                        f"{disp_key}={ival} outside safe bounds [{lo}, {hi}]",
                    )
                    break
        elif vtype == 8 and (
            key.startswith("general.")
            or key.startswith("prompt.")
            or "template" in key.lower()
            or "system" in key.lower()
            or "script" in key.lower()
        ):
            sval = _read_string(stream, max_len=2_000_000)
            extra_strings[stored_key] = sval
        elif vtype == 8:
            if other_str_bytes < MAX_OTHER_STRING_BYTES:
                sval = _read_string(stream, max_len=262_144)
                other_str_bytes += len(sval)
                if len(sval) >= 8:
                    other_scalar_strings[stored_key] = sval
            else:
                other_str_overflow = True
                _skip_value(stream, vtype, skip_budget=skip_budget)
        else:
            _skip_value(stream, vtype, skip_budget=skip_budget)

    if gguf009_omitted:
        structural_anomalies.append(
            (
                "PS-GGUF-009",
                gguf009_omitted_max_sev,
                f"{gguf009_omitted} additional GGUF metadata/alignment anomaly(ies) omitted",
                f"Capped per-entry PS-GGUF-009 findings at MAX_DUP_LIST={MAX_DUP_LIST} (highest omitted severity: {gguf009_omitted_max_sev})",
            )
        )
    if other_str_overflow:
        structural_anomalies.append(
            (
                "PS-GGUF-014",
                "HIGH",
                "Custom GGUF string metadata exceeded inspection budget",
                f"custom_string_bytes>{MAX_OTHER_STRING_BYTES}",
            )
        )

    if kv_key_budget_exceeded:
        structural_anomalies.append(
            (
                "PS-GGUF-016",
                "HIGH",
                "GGUF metadata key aggregate byte budget exceeded",
                f"kv_key_bytes>{MAX_KV_KEY_BYTES} (remaining keys stored as compact labels; duplicate key checks skipped past budget)",
            )
        )

    if dup_kv_keys:
        structural_anomalies.append(
            (
                "PS-GGUF-005",
                "HIGH",
                "Duplicate GGUF metadata keys detected (parser confusion / shadow attack)",
                f"duplicates={dup_kv_keys[:6]}",
            )
        )

    # Parse tensor info directory to compute exact expected EOF & detect memory-corruption exploits
    max_tensor_end = 0
    unknown_types: set[int] = set()
    type_hist: dict[str, int] = {}
    tensor_name_bytes = 0
    tensor_name_budget_exceeded = False
    seen_tensors: set[str] = set()
    dup_tensors: list[str] = []
    overflow_tensors: list[str] = []
    tensor_ranges: list[tuple[int, int, str]] = []
    declared: list[tuple[str, int, int | None]] = []   # (name, offset, byte size or None if unknown)
    unknown_seen = False
    unknown_disrupts_layout = False
    unknown_last_offset: int | None = None

    for tensor_index in range(tensor_count):
        raw_tname = _read_string(stream, max_len=4096)
        if not tensor_name_budget_exceeded:
            tname_nbytes = len(raw_tname.encode("utf-8"))
            if tensor_name_bytes + tname_nbytes > MAX_TENSOR_NAME_BYTES:
                tensor_name_budget_exceeded = True
                tname = f"tensor#{tensor_index}"
            else:
                tensor_name_bytes += tname_nbytes
                tname = raw_tname
                if tname in seen_tensors:
                    if len(dup_tensors) < MAX_DUP_LIST:
                        dup_tensors.append(tname)
                seen_tensors.add(tname)
        else:
            tname = f"tensor#{tensor_index}"

        (n_dims,) = struct.unpack("<I", _read_exact(stream, 4))
        if n_dims == 0 or n_dims > 4:
            if n_dims > 8:
                raise GGUFParseError(f"Abnormal tensor n_dims={n_dims} on `{tname}`")
            structural_anomalies.append(
                (
                    "PS-GGUF-007",
                    "HIGH",
                    f"Abnormal GGUF tensor rank n_dims={n_dims} on `{tname}`",
                    f"tensor={tname}, n_dims={n_dims}",
                )
            )
        dims = struct.unpack(f"<{n_dims}Q", _read_exact(stream, 8 * n_dims)) if n_dims else ()
        ggml_type, offset = struct.unpack("<IQ", _read_exact(stream, 12))

        n_elems = 1
        dim_overflow = False
        for d in dims:
            if d == 0 or d > (1 << 32):
                dim_overflow = True
            n_elems *= d
            if n_elems > (1 << 48):
                dim_overflow = True
                break

        if (dim_overflow or offset > (1 << 50)) and len(overflow_tensors) < MAX_DUP_LIST:
            overflow_tensors.append(f"{tname}(dims={dims}, off={offset})")

        tinfo = GGML_TYPES.get(ggml_type)
        if tinfo is None:
            unknown_types.add(ggml_type)
            unknown_seen = True
            if unknown_last_offset is None or offset > unknown_last_offset:
                unknown_last_offset = offset
            type_name = f"UNKNOWN_{ggml_type}"
            type_hist[type_name] = type_hist.get(type_name, 0) + 1
            max_tensor_end = max(max_tensor_end, offset)
            declared.append((tname, offset, None))
        else:
            if unknown_seen:
                # A known tensor declared after an unknown-size tensor cannot be checked against
                # llama.cpp's running packing offset; later padding still needs scanning.
                unknown_disrupts_layout = True
            type_name, block_size, type_size = tinfo
            type_hist[type_name] = type_hist.get(type_name, 0) + 1
            if not dim_overflow:
                n_blocks = (n_elems + block_size - 1) // block_size
                tensor_bytes = n_blocks * type_size
                end_off = offset + tensor_bytes
                max_tensor_end = max(max_tensor_end, end_off)
                tensor_ranges.append((offset, end_off, tname))
                declared.append((tname, offset, tensor_bytes))
            else:
                declared.append((tname, offset, None))

    if tensor_name_budget_exceeded:
        structural_anomalies.append(
            (
                "PS-GGUF-015",
                "HIGH",
                "GGUF tensor name aggregate byte budget exceeded",
                f"tensor_name_bytes>{MAX_TENSOR_NAME_BYTES} (remaining names stored as compact labels; duplicate tensor checks skipped past budget)",
            )
        )
    if dup_tensors:
        structural_anomalies.append(
            (
                "PS-GGUF-006",
                "HIGH",
                "Duplicate GGUF tensor names detected",
                f"duplicates={dup_tensors[:6]}",
            )
        )
    if overflow_tensors:
        structural_anomalies.append(
            (
                "PS-GGUF-007",
                "CRITICAL",
                "Integer-overflow tensor dimensions or extreme offset (llama.cpp CVE-2026-27940 / heap-overflow class)",
                ", ".join(overflow_tensors[:4]),
            )
        )
    inter_tensor_gaps: list[tuple[int, int]] = []
    padding_regions: list[tuple[int, int]] = []
    if tensor_ranges:
        tensor_ranges.sort(key=lambda x: x[0])
        overlaps = [
            f"{tensor_ranges[k - 1][2]}[{tensor_ranges[k - 1][0]}:{tensor_ranges[k - 1][1]}] overlaps {tensor_ranges[k][2]}[{tensor_ranges[k][0]}:]"
            for k in range(1, len(tensor_ranges))
            if tensor_ranges[k][0] < tensor_ranges[k - 1][1]
        ]
        if overlaps:
            structural_anomalies.append(
                ("PS-GGUF-008", "HIGH", "Overlapping GGUF tensor byte ranges detected", "; ".join(overlaps[:3]))
            )

    # llama.cpp only loads a file whose tensors sit exactly at the running total of their sizes, each
    # padded to `alignment`, in declaration order. Anything else is either broken or room to hide data.
    layout_errors: list[str] = []
    expected: int | None = 0
    for tname, offset, nbytes in declared:
        if expected is not None and offset != expected:
            layout_errors.append(f"{tname}: offset {offset}, llama.cpp expects {expected}")
        expected = None if nbytes is None else _align_up(offset + nbytes, alignment)
    # Scan unused gaps between known tensor ranges while excluding spans owned by unknown-size tensors.
    unknown_offsets = sorted(offset for _tname, offset, nbytes in declared if nbytes is None)
    if tensor_ranges:
        sorted_ranges = sorted(tensor_ranges, key=lambda x: x[0])
        first_known_offset = sorted_ranges[0][0]
        unknown_before_first = bool(unknown_offsets and unknown_offsets[0] < first_known_offset)
        # If an unknown-size tensor precedes the first known tensor, still scan any leading gap
        # strictly before that unknown tensor's offset, then resume after its unchecked span.
        if unknown_before_first and unknown_offsets[0] > 0:
            lead_gap = unknown_offsets[0]
            padding_regions.append((0, lead_gap))
            if lead_gap >= alignment:
                inter_tensor_gaps.append((0, lead_gap))
        gap_prev_end = first_known_offset if unknown_before_first else 0
        for offset, end_off, _tname in sorted_ranges:
            if offset > gap_prev_end:
                idx = bisect.bisect_left(unknown_offsets, gap_prev_end)
                if idx < len(unknown_offsets) and unknown_offsets[idx] < offset:
                    # An unknown-size tensor sits between gap_prev_end and offset: only bytes strictly
                    # before that unknown tensor are padding; bytes from its offset onward are live data.
                    u_off = unknown_offsets[idx]
                    if u_off > gap_prev_end:
                        gap = u_off - gap_prev_end
                        padding_regions.append((gap_prev_end, gap))
                        if gap >= alignment:
                            inter_tensor_gaps.append((gap_prev_end, gap))
                else:
                    gap = offset - gap_prev_end
                    padding_regions.append((gap_prev_end, gap))
                    if gap >= alignment:
                        inter_tensor_gaps.append((gap_prev_end, gap))
            gap_prev_end = max(gap_prev_end, end_off)
        # Include any known padding between the last known tensor and a trailing unknown-size tensor.
        idx = bisect.bisect_left(unknown_offsets, gap_prev_end)
        if idx < len(unknown_offsets) and unknown_offsets[idx] > gap_prev_end:
            gap = unknown_offsets[idx] - gap_prev_end
            padding_regions.append((gap_prev_end, gap))
            if gap >= alignment:
                inter_tensor_gaps.append((gap_prev_end, gap))
    elif unknown_offsets and unknown_offsets[0] > 0:
        gap = unknown_offsets[0]
        padding_regions.append((0, gap))
        if gap >= alignment:
            inter_tensor_gaps.append((0, gap))
    if layout_errors:
        structural_anomalies.append(
            (
                "PS-GGUF-011",
                "HIGH",
                "GGUF tensor layout breaks llama.cpp's packing rule (unused space between tensors)",
                f"{len(layout_errors)} tensor(s), e.g. " + "; ".join(layout_errors[:3]),
            )
        )
    last_known = max(declared, key=lambda d: d[1])[2] is not None if declared else True

    header_end = stream.tell()
    tensor_data_start = _align_up(header_end, alignment)

    if actual_size is None and isinstance(stream, HttpRangeReader):
        actual_size = stream.total_size

    expected_eof: int | None = None
    trailing_bytes: int | None = None
    if unknown_types and not last_known:
        eof_status = "unknown_ggml_type"
    else:
        expected_eof = tensor_data_start + max_tensor_end
        if actual_size is None:
            eof_status = "size_unknown"
        else:
            trailing_bytes = actual_size - expected_eof
            if trailing_bytes < 0:
                eof_status = "truncated"
            elif trailing_bytes > 0:
                eof_status = "trailing_bytes_present"
            else:
                eof_status = "verified"

    # Bounded spans for mid-file unknown-size tensors so signature checks cover them as well as the tail.
    unknown_spans: list[tuple[int, int]] = []
    unknown_spans_capped = False
    if unknown_types and declared:
        all_offsets = sorted({off for _tname, off, _nbytes in declared})
        seen_u_offs: set[int] = set()
        for _tname, u_off, nbytes in declared:
            if nbytes is not None or u_off in seen_u_offs:
                continue
            seen_u_offs.add(u_off)
            nxt_idx = bisect.bisect_right(all_offsets, u_off)
            if nxt_idx < len(all_offsets):
                u_len = all_offsets[nxt_idx] - u_off
                if u_len > 0:
                    if len(unknown_spans) >= 32:
                        unknown_spans_capped = True
                        break
                    unknown_spans.append((u_off, u_len))
    unknown_spans.sort()

    return GGUFInspectResult(
        version=version,
        tensor_count=tensor_count,
        kv_count=kv_count,
        alignment=alignment,
        header_end_offset=header_end,
        tensor_data_start=tensor_data_start,
        expected_eof=expected_eof,
        actual_size=actual_size,
        trailing_bytes=trailing_bytes,
        eof_check_status=eof_status,
        unknown_ggml_types=sorted(unknown_types),
        metadata=metadata,
        chat_templates=chat_templates,
        extra_string_metadata=extra_strings,
        other_scalar_strings=other_scalar_strings,
        tensor_types_histogram=type_hist,
        structural_anomalies=structural_anomalies,
        inter_tensor_gaps=inter_tensor_gaps,
        bytes_fetched=stream.bytes_fetched if isinstance(stream, HttpRangeReader) else None,
        padding_regions=padding_regions,
        unknown_layout_unverified=unknown_disrupts_layout,
        unknown_span_unverified=bool(unknown_types and tensor_ranges) or unknown_spans_capped,
        unknown_last_offset=unknown_last_offset,
        unknown_spans=unknown_spans,
    )


def _inspect_trailing_bytes(
    tail_bytes: bytes,
    total_trailing: int,
    alignment: int,
    location: str,
) -> list[Finding]:
    """Classify unreferenced bytes after GGUF tensor data (ignore benign alignment zero-pad)."""
    findings: list[Finding] = []
    if total_trailing <= 0:
        return findings

    # Benign zero-padding within alignment/page boundary
    if total_trailing <= max(alignment, 4096) and all(b == 0 for b in tail_bytes):
        return findings

    stripped = tail_bytes.lstrip(b"\x00")
    if not stripped:
        if total_trailing > max(alignment, 65536):
            findings.append(
                Finding(
                    rule_id="PS-GGUF-004",
                    category="gguf_trailing_padding",
                    severity="LOW",
                    confidence="MEDIUM",
                    title="Large zero-filled trailing region after GGUF tensor data",
                    location=location,
                    detail=f"Found {total_trailing:,} trailing bytes after expected GGUF EOF (sampled header is zero-filled).",
                    evidence=f"trailing_bytes={total_trailing}",
                    remediation="Inspect with a hex editor or re-verify against the upstream model checksum.",
                    mitre_atlas="AML.T0010",
                    owasp_llm="LLM04:2025 Supply Chain",
                )
            )
        return findings

    matched_magic = find_magic(stripped)

    if matched_magic:
        findings.append(
            Finding(
                rule_id="PS-GGUF-002",
                category="gguf_eof_executable_overlay",
                severity="CRITICAL",
                confidence="HIGH",
                title="Executable or archive payload appended after GGUF EOF",
                location=location,
                detail=f"Found {total_trailing:,} unreferenced trailing bytes containing signature: {matched_magic}.",
                evidence=f"trailing_bytes={total_trailing}, signature={matched_magic}",
                remediation="Do not trust or execute this file. Strip overlays or download from an official verified source.",
                mitre_atlas="AML.T0010",
                owasp_llm="LLM04:2025 Supply Chain",
            )
        )
        return findings

    # Scan printable trailer text for template/script/URL payloads
    text_sample = stripped[:16384].decode("utf-8", errors="replace")
    sub_findings = run_pattern_rules(text_sample, f"{location}:eof_overlay", TEMPLATE_RULES)
    if sub_findings:
        findings.extend(sub_findings)

    entropy = _shannon_entropy(stripped[:8192])
    findings.append(
        Finding(
            rule_id="PS-GGUF-003",
            category="gguf_eof_overlay",
            severity="HIGH" if total_trailing >= 512 or entropy >= 6.8 else "MEDIUM",
            confidence="HIGH",
            title="Unreferenced non-zero data appended after GGUF tensor EOF",
            location=location,
            detail=(
                f"Found {total_trailing:,} non-zero trailing bytes past expected GGUF tensor end "
                f"(Shannon entropy {entropy:.2f}/8.0). Standard GGUF loaders ignore this region."
            ),
            evidence=f"trailing_bytes={total_trailing}, head_hex={stripped[:24].hex()}",
            remediation="Inspect the trailing payload; legitimate GGUFs do not append non-zero data after the last tensor.",
            mitre_atlas="AML.T0010",
            owasp_llm="LLM04:2025 Supply Chain",
        )
    )
    return findings


REGION_CHUNK = 1024 * 1024


def _first_nonzero(reader: Callable[[int, int], bytes], offset: int, length: int, budget: list[int]) -> tuple[int | None, bytes, bool]:
    """Scan [offset, offset+length) for a non-zero byte, reading in chunks and spending from `budget`.

    Returns (absolute offset of first non-zero byte or None, up to 64 KiB of data from there, fully_checked).
    """
    pos, end = offset, offset + length
    while pos < end:
        if budget[0] <= 0:
            return None, b"", False
        want = min(end - pos, REGION_CHUNK, budget[0])
        chunk = reader(pos, want)
        if not chunk:
            return None, b"", False
        budget[0] -= len(chunk)
        stripped = chunk.lstrip(b"\x00")
        if stripped:
            at = pos + (len(chunk) - len(stripped))
            sample = stripped
            if len(sample) < 65536 and at + len(sample) < end and budget[0] > 0:
                try:
                    extra = reader(at + len(sample), min(65536 - len(sample), end - at - len(sample), budget[0]))
                    budget[0] -= len(extra)
                    sample += extra
                except Exception:
                    pass
            return at, sample[:65536], True
        pos += len(chunk)
    return None, b"", True


def _coalesce_padding_windows(
    abs_regions: list[tuple[int, int]],
) -> list[tuple[int, int, list[tuple[int, int]]]]:
    """Merge consecutive sorted padding regions separated by <= REMOTE_PADDING_COALESCE_GAP into bounded windows."""
    windows: list[tuple[int, int, list[tuple[int, int]]]] = []
    for off, ln in sorted(abs_regions):
        if ln <= 0:
            continue
        s, e = off, off + ln
        if windows:
            ws, we, items = windows[-1]
            if s - we <= REMOTE_PADDING_COALESCE_GAP and (max(we, e) - ws) <= REMOTE_PADDING_COALESCE_SPAN:
                items.append((off, ln))
                if e > we:
                    windows[-1] = (ws, e, items)
                continue
        windows.append((s, e, [(off, ln)]))
    return windows


def _emit_padding_finding(
    findings: list[Finding], location: str, abs_off: int, gap_len: int, at: int, sample: bytes
) -> None:
    magic_hit = find_magic(sample)
    findings.append(
        Finding(
            rule_id="PS-GGUF-010",
            category="gguf_inter_tensor_slack_payload",
            severity="CRITICAL" if magic_hit else "HIGH",
            confidence="HIGH",
            title="Hidden non-zero data in GGUF padding (space no tensor uses)",
            location=location,
            detail=(
                f"Found non-zero bytes at offset {at:,} inside a {gap_len:,}-byte unused region"
                + (f" matching {magic_hit}." if magic_hit else ".")
            ),
            evidence=f"gap_offset={abs_off}, gap_bytes={gap_len}, head_hex={sample[:20].hex()}",
            remediation="Quarantine this file; GGUF writers fill padding with zeros.",
            mitre_atlas="AML.T0010",
            owasp_llm="LLM04:2025 Supply Chain",
        )
    )


def analyze_gguf_result(
    result: GGUFInspectResult,
    location: str,
    tail_reader: Callable[[int, int], bytes] | None = None,
    *,
    thorough: bool = True,
) -> list[Finding]:
    """Run all GGUF metadata, chat_template, structural CVE, truncation, and EOF-overlay security checks.

    `thorough` (local files) reads every unused byte; remote scans read the header padding, any abnormal
    gap and the file tail within a byte budget, and say so when that is not everything.
    """
    findings: list[Finding] = []

    for rule_id, sev, title, evidence in result.structural_anomalies:
        findings.append(
            Finding(
                rule_id=rule_id,
                category="gguf_structural_exploit",
                severity=sev,
                confidence="HIGH",
                title=title,
                location=location,
                detail=f"GGUF binary header anomaly detected ({evidence}). Crafted headers can trigger integer overflows or memory corruption in C/C++ loaders.",
                evidence=evidence[:220],
                remediation="Do NOT load this file in llama.cpp, Ollama, or LM Studio. Verify or quarantine immediately.",
                mitre_atlas="AML.T0010",
                owasp_llm="LLM04:2025 Supply Chain",
            )
        )

    if result.eof_check_status == "truncated":
        findings.append(
            Finding(
                rule_id="PS-GGUF-001",
                category="gguf_truncated",
                severity="HIGH",
                confidence="HIGH",
                title="GGUF file is truncated relative to declared tensor directory",
                location=location,
                detail=(
                    f"Actual size ({result.actual_size:,} B) is smaller than expected tensor EOF "
                    f"({result.expected_eof:,} B)."
                ),
                evidence=f"delta={result.trailing_bytes}",
                remediation="Re-download the GGUF and verify its SHA-256 checksum.",
                owasp_llm="LLM04:2025 Supply Chain",
            )
        )
    elif result.eof_check_status == "trailing_bytes_present" and result.expected_eof is not None and result.trailing_bytes:
        if tail_reader is not None:
            budget = [(512 if thorough else 8) * 1024 * 1024]
            try:
                at, sample, complete = _first_nonzero(tail_reader, result.expected_eof, result.trailing_bytes, budget)
            except Exception:
                at, sample, complete = None, b"", False
            if at is not None:
                result.eof_check_status = "overlay_detected"
                findings.extend(_inspect_trailing_bytes(sample, result.trailing_bytes, result.alignment, location))
            elif not complete:
                result.eof_check_status = "trailing_bytes_not_fully_checked"
                findings.append(
                    Finding(
                        rule_id="PS-GGUF-004",
                        category="gguf_trailing_padding",
                        severity="MEDIUM",
                        confidence="HIGH",
                        title="Large region after the GGUF tensor data was only partly checked",
                        location=location,
                        detail=f"{result.trailing_bytes:,} bytes follow the last tensor; the part that was read is zero-filled, the rest was not inspected.",
                        evidence=f"trailing_bytes={result.trailing_bytes}",
                        remediation="Scan the downloaded file locally, or compare its SHA-256 with the upstream release.",
                        mitre_atlas="AML.T0010",
                        owasp_llm="LLM04:2025 Supply Chain",
                    )
                )
            else:
                result.eof_check_status = "verified_with_zero_pad"
                findings.extend(_inspect_trailing_bytes(b"\x00", result.trailing_bytes, result.alignment, location))

    if (
        result.eof_check_status == "unknown_ggml_type"
        and result.unknown_last_offset is not None
        and tail_reader is not None
        and result.actual_size is not None
    ):
        span_start = result.tensor_data_start + result.unknown_last_offset
        span_len = max(0, result.actual_size - span_start)
        if span_len > 0:
            span_budget_max = (16 if thorough else 4) * 1024 * 1024
            budget = [span_budget_max]
            matched_magic: str | None = None
            match_at: int | None = None
            _complete = True
            try:
                at, sample, _complete = _first_nonzero(tail_reader, span_start, span_len, budget)
            except Exception:
                at, sample, _complete = None, b"", False
            if at is not None:
                stripped = sample.lstrip(b"\x00")
                # Require corroboration and only allow 2-byte MZ/#! heuristics when preceded by zero padding.
                allow_short = at != span_start and (at - span_start) >= 16
                hit_res = _corroborated_unknown_tail_magic_at(
                    stripped, window=len(stripped), allow_short_at_zero=allow_short
                )
                if hit_res is not None:
                    matched_magic, rel_off = hit_res
                    match_at = at + rel_off
            # Always inspect the final 64 KiB independently of `_first_nonzero`'s budget so large
            # zero-filled spans cannot starve the EOF overlay check.
            tail_window_incomplete = False
            if not matched_magic and span_len > 64:
                tail_len = min(span_len, 65_536)
                tail_start = result.actual_size - tail_len
                try:
                    tail_bytes = tail_reader(tail_start, tail_len)
                except Exception:
                    tail_bytes = b""
                    tail_window_incomplete = True
                else:
                    if len(tail_bytes) < tail_len:
                        tail_window_incomplete = True
                if tail_bytes:
                    hit_res = _corroborated_unknown_tail_magic_at(
                        tail_bytes, window=len(tail_bytes), allow_short_at_zero=False
                    )
                    if hit_res is not None:
                        matched_magic, rel_off = hit_res
                        match_at = tail_start + rel_off
                    else:
                        zrun = b"\x00" * 256
                        pos = 0
                        checks = 0
                        while pos < len(tail_bytes) and checks < 64:
                            zpos = tail_bytes.find(zrun, pos)
                            if zpos == -1:
                                break
                            nz = zpos + len(zrun)
                            while nz < len(tail_bytes) and tail_bytes[nz] == 0:
                                nz += 1
                            if nz >= len(tail_bytes):
                                break
                            hit_res = _corroborated_unknown_tail_magic_at(
                                tail_bytes[nz:], window=256, allow_short_at_zero=True
                            )
                            if hit_res is not None:
                                matched_magic, rel_off = hit_res
                                match_at = tail_start + nz + rel_off
                                break
                            pos = nz + 1
                            checks += 1
            gap_uninspected = (
                at is not None
                and span_len > 64
                and (at + len(sample)) < (result.actual_size - min(span_len, 65_536))
            )
            if matched_magic and match_at is not None:
                findings.append(
                    Finding(
                        rule_id="PS-GGUF-002",
                        category="gguf_eof_executable_overlay",
                        severity="CRITICAL",
                        confidence="HIGH",
                        title="Executable or archive payload found in unchecked bytes after unknown-size GGUF tensor",
                        location=location,
                        detail=(
                            f"Found executable/archive signature ({matched_magic}) in unchecked bytes after "
                            f"unknown-size tensor offset {span_start:,}; total unchecked span {span_len:,} bytes."
                        ),
                        evidence=f"span_bytes={span_len}, signature={matched_magic}, offset={match_at}",
                        remediation="Do not trust or execute this file. Strip overlays or download from an official verified source.",
                        mitre_atlas="AML.T0010",
                        owasp_llm="LLM04:2025 Supply Chain",
                    )
                )
            elif (at is None and not _complete) or span_len > span_budget_max or tail_window_incomplete or gap_uninspected:
                result.unknown_span_unverified = True

    if result.unknown_spans and tail_reader is None:
        result.unknown_span_unverified = True
    elif result.unknown_spans and tail_reader is not None:
        if len(result.unknown_spans) > 32:
            result.unknown_span_unverified = True
        mid_budget = (4 if thorough else 1) * 1024 * 1024
        for u_rel, u_len in result.unknown_spans[:32]:
            if mid_budget <= 0:
                result.unknown_span_unverified = True
                break
            read_len = min(u_len, 65_536, mid_budget)
            if read_len < u_len:
                result.unknown_span_unverified = True
            abs_u = result.tensor_data_start + u_rel
            try:
                u_bytes = tail_reader(abs_u, read_len)
            except Exception:
                result.unknown_span_unverified = True
                continue
            mid_budget -= len(u_bytes)
            if len(u_bytes) < read_len:
                result.unknown_span_unverified = True
            if not u_bytes:
                continue
            stripped = u_bytes.lstrip(b"\x00")
            if not stripped:
                continue
            zero_lead = len(u_bytes) - len(stripped)
            hit_res = _corroborated_unknown_tail_magic_at(
                stripped, window=len(stripped), allow_short_at_zero=(zero_lead >= 16)
            )
            if hit_res is not None:
                hit, rel_off = hit_res
                exact_off = abs_u + zero_lead + rel_off
                findings.append(
                    Finding(
                        rule_id="PS-GGUF-002",
                        category="gguf_eof_executable_overlay",
                        severity="CRITICAL",
                        confidence="HIGH",
                        title="Executable or archive payload found inside mid-file unknown-size GGUF tensor span",
                        location=location,
                        detail=(
                            f"Found executable/archive signature ({hit}) inside unknown-size tensor span "
                            f"at offset {exact_off:,} (span {u_len:,} bytes)."
                        ),
                        evidence=f"span_bytes={u_len}, signature={hit}, offset={exact_off}",
                        remediation="Do not trust or execute this file. Verify against an official upstream release.",
                        mitre_atlas="AML.T0010",
                        owasp_llm="LLM04:2025 Supply Chain",
                    )
                )
                break

    if result.unknown_ggml_types:
        unknown_blocks_eof = result.eof_check_status == "unknown_ggml_type"
        layout_unverified = result.unknown_layout_unverified
        if unknown_blocks_eof:
            unknown_detail = "The end of the file could not be verified."
        elif layout_unverified:
            unknown_detail = (
                "Layout verification after unknown-size tensors could not be completed; "
                "padding gaps between known tensor ranges were still scanned."
            )
        else:
            unknown_detail = (
                "Layout and end-of-file checks ran from known tensors; unknown-type tensor spans could not be fully sized."
                if result.unknown_span_unverified
                else "Layout and end-of-file checks still ran from the known tensors."
            )
        findings.append(
            Finding(
                rule_id="PS-GGUF-012",
                category="gguf_unknown_tensor_type",
                # MEDIUM when it stops the end-of-file check or disrupts llama.cpp's packing chain:
                # an unverifiable tail/layout is exactly where appended or hidden payloads sit.
                severity="MEDIUM" if unknown_blocks_eof or layout_unverified else "INFO",
                confidence="HIGH",
                title="GGUF uses tensor type(s) this scanner does not know",
                location=location,
                detail=f"Tensor type id(s) {result.unknown_ggml_types} are not in Patriot Shield's ggml table. " + unknown_detail,
                evidence=f"unknown_types={result.unknown_ggml_types}",
                remediation="Make sure your loader supports these types; verify the file's SHA-256 with its publisher.",
            )
        )
        if layout_unverified or result.unknown_span_unverified:
            findings.append(
                Finding(
                    rule_id="PS-GGUF-013",
                    category="gguf_padding_unchecked",
                    severity="MEDIUM",
                    confidence="HIGH",
                    title="Unknown GGUF tensor types leave padding spans unchecked",
                    location=location,
                    detail="Unknown-size tensor(s) interrupt llama.cpp's packing chain, so spans covered by "
                    "those tensors could not be verified; gaps between known tensor ranges were still scanned.",
                    evidence=f"unknown_types={result.unknown_ggml_types}",
                    remediation="Scan with a loader/version that supports these tensor types, or inspect the file locally with full type support.",
                    mitre_atlas="AML.T0010",
                    owasp_llm="LLM04:2025 Supply Chain",
                )
            )

    # Every unused byte inside the file must be zero: header padding and the padding between tensors.
    if tail_reader is not None:
        regions = [(result.header_end_offset, result.tensor_data_start - result.header_end_offset)]
        unchecked_regions = 0
        budget = [(256 if thorough else 16) * 1024 * 1024]
        coalesced_windows: list[tuple[int, int, list[tuple[int, int]]]] = []
        if thorough:
            regions += [(result.tensor_data_start + off, ln) for off, ln in result.padding_regions]
        else:
            # Prioritize gaps >= alignment, then remaining sub-alignment padding regions.
            gap_items: list[tuple[int, int]] = []
            sub_items: list[tuple[int, int]] = []
            seen_pad: set[tuple[int, int]] = set()
            for item in result.inter_tensor_gaps:
                if item not in seen_pad:
                    seen_pad.add(item)
                    gap_items.append(item)
            for item in result.padding_regions:
                if item not in seen_pad:
                    seen_pad.add(item)
                    sub_items.append(item)
            ordered = gap_items + sub_items
            if len(ordered) <= REMOTE_PADDING_COALESCE_THRESHOLD:
                regions += [(result.tensor_data_start + off, ln) for off, ln in ordered]
            else:
                gap_windows = _coalesce_padding_windows([(result.tensor_data_start + off, ln) for off, ln in gap_items])
                pad_windows = _coalesce_padding_windows([(result.tensor_data_start + off, ln) for off, ln in sub_items])
                windows = gap_windows + pad_windows
                coalesced_windows = windows[:MAX_REMOTE_PADDING_REGIONS]
                unchecked_regions = sum(len(items) for _, _, items in windows[MAX_REMOTE_PADDING_REGIONS:])
        padding_findings_emitted = 0
        extra_nonzero_regions = 0
        max_omitted_pad_sev = "HIGH"
        omitted_pad_magic: str | None = None

        def _record_pad_hit(abs_off: int, gap_len: int, at: int, sample: bytes) -> None:
            nonlocal padding_findings_emitted, extra_nonzero_regions, max_omitted_pad_sev, omitted_pad_magic
            if padding_findings_emitted < MAX_PADDING_FINDINGS:
                _emit_padding_finding(findings, location, abs_off, gap_len, at, sample)
                padding_findings_emitted += 1
            else:
                extra_nonzero_regions += 1
                magic_hit = find_magic(sample)
                if magic_hit:
                    max_omitted_pad_sev = "CRITICAL"
                    if omitted_pad_magic is None:
                        omitted_pad_magic = magic_hit

        for abs_off, gap_len in regions:
            if gap_len <= 0:
                continue
            try:
                at, sample, complete = _first_nonzero(tail_reader, abs_off, gap_len, budget)
            except Exception:
                at, sample, complete = None, b"", False
            if not complete:
                unchecked_regions += 1
            if at is None:
                continue
            _record_pad_hit(abs_off, gap_len, at, sample)
        for ws, we, items in coalesced_windows:
            if len(items) == 1:
                abs_off, gap_len = items[0]
                try:
                    at, sample, complete = _first_nonzero(tail_reader, abs_off, gap_len, budget)
                except Exception:
                    at, sample, complete = None, b"", False
                if not complete:
                    unchecked_regions += 1
                if at is not None:
                    _record_pad_hit(abs_off, gap_len, at, sample)
                continue
            span_len = we - ws
            if budget[0] < span_len:
                unchecked_regions += len(items)
                continue
            try:
                chunk = tail_reader(ws, span_len)
            except Exception:
                unchecked_regions += len(items)
                continue
            budget[0] -= len(chunk)
            if len(chunk) < span_len:
                unchecked_regions += len(items)
                continue
            for abs_off, gap_len in items:
                sub = chunk[abs_off - ws : abs_off - ws + gap_len]
                stripped = sub.lstrip(b"\x00")
                if stripped:
                    at = abs_off + (gap_len - len(stripped))
                    _record_pad_hit(abs_off, gap_len, at, stripped[:256])
        if extra_nonzero_regions:
            detail_extra = (
                f"Capped per-region padding findings at MAX_PADDING_FINDINGS={MAX_PADDING_FINDINGS}; "
                f"{extra_nonzero_regions} additional region(s) contained non-zero bytes "
                f"(highest omitted severity: {max_omitted_pad_sev}"
                + (f", matching {omitted_pad_magic}" if omitted_pad_magic else "")
                + ")."
            )
            findings.append(
                Finding(
                    rule_id="PS-GGUF-010",
                    category="gguf_inter_tensor_slack_payload",
                    severity=max_omitted_pad_sev,
                    confidence="HIGH",
                    title=f"{extra_nonzero_regions} additional non-zero GGUF padding region(s) omitted",
                    location=location,
                    detail=detail_extra,
                    remediation="Quarantine this file; GGUF writers fill padding with zeros.",
                    mitre_atlas="AML.T0010",
                    owasp_llm="LLM04:2025 Supply Chain",
                )
            )
        if unchecked_regions:
            findings.append(
                Finding(
                    rule_id="PS-GGUF-013",
                    category="gguf_padding_unchecked",
                    severity="MEDIUM",
                    confidence="HIGH",
                    title="Some unused regions of the GGUF file could not be read",
                    location=location,
                    detail=f"{unchecked_regions} padding region(s) were not fully read (read error, byte budget, or remote window cap), "
                    "so hidden data there was not ruled out.",
                    remediation="Scan the downloaded file locally to check every padding byte.",
                    mitre_atlas="AML.T0010",
                    owasp_llm="LLM04:2025 Supply Chain",
                )
            )

    # Scan all chat templates (regex + structural Jinja anti-obfuscation + Unicode smuggling)
    for key, tmpl in result.chat_templates.items():
        loc = f"{location}:{key}"
        findings.extend(run_pattern_rules(tmpl, loc, TEMPLATE_RULES))
        j_findings = scan_jinja_template_structural(tmpl, loc)
        seen_ids = {f.rule_id for f in findings if f.location == loc}
        findings.extend(f for f in j_findings if f.rule_id not in seen_ids)
        findings.extend(check_hidden_unicode(tmpl, loc))

    # Scan extra string metadata for hidden templates / injection / URLs
    for key, val in result.extra_string_metadata.items():
        if key in ("general.source.url", "general.base_model.0.repo_url", "general.license"):
            continue
        loc = f"{location}:{key}"
        # Skip PS-TPL-009 (generic external URL) on standard GGUF URL/link/description metadata fields
        skip_generic_url = (
            key == "general.description"
            or key.endswith((".url", ".link", ".repo_url", ".license.link"))
        )
        rules = tuple(r for r in TEMPLATE_RULES if not (skip_generic_url and r.rule_id == "PS-TPL-009"))
        findings.extend(run_pattern_rules(val, loc, rules))
        findings.extend(check_hidden_unicode(val, loc))

    # Scan arbitrary custom scalar string metadata for high-confidence CRITICAL threats
    strict_scalar_rules = tuple(
        r for r in TEMPLATE_RULES if r.rule_id in ("PS-TPL-001", "PS-TPL-002", "PS-TPL-003", "PS-TPL-004", "PS-TPL-005", "PS-TPL-007")
    )
    for key, val in result.other_scalar_strings.items():
        loc = f"{location}:{key}"
        findings.extend(run_pattern_rules(val, loc, strict_scalar_rules))
        findings.extend(check_hidden_unicode(val, loc))

    return findings


def scan_local_gguf(path: Path) -> tuple[GGUFInspectResult | None, list[Finding]]:
    """Inspect a local GGUF file without reading its tensor payload."""
    findings: list[Finding] = []
    size = path.stat().st_size
    try:
        with path.open("rb") as f:
            result = parse_gguf_stream(f, actual_size=size)

            def _read_tail(offset: int, length: int) -> bytes:
                f.seek(offset)
                return f.read(length)

            findings.extend(analyze_gguf_result(result, path.name, tail_reader=_read_tail))
            return result, findings
    except GGUFParseError as exc:
        findings.append(
            Finding(
                rule_id="PS-GGUF-000",
                category="gguf_malformed",
                severity="HIGH",
                confidence="HIGH",
                title="Malformed or resource-abusive GGUF header",
                location=path.name,
                detail=str(exc),
                remediation="Do not load this file; verify integrity or report malformed artifact.",
                owasp_llm="LLM04:2025 Supply Chain",
            )
        )
        return None, findings


def scan_remote_gguf(
    url: str,
    location: str,
    *,
    expected_size: int | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[GGUFInspectResult | None, list[Finding]]:
    """Inspect a remote GGUF over HTTP Range without downloading the weights."""
    findings: list[Finding] = []
    reader = HttpRangeReader(url, headers=headers)
    if expected_size is not None:
        reader.total_size = expected_size
    try:
        result = parse_gguf_stream(reader, actual_size=expected_size)
        findings.extend(analyze_gguf_result(result, location, tail_reader=reader.read_range, thorough=False))
        return result, findings
    except GGUFParseError as exc:
        findings.append(
            Finding(
                rule_id="PS-GGUF-000",
                category="gguf_remote_parse_error",
                severity="HIGH",
                confidence="MEDIUM",
                title="Failed to parse remote GGUF header cleanly",
                location=location,
                detail=str(exc),
                remediation="Check network reachability or inspect the file locally.",
                owasp_llm="LLM04:2025 Supply Chain",
            )
        )
        return None, findings
