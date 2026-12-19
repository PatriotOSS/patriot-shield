"""Static, zero-execution Pickle / PyTorch / NumPy opcode tracer and weights_only allowlist."""

from __future__ import annotations

import ast
import contextlib
import hashlib
import io
from pathlib import Path
import pickletools
import re
import reprlib
import struct
from typing import Any
import zipfile

from .schema import Finding

MAX_PICKLE_SCAN_BYTES = 64 * 1024 * 1024    # 64 MiB of pickle opcodes per file or member
MAX_PICKLE_OPS = 2_000_000                  # cap CPU work on 1-byte opcode floods
MAX_PICKLE_STACK = 262_144                  # cap virtual stack depth on stack bombs
MAX_PICKLE_NESTING = 3
MAX_ZIP_ENTRIES = 10_000
SNIFF_SAMPLE_BYTES = 64 * 1024            # bounded prefix used to sniff protocol 0/1 pickle streams
MAX_PICKLE_SYMBOL_LEN = 256                 # cap stored/reported global symbol length
MAX_PICKLE_EVIDENCE_ITEMS = 64              # cap stored/reported unique symbols per category
MAX_NESTED_PICKLES = 2048                   # cap queued unique nested pickle blobs per stream
MAX_NESTED_TOTAL_BYTES = MAX_PICKLE_SCAN_BYTES
MAX_NESTED_FINDINGS = 32                    # cap emitted findings from nested pickles / nested ZIPs
MAX_TUPLE_TRACK = 8                         # cap tracked tuple width for BINPERSID storage tuples

_SEV_RANK = {"INFO": 0, "LOW": 1, "MEDIUM": 2, "HIGH": 3, "CRITICAL": 4}


def _check_trailing_zip(f: Any, size: int | None = None) -> tuple[bool, str | None]:
    """Check if a seekable stream contains a trailing ZIP archive, returning (is_zip, read_error).

    Reads the final EOCD window directly before calling `zipfile.is_zipfile()` so I/O, HTTP Range,
    and read-budget errors are surfaced instead of silently returning False.
    """
    try:
        pos = f.tell()
    except Exception as exc:
        return False, str(exc)
    try:
        total = size
        if total is None:
            f.seek(0, io.SEEK_END)
            total = int(f.tell())
        if total < 22:
            return False, None
        tail_start = max(0, total - 65_558)
        want = total - tail_start
        f.seek(tail_start)
        tail = f.read(want)
        if len(tail) < want:
            return False, f"short read while reading trailing ZIP window ({len(tail)}/{want} bytes)"
        if b"PK\x05\x06" not in tail and b"PK\x06\x06" not in tail:
            return False, None
        f.seek(0)
        return bool(zipfile.is_zipfile(f)), None
    except Exception as exc:
        return False, str(exc)
    finally:
        try:
            f.seek(pos)
        except Exception:
            pass


def _is_trailing_zip(f: Any) -> bool:
    """Return True if a seekable stream contains a valid ZIP archive (e.g. prepended-pickle/ZIP polyglot)."""
    return _check_trailing_zip(f)[0]

_SAFE_REPR = reprlib.Repr()
_SAFE_REPR.maxtuple = 4
_SAFE_REPR.maxlist = 4
_SAFE_REPR.maxdict = 4
_SAFE_REPR.maxstring = 40
_SAFE_REPR.maxother = 40
_SAFE_REPR.maxlevel = 2

DANGEROUS_PICKLE_MODULES = {
    "os", "posix", "nt", "subprocess", "sys", "builtins", "__builtin__",
    "importlib", "runpy", "ctypes", "socket", "urllib", "requests", "http",
    "webbrowser", "shutil", "marshal", "types", "pty", "commands", "pipes",
    "operator", "_operator", "codecs", "pip", "asyncio", "multiprocessing",
    "pdb", "bdb", "timeit", "doctest", "pydoc", "antigravity", "code", "codeop",
    "distutils", "xmlrpc", "gc", "inspect", "signal", "threading", "ssl", "ftplib",
    "functools", "pickle", "_pickle", "dill", "cloudpickle",
}
DANGEROUS_PICKLE_CALLABLES = {
    "eval", "exec", "compile", "__import__", "system", "popen", "Popen",
    "run", "call", "check_output", "check_call", "spawn", "execv", "execve",
    "attrgetter", "methodcaller", "itemgetter", "import_module", "urlopen", "open",
    "CodeType", "FunctionType", "loads", "load", "getattr", "setattr", "delattr", "locate", "debug_script",
    "partial", "reduce", "__subclasses__", "__globals__", "__builtins__",
}


def _torch_safe_globals() -> frozenset[str]:
    names = {
        "torch.Size", "torch.Tensor", "torch.device", "torch.nn.parameter.Parameter",
        "torch.serialization._get_layout", "torch._tensor._rebuild_from_type_v2",
        "torch.storage.TypedStorage", "torch.storage.UntypedStorage",
        "torch.per_channel_affine", "torch.per_channel_affine_float_qparams", "torch.per_channel_symmetric",
        "torch.per_tensor_affine", "torch.per_tensor_symmetric",
    }
    names |= {f"torch._utils._rebuild_{n}" for n in (
        "tensor", "tensor_v2", "tensor_v3", "parameter", "parameter_with_state", "qtensor", "sparse_tensor",
        "nested_tensor", "wrapper_subclass", "meta_tensor_no_storage", "device_tensor_from_numpy",
        "device_tensor_from_cpu_tensor",
    )}
    kinds = ("BFloat16", "Bool", "Byte", "Char", "ComplexDouble", "ComplexFloat", "Double", "Float", "Half", "Int", "Long", "Short")
    for k in kinds:
        names |= {f"torch.{k}Storage", f"torch.cuda.{k}Storage"}
    for k in ("QInt32", "QInt8", "QUInt2x4", "QUInt4x2", "QUInt8"):
        names.add(f"torch.{k}Storage")
    for k in ("BFloat16", "Bool", "Byte", "Char", "Double", "Float", "Half", "Int", "Long", "Short"):
        names |= {f"torch.{k}Tensor", f"torch.cuda.{k}Tensor"}
        if k != "Bool":
            names |= {f"torch.sparse.{k}Tensor", f"torch.cuda.sparse.{k}Tensor"}
    names |= {f"torch.{d}" for d in (
        "bfloat16", "bool", "complex128", "complex32", "complex64", "float16", "float32", "float64",
        "float8_e4m3fn", "float8_e4m3fnuz", "float8_e5m2", "float8_e5m2fnuz", "float8_e8m0fnu",
        "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64", "qint32", "qint8", "quint2x4", "quint4x2", "quint8",
        "bits16", "bits1x8", "bits2x4", "bits4x2", "bits8",
        *(f"int{i}" for i in range(1, 8)), *(f"uint{i}" for i in range(1, 8)),
    )}
    return frozenset(names)


# Exact structural allowlist: PyTorch's weights_only=True globals (torch 2.7) plus plain NumPy array and
# container rebuilders. Names must match exactly; a name that only starts with an allowed one is not allowed.
SAFE_PICKLE_GLOBALS = _torch_safe_globals() | frozenset({
    "collections.OrderedDict", "collections.Counter", "collections.defaultdict", "collections.deque",
    "_codecs.encode",
    "numpy.core.multiarray._reconstruct", "numpy._core.multiarray._reconstruct",
    "numpy.core.multiarray.scalar", "numpy._core.multiarray.scalar",
    "numpy.ndarray", "numpy.dtype",
    "builtins.set", "builtins.frozenset", "builtins.slice", "builtins.complex", "builtins.bytearray",
    "builtins.bytes", "builtins.range", "builtins.dict", "builtins.list", "builtins.tuple", "builtins.str",
    "builtins.int", "builtins.float", "builtins.bool", "builtins.object",
})
# Python 3 writes protocol 0-2 pickles with Python 2 names (range -> __builtin__.xrange and so on).
SAFE_PICKLE_GLOBALS |= frozenset(f"__builtin__.{n}" for n in (
    "set", "frozenset", "slice", "complex", "bytearray", "xrange", "range", "unicode", "str", "bytes",
    "int", "long", "float", "bool", "object", "dict", "list", "tuple",
))
# Kept for anyone importing the old name.
SAFE_PICKLE_ALLOWLIST_PREFIXES = tuple(sorted(SAFE_PICKLE_GLOBALS))


def _is_allowlisted_pickle_global(fq: str) -> bool:
    return fq in SAFE_PICKLE_GLOBALS or fq.startswith("numpy.dtypes.") and fq.count(".") == 2 and fq.endswith("DType")


class _Mark:
    """Stack sentinel pushed by MARK."""


class _Opaque:
    """A value the scanner does not model (the result of a call, a container, ...)."""


_MARK = _Mark()
_OPAQUE = _Opaque()
_STRING_OPS = {"SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "UNICODE", "STRING", "BINSTRING", "SHORT_BINSTRING"}
_BYTES_OPS = {"SHORT_BINBYTES", "BINBYTES", "BINBYTES8", "BYTEARRAY8"}
_INT_OPS = {"INT", "BININT", "BININT1", "BININT2", "LONG", "LONG1", "LONG4"}
_CONST_OPS = {"NONE": None, "NEWTRUE": True, "NEWFALSE": False}
_KEEP_FIRST_OPS = {"BUILD", "SETITEM", "SETITEMS", "APPEND", "APPENDS", "ADDITEMS"}


def _is_pickle_start(data: bytes) -> bool:
    return len(data) >= 2 and data[0] == 0x80 and data[1] in (2, 3, 4, 5)


_PICKLE_ACTION_OPS = {"GLOBAL", "STACK_GLOBAL", "INST", "OBJ", "REDUCE", "NEWOBJ", "NEWOBJ_EX", "BUILD", "STOP"}

_LENGTH_LITERAL_TRUNC_RE = re.compile(
    r"expected (\d+) bytes in a (unicodestring4|unicodestring8|unicodestring1|string4|string1|"
    r"bytes4|bytes8|bytearray8|bytes1), but only (\d+) remain"
)

_NEWLINE_LITERAL_TRUNC_RE = re.compile(
    r"no newline found when trying to read (unicodestringnl|stringnl)"
)

_LITERAL_DESC_INFO = {
    "unicodestring4": (b"X", 4, True),
    "unicodestring8": (b"\x8d", 8, True),
    "unicodestring1": (b"\x8c", 1, True),
    "string4": (b"T", 4, False),
    "string1": (b"U", 1, False),
    "bytes4": (b"B", 4, False),
    "bytes8": (b"\x8e", 8, False),
    "bytearray8": (b"\x96", 8, False),
    "bytes1": (b"C", 1, False),
}


def _cap_symbol(text: str, limit: int = MAX_PICKLE_SYMBOL_LEN) -> str:
    if len(text) <= limit:
        return text
    suffix = f"...({len(text)}c)"
    keep = max(0, limit - len(suffix))
    return text[:keep] + suffix


def _append_bounded(items: list[str], seen: set[str], value: str, cap: int = MAX_PICKLE_EVIDENCE_ITEMS) -> None:
    if value in seen or len(items) >= cap:
        return
    seen.add(value)
    items.append(value)


def _has_explicit_pickle_header(head: bytes) -> bool:
    """True only for explicit binary protocol 2-5 pickle headers (avoids matching plain text starting with 'c')."""
    return len(head) >= 2 and head[0] == 0x80 and head[1] in (2, 3, 4, 5)


def _is_trivial_pure_data_pickle(pmeta: dict[str, Any], pfindings: list[Finding]) -> bool:
    """True when a trace decoded <=2 opcodes with no non-PS-PKL-003 findings, imports, exec ops, or stream errors."""
    return (
        not any(f.rule_id != "PS-PKL-003" for f in pfindings)
        and not pmeta.get("imports")
        and int(pmeta.get("exec_ops", 0)) == 0
        and not pmeta.get("broken_stream")
        and int(pmeta.get("opcodes", 0)) <= 2
    )


def _confirmed_pickle_trace(
    pmeta: dict[str, Any], pfindings: list[Finding], *, allow_bare_global: bool = False
) -> bool:
    """True when a full opcode trace confirms a real pickle rather than a heuristic prefix hit."""
    if any(
        f.rule_id in ("PS-PKL-001", "PS-PKL-004", "PS-PKL-012")
        or (
            f.rule_id == "PS-PKL-009"
            and f.category != "pickle_io_error"
            and (f.category != "pickle_partially_scanned" or int(pmeta.get("opcodes", 0)) >= 1)
        )
        for f in pfindings
    ):
        return True
    if any(f.rule_id in ("PS-PKL-002", "PS-PKL-006") for f in pfindings):
        if (
            not pmeta.get("broken_stream")
            or (pmeta.get("stack_valid", True) and int(pmeta.get("opcodes", 0)) >= 2)
            or int(pmeta.get("exec_ops", 0)) >= 1
            or bool(pmeta.get("imports"))
        ):
            return True
    if any(f.rule_id == "PS-PKL-007" for f in pfindings):
        if (
            not pmeta.get("broken_stream")
            or int(pmeta.get("exec_ops", 0)) >= 1
            or bool(pmeta.get("imports"))
        ):
            return True
    if int(pmeta.get("exec_ops", 0)) >= 1:
        return True
    if not pmeta.get("broken_stream") and pmeta.get("stack_valid", True) and int(pmeta.get("opcodes", 0)) >= 2:
        # Bare 2-opcode non-dangerous GLOBAL + STOP matches plain text lines (e.g. .gitignore, word lists).
        if not allow_bare_global and int(pmeta.get("opcodes", 0)) == 2 and pmeta.get("imports"):
            return False
        return True
    return False


def _truncated_length_literal(exc: Exception, sample: bytes | None = None, ops: int = 0) -> bool:
    """True when genops stopped inside a valid length-prefixed literal larger than the sniff sample.

    Only applies when `sample` actually reached `SNIFF_SAMPLE_BYTES`; shorter inputs are complete
    and must not be misclassified by a truncated-prefix heuristic. For a first-opcode unicode
    literal, validate with surrogatepass to match CPython's unpickler. Also covers LONG4 (`\\x8b`).
    """
    if sample is None or len(sample) < SNIFF_SAMPLE_BYTES:
        return False
    msg = str(exc)
    if "not enough data in stream to read long4" in msg:
        if sample[:1] == b"\x8b" and len(sample) >= 5:
            (declared_i,) = struct.unpack("<i", sample[1:5])
            return 0 < abs(declared_i) <= MAX_PICKLE_SCAN_BYTES
        return ops > 0
    m = _LENGTH_LITERAL_TRUNC_RE.search(msg)
    if not m:
        return False
    declared, descriptor, remaining = int(m.group(1)), m.group(2), int(m.group(3))
    if not (0 < declared <= MAX_PICKLE_SCAN_BYTES and declared > remaining):
        return False
    info = _LITERAL_DESC_INFO.get(descriptor)
    if info:
        code, header_len, unicode_literal = info
        if sample[:1] == code and len(sample) >= 1 + header_len:
            payload = sample[1 + header_len :]
            if unicode_literal:
                # A truncated sample may cut a multi-byte UTF-8 sequence; trim up to 3 bytes.
                for trim in range(4):
                    try:
                        payload[: len(payload) - trim].decode("utf-8", errors="surrogatepass")
                        return True
                    except UnicodeDecodeError:
                        continue
                return False
    return True


def _plausible_newline_literal_prefix(payload: bytes) -> bool:
    """Reject binary data that merely starts with `V`/`S` and has no newline in the sample.

    Protocol 0 raw-unicode-escape/STRING literals consist of printable text, escapes, tabs or
    raw Latin-1 bytes; NUL and other control bytes are not valid literal content.
    """
    if not payload:
        return False
    return all(b == 9 or b >= 32 for b in payload)


def _truncated_newline_literal(
    exc: Exception, sample: bytes | None = None, ops: int = 0, *, strict_text: bool = True
) -> bool:
    """True when genops stopped inside a protocol 0 STRING/UNICODE/FLOAT/INT/LONG literal beyond the sniff sample."""
    if sample is None or len(sample) < SNIFF_SAMPLE_BYTES:
        return False
    m = _NEWLINE_LITERAL_TRUNC_RE.search(str(exc))
    if not m:
        return False
    descriptor = m.group(1)
    if descriptor == "unicodestringnl":
        if sample[:1] == b"V":
            return _plausible_newline_literal_prefix(sample[1:]) if strict_text else bool(sample[1:])
        # Prefix mismatch is only a continuation (error occurred after valid ops), not raw text.
        return ops > 0
    if descriptor == "stringnl":
        if sample[:1] == b"S":
            if len(sample) < 2 or sample[1:2] not in (b"'", b'"'):
                return False
            return _plausible_newline_literal_prefix(sample[2:]) if strict_text else True
        if sample[:1] in (b"F", b"I", b"L"):
            prefix = sample[1:64]
            return bool(prefix) and all(b in b"0123456789+-eE.L" for b in prefix)
        # GLOBAL/INST also report `stringnl`; a first-opcode INST/GLOBAL error has ops == 0 and
        # must not turn ordinary Python source into a disguised pickle.
        return ops > 0
    return True


_ZLIB_PREFIXES = (b"\x78\x01", b"\x78\x5e", b"\x78\x9c", b"\x78\xda")
_COMPRESSED_PICKLE_PREFIXES = (b"ZF", b"\xfd7zXZ", b"BZh", b"\x1f\x8b", b"\x28\xb5\x2f\xfd")


def _advance_pickle_stack(op: Any, depth: int, marks: list[int]) -> tuple[bool, int]:
    """Validate and advance a lightweight frame- and memo-aware operand stack depth for one opcode."""
    oname = op.name
    base = marks[-1] if marks else 0
    avail = depth - base
    if oname == "MARK":
        marks.append(depth)
        return True, depth
    if oname == "POP":
        if marks and depth == marks[-1]:
            marks.pop()
            return True, depth
        if avail >= 1:
            return True, depth - 1
        return False, depth
    if oname == "POP_MARK":
        if not marks:
            return False, depth
        return True, marks.pop()
    if oname in ("PUT", "BINPUT", "LONG_BINPUT", "MEMOIZE"):
        return (avail >= 1), depth
    before = [s.name for s in op.stack_before]
    if "mark" in before:
        if not marks:
            return False, depth
        if oname == "OBJ" and depth <= marks[-1]:
            return False, depth
        mark_depth = marks.pop()
        pre = before.index("mark")
        prev_base = marks[-1] if marks else 0
        if mark_depth - prev_base < pre:
            return False, depth
        return True, mark_depth - pre + len(op.stack_after)
    need = len(before)
    if avail < need:
        return False, depth
    return True, depth - need + len(op.stack_after)


def _sniff_pickle_ops(
    head: bytes,
    *,
    max_ops: int = 4096,
    strict_text: bool = True,
    require_action: bool = False,
    _tail_depth: int = 0,
) -> tuple[bool, int]:
    """Validate pickle framing with lightweight stack/memo simulation and return (matched, ops_seen)."""
    if max_ops <= 0:
        return False, 0
    if _has_explicit_pickle_header(head):
        return True, 1
    depth = 0
    marks: list[int] = []
    memo_keys: set[Any] = set()
    ops = 0
    saw_action = False
    saw_global = False
    saw_exec = False
    saw_dangerous_global = False
    try:
        for op, arg, _pos in pickletools.genops(io.BytesIO(head)):
            ops += 1
            oname = op.name
            depth_before = depth
            ok, depth = _advance_pickle_stack(op, depth, marks)
            if not ok:
                return (saw_exec or saw_dangerous_global), ops
            if oname in ("PUT", "BINPUT", "LONG_BINPUT"):
                memo_keys.add(arg)
            elif oname == "MEMOIZE":
                memo_keys.add(len(memo_keys))
            elif oname in ("GET", "BINGET", "LONG_BINGET"):
                if arg not in memo_keys:
                    return (saw_exec or saw_dangerous_global), ops
            if oname in ("GLOBAL", "INST"):
                mod, _, attr = str(arg or "").partition(" ")
                if (
                    not mod
                    or not attr
                    or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]*", mod)
                    or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]*", attr)
                ):
                    return (saw_exec or saw_dangerous_global), ops
                saw_action = True
                if oname == "GLOBAL":
                    saw_global = True
                else:
                    saw_exec = True
                root = mod.split(".", 1)[0].lower()
                if root in DANGEROUS_PICKLE_MODULES or attr in DANGEROUS_PICKLE_CALLABLES:
                    saw_dangerous_global = True
            elif oname in ("STACK_GLOBAL", "OBJ", "REDUCE", "NEWOBJ", "NEWOBJ_EX", "BUILD"):
                saw_action = True
                saw_exec = True
            if oname == "STOP":
                if not (ops >= 2 and depth_before >= 1 and (not require_action or saw_action)):
                    return False, ops
                if strict_text and not saw_exec and not saw_dangerous_global:
                    if ops == 2 and saw_global:
                        return False, ops
                    if _pos + 1 < len(head):
                        tail = head[_pos + 1 :]
                        if not _is_pickle_start(tail) and not tail.startswith(b"PK\x03\x04"):
                            if _tail_depth >= 4:
                                return False, ops
                            remaining = max_ops - ops
                            if remaining <= 0:
                                return True, ops
                            tail_matched, tail_ops = _sniff_pickle_ops(
                                tail,
                                max_ops=remaining,
                                strict_text=True,
                                require_action=require_action,
                                _tail_depth=_tail_depth + 1,
                            )
                            ops += tail_ops
                            if not tail_matched:
                                return False, ops
                return True, ops
            if ops >= max_ops:
                return True, ops
    except Exception as exc:
        matched = (
            saw_exec
            or saw_dangerous_global
            or ops >= 64
            or _truncated_length_literal(exc, head, ops)
            or _truncated_newline_literal(exc, head, ops, strict_text=strict_text)
        )
        return matched, ops
    return (saw_exec or saw_dangerous_global), ops


def _parses_as_pickle(sample: bytes, *, _ops_budget: list[int] | None = None) -> bool:
    """True if `sample` decodes as a stack-valid pickle opcode stream."""
    if _is_pickle_start(sample):
        return True
    max_ops = 4096
    if _ops_budget is not None:
        if _ops_budget[0] <= 0:
            return False
        max_ops = min(max_ops, _ops_budget[0])
    matched, ops = _sniff_pickle_ops(sample, max_ops=max_ops, strict_text=False)
    if _ops_budget is not None:
        _ops_budget[0] -= ops
    return matched


class _ScanLimit(Exception):
    """Raised when a pickle runs past MAX_PICKLE_SCAN_BYTES or MAX_PICKLE_OPS."""


class _CappedReader:
    """Gives pickletools.genops at most `limit` bytes of a stream with zero overlapping rereads."""

    def __init__(self, stream: Any, limit: int) -> None:
        self.stream = stream
        self.limit = max(0, int(limit))
        self._buf = bytearray()
        self._base = 0
        self._pos = 0
        self._eof = False

    @property
    def used(self) -> int:
        return self._pos

    def _raw_end(self) -> int:
        return self._base + len(self._buf)

    def _fill_to(self, target_end: int) -> None:
        need_end = min(target_end, self.limit + 1)
        while self._raw_end() < need_end and not self._eof:
            chunk = self.stream.read(need_end - self._raw_end())
            if not chunk:
                self._eof = True
                break
            self._buf.extend(chunk)

    def _maybe_trim(self) -> None:
        drop = self._pos - self._base
        if drop > 65_536:
            del self._buf[:drop]
            self._base = self._pos

    def read(self, n: int = -1) -> bytes:
        pos = self._pos
        rem = self.limit - pos + 1
        if rem <= 0:
            raise _ScanLimit()
        want = rem if (n is None or n < 0) else (n if n < rem else rem)
        if want == 0:
            return b""
        buf = self._buf
        if pos == self._base + len(buf):
            if self._eof:
                return b""
            data = self.stream.read(want)
            if not data:
                self._eof = True
                return b""
            got = len(data)
            if got < want:
                parts = [data]
                while got < want:
                    chunk = self.stream.read(want - got)
                    if not chunk:
                        self._eof = True
                        break
                    parts.append(chunk)
                    got += len(chunk)
                if len(parts) > 1:
                    data = b"".join(parts)
            pos += got
            self._pos = pos
            if buf:
                buf.clear()
            self._base = pos
            if pos > self.limit:
                raise _ScanLimit()
            return data
        self._fill_to(pos + want)
        off = pos - self._base
        data = bytes(buf[off : off + want])
        self._pos = pos + len(data)
        self._maybe_trim()
        if self._pos > self.limit:
            raise _ScanLimit()
        return data

    def readline(self) -> bytes:
        rem = self.limit - self._pos + 1
        if rem <= 0:
            raise _ScanLimit()
        while True:
            off = self._pos - self._base
            have = len(self._buf) - off
            search_len = min(have, rem)
            nl = self._buf.find(b"\n", off, off + search_len)
            if nl != -1:
                end = nl + 1
                data = bytes(self._buf[off:end])
                self._pos += len(data)
                self._maybe_trim()
                if self._pos > self.limit:
                    raise _ScanLimit()
                return data
            if have >= rem or self._eof:
                data = bytes(self._buf[off : off + search_len])
                self._pos += len(data)
                self._maybe_trim()
                if self._pos > self.limit:
                    raise _ScanLimit()
                return data
            want_more = min(rem - have, (self.limit + 1) - self._raw_end())
            if want_more <= 0:
                self._eof = True
                continue
            chunk = self.stream.readline(want_more)
            if not chunk:
                self._eof = True
            else:
                self._buf.extend(chunk)

    def peek(self, n: int) -> tuple[bytes, bool]:
        rem = self.limit - self._pos
        if rem <= 0:
            self._fill_to(self._pos + 1)
            if self._raw_end() > self._pos:
                raise _ScanLimit()
            return b"", False
        want = min(n, rem)
        self._fill_to(self._pos + want + 1)
        avail = self._raw_end() - self._pos
        if avail <= 0:
            return b"", False
        off = self._pos - self._base
        clipped = (rem < n) and (avail > rem)
        return bytes(self._buf[off : off + min(avail, want)]), clipped


def _could_be_truncated_pickle(head: bytes) -> bool:
    """True when a byte-limit-clipped prefix could be the start of a real pickle stream."""
    if not head:
        return False
    if _has_explicit_pickle_header(head):
        return True
    ops = 0
    sim_depth = 0
    sim_marks: list[int] = []
    try:
        for op, _arg, _pos in pickletools.genops(io.BytesIO(head)):
            ops += 1
            ok, sim_depth = _advance_pickle_stack(op, sim_depth, sim_marks)
            if not ok:
                return False
            if op.name == "STOP":
                return True
            if ops >= 64:
                return True
    except Exception as exc:
        msg = str(exc).lower()
        return (
            "not enough data" in msg
            or "no newline found" in msg
            or "exhausted before seeing stop" in msg
        )
    return ops >= 1


def _trace_pickles(
    data: bytes | Any, depth: int = 0, _ops_budget: list[int] | None = None
) -> dict[str, Any]:
    """Follow every opcode with the same stack rules the real unpickler uses, without running anything.

    Covers every pickle stored back to back in `data` (legacy torch.save writes several) and pickles
    hidden inside bytes literals (torch.storage._load_from_bytes and friends), up to MAX_PICKLE_NESTING.
    """
    ops_budget = _ops_budget if _ops_budget is not None else [MAX_PICKLE_OPS]
    t: dict[str, Any] = {
        "ops": 0, "exec_ops": 0, "imports": [], "dangerous": [], "unlisted": [], "library": [], "opaque": 0,
        "ext": [], "persid": [], "error": None, "io_error": None, "stack_valid": True,
        "nested": [], "nested_bytes": 0, "depth_exceeded": 0,
        "nested_cap_exceeded": 0, "limit_reason": None, "stack_capped": False,
        "resolve_count": 0, "_ops_budget": ops_budget,
        "_seen_imports": set(), "_seen_dangerous": set(), "_seen_unlisted": set(),
        "_seen_library": set(), "_seen_ext": set(), "_seen_persid": set(), "_seen_nested": set(),
    }
    buf = _CappedReader(io.BytesIO(data) if isinstance(data, (bytes, bytearray)) else data, MAX_PICKLE_SCAN_BYTES)
    t["truncated"] = False
    first = True
    while True:
        start = buf.used
        if not first:
            try:
                peeked, clipped = buf.peek(64 * 1024)
            except _ScanLimit:
                t["truncated"] = True
                t["limit_reason"] = "bytes"
                break
            except OSError as exc:
                t["io_error"] = (str(exc) or type(exc).__name__)[:200]
                break
            if not peeked:
                break
            if ops_budget[0] <= 0 or t["ops"] >= MAX_PICKLE_OPS:
                t["truncated"] = True
                t["limit_reason"] = "ops"
                break
            peek_budget = [min(ops_budget[0], MAX_PICKLE_OPS - t["ops"])]
            before_peek = peek_budget[0]
            is_next = _parses_as_pickle(peeked, _ops_budget=peek_budget)
            used_peek = before_peek - peek_budget[0]
            t["ops"] += used_peek
            ops_budget[0] -= used_peek
            if ops_budget[0] < 0 or t["ops"] > MAX_PICKLE_OPS:
                t["truncated"] = True
                t["limit_reason"] = "ops"
                break
            if not is_next:
                if clipped and _could_be_truncated_pickle(peeked):
                    t["truncated"] = True
                    t["limit_reason"] = "bytes"
                break   # what follows is raw data (legacy torch storages), not another pickle
            if ops_budget[0] <= 0 or t["ops"] >= MAX_PICKLE_OPS:
                t["truncated"] = True
                t["limit_reason"] = "ops"
                break
        stack: list[Any] = []
        memo: dict[int, Any] = {}
        sim_depth = 0
        sim_marks: list[int] = []
        sim_memo_keys: set[Any] = set()
        before = t["resolve_count"]
        try:
            gen = pickletools.genops(buf)
            while True:
                if t["ops"] >= MAX_PICKLE_OPS or ops_budget[0] <= 0:
                    t["limit_reason"] = "ops"
                    raise _ScanLimit()
                try:
                    op, arg, _pos = next(gen)
                except StopIteration:
                    break
                t["ops"] += 1
                ops_budget[0] -= 1
                ok, sim_depth = _advance_pickle_stack(op, sim_depth, sim_marks)
                if not ok:
                    t["stack_valid"] = False
                if op.name in ("PUT", "BINPUT", "LONG_BINPUT"):
                    if len(sim_memo_keys) < MAX_PICKLE_STACK:
                        sim_memo_keys.add(arg)
                elif op.name == "MEMOIZE":
                    if len(sim_memo_keys) < MAX_PICKLE_STACK:
                        sim_memo_keys.add(len(sim_memo_keys))
                elif op.name in ("GET", "BINGET", "LONG_BINGET"):
                    if len(sim_memo_keys) < MAX_PICKLE_STACK and arg not in sim_memo_keys:
                        t["stack_valid"] = False
                _step(op, arg, stack, memo, t, depth)
                if len(stack) > MAX_PICKLE_STACK:
                    # Keep tracing remaining opcodes so payloads after stack filler are still caught.
                    del stack[:-256]
                    t["stack_capped"] = True
                if op.name == "STOP":
                    break
        except MemoryError:
            raise
        except _ScanLimit:
            t["truncated"] = True
            if t["limit_reason"] is None:
                t["limit_reason"] = "bytes"
            break
        except OSError as exc:
            t["io_error"] = (str(exc) or type(exc).__name__)[:200]
            break
        except Exception as exc:
            if first or t["resolve_count"] > before:
                t["error"] = (str(exc) or type(exc).__name__)[:200]
            break
        first = False
        if buf.used == start:
            break
    return t


# Libraries whose plain classes commonly appear in training_args.bin and similar files.
ML_LIBRARY_ROOTS = {"transformers", "accelerate", "peft", "trl", "diffusers", "sentence_transformers", "alignment", "enum"}
_DANGER_SUBSTRINGS = re.compile(r"exec|eval|system|popen|spawn|load|import|compile|runstring|shell|subprocess|globals|builtins|subclasses")
# Loaders whose argument is itself scanned as a nested pickle/zip, so the verdict follows what is inside.
NESTED_PAYLOAD_LOADERS = {"torch.storage._load_from_bytes"}


def _resolve_pair(mod: str, attr: str, kind: str, t: dict[str, Any]) -> None:
    t["resolve_count"] = t.get("resolve_count", 0) + 1
    seen_imports = t.setdefault("_seen_imports", set())
    seen_dangerous = t.setdefault("_seen_dangerous", set())
    seen_unlisted = t.setdefault("_seen_unlisted", set())
    seen_library = t.setdefault("_seen_library", set())

    # Preserve module visibility when capping display names (e.g., os.AAA...(1000000c)).
    fq_disp = f"{_cap_symbol(mod, 127)}.{_cap_symbol(attr, 128)}" if attr else _cap_symbol(mod, MAX_PICKLE_SYMBOL_LEN)
    _append_bounded(t["imports"], seen_imports, fq_disp)

    # Classify using full original names before truncation so huge decoy suffixes cannot evade detection.
    if len(mod) + len(attr) < 256:
        fq_full = f"{mod}.{attr}" if attr else mod
        if _is_allowlisted_pickle_global(fq_full):
            return
        if fq_full in NESTED_PAYLOAD_LOADERS:
            _append_bounded(t["unlisted"], seen_unlisted, f"{kind}:{fq_disp}")
            return

    mod_parts = [p for p in re.split(r"[.\s]", mod[:4096]) if p]
    attr_parts = [p for p in re.split(r"[.\s]", attr[:4096]) if p]
    parts = mod_parts + attr_parts
    root = parts[0].lower() if parts else ""
    last_full = attr.rsplit(".", 1)[-1] if attr else mod.rsplit(".", 1)[-1]
    last_check = last_full[:4096]
    is_class = bool(len(last_full) <= 256 and re.match(r"^[A-Z][A-Za-z0-9]*$", last_full))
    if (
        root in DANGEROUS_PICKLE_MODULES
        or attr in DANGEROUS_PICKLE_CALLABLES
        or any(p in DANGEROUS_PICKLE_CALLABLES for p in parts[1:])
        or (not is_class and _DANGER_SUBSTRINGS.search(last_check.lower()))
    ):
        _append_bounded(t["dangerous"], seen_dangerous, f"{kind}:{fq_disp}")
    elif root in ML_LIBRARY_ROOTS and is_class and len(parts) > 1:
        _append_bounded(t["library"], seen_library, f"{kind}:{fq_disp}")
    else:
        _append_bounded(t["unlisted"], seen_unlisted, f"{kind}:{fq_disp}")


def _resolve(fq: str, kind: str, t: dict[str, Any]) -> None:
    mod, _, attr = fq.partition(".")
    _resolve_pair(mod, attr, kind, t)


def _step(op: Any, arg: Any, stack: list[Any], memo: dict[int, Any], t: dict[str, Any], depth: int) -> None:
    name = op.name
    if name in _STRING_OPS:
        stack.append(arg.decode("latin-1") if isinstance(arg, bytes) else str(arg))
        return
    if name in _BYTES_OPS:
        value = bytes(arg)
        stack.append(value)
        if t.get("truncated") or t.get("nested_cap_exceeded"):
            return
        explicit_nested = _is_pickle_start(value) or value.startswith(b"PK\x03\x04")
        is_nested = explicit_nested
        if not is_nested and len(value) >= 6:
            ops_budget = t.get("_ops_budget")
            rem_shared = ops_budget[0] if ops_budget is not None else MAX_PICKLE_OPS
            remaining_ops = min(MAX_PICKLE_OPS - t["ops"], rem_shared)
            if remaining_ops <= 0:
                t["limit_reason"] = "ops"
                raise _ScanLimit()
            is_nested, sniff_ops = _sniff_pickle_ops(
                value[:SNIFF_SAMPLE_BYTES],
                max_ops=min(4096, remaining_ops),
                strict_text=False,
                require_action=True,
            )
            t["ops"] += sniff_ops
            if ops_budget is not None:
                ops_budget[0] -= sniff_ops
            if t["ops"] > MAX_PICKLE_OPS or (ops_budget is not None and ops_budget[0] < 0):
                t["limit_reason"] = "ops"
                raise _ScanLimit()
        if is_nested:
            if depth < MAX_PICKLE_NESTING:
                digest = hashlib.blake2b(value, digest_size=16).digest()
                seen_nested = t.setdefault("_seen_nested", set())
                if digest in seen_nested:
                    return
                if (
                    len(t["nested"]) < MAX_NESTED_PICKLES
                    and t.get("nested_bytes", 0) + len(value) <= MAX_NESTED_TOTAL_BYTES
                ):
                    seen_nested.add(digest)
                    t["nested"].append((value, depth + 1, explicit_nested))
                    t["nested_bytes"] = t.get("nested_bytes", 0) + len(value)
                else:
                    t["nested_cap_exceeded"] = t.get("nested_cap_exceeded", 0) + 1
                    t["truncated"] = True
                    if t.get("limit_reason") is None:
                        t["limit_reason"] = "nested_count"
            else:
                t["depth_exceeded"] += 1
        return
    if name in _INT_OPS:
        stack.append(arg)
        return
    if name in _CONST_OPS:
        stack.append(_CONST_OPS[name])
        return
    if name == "MARK":
        stack.append(_MARK)
        return
    if name in ("GET", "BINGET", "LONG_BINGET"):
        stack.append(memo.get(arg, _OPAQUE))
        return
    if name in ("PUT", "BINPUT", "LONG_BINPUT"):
        memo[arg] = stack[-1] if stack else _OPAQUE
        return
    if name == "MEMOIZE":
        memo[len(memo)] = stack[-1] if stack else _OPAQUE
        return
    if name == "DUP":
        stack.append(stack[-1] if stack else _OPAQUE)
        return
    if name in ("GLOBAL", "INST"):
        mod, _, attr = str(arg or "").partition(" ")
        if name == "INST":
            _, found_mark = _pop_to_mark(stack)
            if found_mark:
                t["exec_ops"] = t.get("exec_ops", 0) + 1
        _resolve_pair(mod, attr, name, t)
        stack.append(_OPAQUE)
        return
    if name == "STACK_GLOBAL":
        if len(stack) >= 2:
            t["exec_ops"] = t.get("exec_ops", 0) + 1
        attr = stack.pop() if stack else _OPAQUE
        mod = stack.pop() if stack else _OPAQUE
        if isinstance(mod, str) and isinstance(attr, str):
            _resolve_pair(mod, attr, name, t)
        else:
            t["opaque"] += 1
        stack.append(_OPAQUE)
        return
    if name in ("EXT1", "EXT2", "EXT4"):
        _append_bounded(t["ext"], t.setdefault("_seen_ext", set()), f"{name}({arg})")
        stack.append(_OPAQUE)
        return
    if name in ("PERSID", "BINPERSID"):
        pid = arg if name == "PERSID" else (stack.pop() if stack else _OPAQUE)
        head = pid[0] if isinstance(pid, tuple) and pid else pid
        if not (isinstance(head, str) and head.lower().strip() in ("storage", "module")):
            text = _SAFE_REPR.repr(pid) if isinstance(pid, (str, int, tuple)) else "<unresolved>"
            _append_bounded(t["persid"], t.setdefault("_seen_persid", set()), f"{name}({text[:60]})")
        stack.append(_OPAQUE)
        return
    if name in ("TUPLE", "TUPLE1", "TUPLE2", "TUPLE3", "EMPTY_TUPLE"):
        if name == "TUPLE":
            items, _ = _pop_to_mark(stack)
        else:
            n = {"EMPTY_TUPLE": 0, "TUPLE1": 1, "TUPLE2": 2, "TUPLE3": 3}[name]
            items = [stack.pop() if stack else _OPAQUE for _ in range(n)][::-1]
        # Keep only flat shallow tuples so DUP + TUPLE2 bombs stay O(1) memory and CPU.
        flat = tuple(
            _OPAQUE if isinstance(x, (tuple, list, dict, set, bytes, bytearray)) else x
            for x in items[:MAX_TUPLE_TRACK]
        )
        stack.append(flat)
        return
    # Track stack-valid executing/constructing opcodes to confirm broken/STOP-less pickles without text FPs.
    if name in ("REDUCE", "NEWOBJ", "BUILD") and len(stack) >= 2:
        t["exec_ops"] = t.get("exec_ops", 0) + 1
    elif name == "NEWOBJ_EX" and len(stack) >= 3:
        t["exec_ops"] = t.get("exec_ops", 0) + 1
    # Everything else: apply the opcode's documented stack effect.
    before = [s.name for s in op.stack_before]
    kept: Any = _OPAQUE
    if "mark" in before:
        items, found_mark = _pop_to_mark(stack)
        if name == "OBJ" and found_mark and len(items) >= 1:
            t["exec_ops"] = t.get("exec_ops", 0) + 1
        for _ in range(before.index("mark")):
            kept = stack.pop() if stack else _OPAQUE
    else:
        for _ in before:
            kept = stack.pop() if stack else _OPAQUE
    if name not in _KEEP_FIRST_OPS:
        kept = _OPAQUE
    stack.extend(kept if i == 0 else _OPAQUE for i in range(len(op.stack_after)))


def _pop_to_mark(stack: list[Any]) -> tuple[list[Any], bool]:
    items: list[Any] = []
    found_mark = False
    while stack:
        top = stack.pop()
        if top is _MARK:
            found_mark = True
            break
        items.append(top)
    return items[::-1], found_mark


def scan_pickle_bytes(
    data: bytes | Any,
    location: str,
    *,
    total_size: int | None = None,
    _depth: int = 0,
    _ops_budget: list[int] | None = None,
    _nested_zip_budget: list[int] | None = None,
    _nested_zip_entries: list[int] | None = None,
) -> tuple[dict[str, Any], list[Finding]]:
    """Statically trace pickle opcodes lazily (defeating nullifAI broken-pickle evasion) without unpickling.

    `data` may be bytes or a seekable binary stream; streams are read only as far as the pickles go.
    """
    findings: list[Finding] = []
    ops_budget = _ops_budget if _ops_budget is not None else [MAX_PICKLE_OPS]
    t = _trace_pickles(data, _depth, _ops_budget=ops_budget)
    truncated = t["truncated"]
    meta: dict[str, Any] = {
        "opcodes": t["ops"],
        "exec_ops": t.get("exec_ops", 0),
        "imports": sorted(set(t["imports"]))[:50],
        "broken_stream": bool(t["error"]) and not truncated,
        "stack_valid": bool(t.get("stack_valid", True)),
    }
    if t.get("io_error"):
        meta["io_error"] = t["io_error"]
    nested_findings: list[Finding] = []
    nested_has_critical = False
    nested_omitted = 0
    nested_omitted_max_sev = "INFO"

    def _add_nested_findings(items: list[Finding]) -> None:
        nonlocal nested_has_critical, nested_omitted, nested_omitted_max_sev
        for f in items:
            if len(nested_findings) < MAX_NESTED_FINDINGS:
                nested_findings.append(f)
                if f.severity == "CRITICAL":
                    nested_has_critical = True
            else:
                if f.severity == "CRITICAL" and not nested_has_critical:
                    replace_idx = next(
                        (i for i in range(len(nested_findings) - 1, -1, -1) if nested_findings[i].severity != "CRITICAL"),
                        None,
                    )
                    if replace_idx is not None:
                        displaced = nested_findings[replace_idx]
                        nested_findings[replace_idx] = f
                        nested_has_critical = True
                        nested_omitted += 1
                        if _SEV_RANK.get(displaced.severity, 0) > _SEV_RANK.get(nested_omitted_max_sev, 0):
                            nested_omitted_max_sev = displaced.severity
                        continue
                nested_omitted += 1
                if _SEV_RANK.get(f.severity, 0) > _SEV_RANK.get(nested_omitted_max_sev, 0):
                    nested_omitted_max_sev = f.severity

    nested_ops_exhausted = False
    nested_zip_budget = (
        _nested_zip_budget
        if _nested_zip_budget is not None
        else [min(MAX_PICKLE_SCAN_BYTES, MAX_NESTED_TOTAL_BYTES)]
    )
    nested_zip_entries = (
        _nested_zip_entries if _nested_zip_entries is not None else [MAX_ZIP_ENTRIES]
    )
    for blob, depth, explicit_nested in t["nested"]:
        label = f"{location}:<nested pickle {depth}>"
        if blob.startswith(b"PK\x03\x04"):
            zip_budget_skipped = 0
            try:
                with zipfile.ZipFile(io.BytesIO(blob)) as zf:
                    infolist = zf.infolist()
                    rem_entries = max(0, nested_zip_entries[0])
                    if len(infolist) > rem_entries:
                        _add_nested_findings(
                            [
                                Finding(
                                    rule_id="PS-PKL-009",
                                    category="pickle_nested_zip_entries_exceeded",
                                    severity="HIGH",
                                    confidence="HIGH",
                                    title="Nested ZIP inside pickle exceeded aggregate entry inspection limit",
                                    location=label,
                                    detail=(
                                        f"Nested ZIP contained {len(infolist):,} entries with {rem_entries:,} remaining in "
                                        f"the aggregate MAX_ZIP_ENTRIES={MAX_ZIP_ENTRIES:,} inspection budget."
                                    ),
                                    remediation="Do not load with pickle.load / torch.load(weights_only=False); extract and inspect individual files.",
                                    owasp_llm="LLM04:2025 Supply Chain",
                                )
                            ]
                        )
                    to_inspect = infolist[:rem_entries]
                    nested_zip_entries[0] = max(0, nested_zip_entries[0] - len(to_inspect))
                    for info in to_inspect:
                        if ops_budget[0] <= 0:
                            nested_ops_exhausted = True
                            break
                        if info.is_dir():
                            continue
                        if info.file_size <= 0:
                            continue
                        if nested_zip_budget[0] <= 0 or info.file_size > nested_zip_budget[0]:
                            zip_budget_skipped += 1
                            continue
                        read_cap = nested_zip_budget[0]
                        budget_debited = False
                        try:
                            with zf.open(info) as zmf:
                                member = zmf.read(read_cap + 1)
                            if len(member) > read_cap:
                                nested_zip_budget[0] = 0
                                budget_debited = True
                                zip_budget_skipped += 1
                                continue
                            nested_zip_budget[0] -= len(member)
                            budget_debited = True
                        except MemoryError:
                            raise
                        except Exception:
                            if not budget_debited:
                                nested_zip_budget[0] = max(
                                    0, nested_zip_budget[0] - min(max(1, info.file_size), read_cap)
                                )
                            raise
                        is_member_pkl = _is_pickle_start(member) or info.filename.lower().endswith(".pkl")
                        if not is_member_pkl and len(member) >= 6:
                            is_member_pkl = looks_like_pickle_magic(
                                member[:SNIFF_SAMPLE_BYTES], _ops_budget=ops_budget
                            )
                        if is_member_pkl:
                            if ops_budget[0] <= 0:
                                nested_ops_exhausted = True
                                break
                            _, nf = scan_pickle_bytes(
                                member,
                                f"{label}:{info.filename}",
                                _depth=depth,
                                _ops_budget=ops_budget,
                                _nested_zip_budget=nested_zip_budget,
                                _nested_zip_entries=nested_zip_entries,
                            )
                            _add_nested_findings(nf)
                        elif info.filename.lower().endswith(".npy") or member.startswith(b"\x93NUMPY"):
                            if ops_budget[0] <= 0:
                                nested_ops_exhausted = True
                                break
                            _add_nested_findings(
                                _scan_npy_stream(
                                    io.BytesIO(member),
                                    f"{label}:{info.filename}",
                                    len(member),
                                    _ops_budget=ops_budget,
                                    _depth=depth,
                                    _nested_zip_budget=nested_zip_budget,
                                    _nested_zip_entries=nested_zip_entries,
                                )
                            )
            except MemoryError:
                raise
            except Exception as exc:
                _add_nested_findings(
                    [
                        Finding(
                            rule_id="PS-PKL-000",
                            category="pickle_nested_zip_error",
                            severity="MEDIUM",
                            confidence="MEDIUM",
                            title="Nested ZIP inside pickle could not be inspected cleanly",
                            location=label,
                            detail=f"{type(exc).__name__}: {exc}"[:200],
                            remediation="Do not load with pickle.load / torch.load(weights_only=False); inspect the embedded archive manually.",
                            owasp_llm="LLM04:2025 Supply Chain",
                        )
                    ]
                )
            if zip_budget_skipped > 0:
                _add_nested_findings(
                    [
                        Finding(
                            rule_id="PS-PKL-009",
                            category="pickle_nested_zip_budget_exceeded",
                            severity="MEDIUM",
                            confidence="HIGH",
                            title="Nested ZIP member(s) inside pickle exceeded byte inspection budget",
                            location=label,
                            detail=(
                                f"Skipped {zip_budget_skipped:,} nested ZIP member(s) that exceeded the remaining "
                                "aggregate nested inspection byte budget."
                            ),
                            remediation="Extract and inspect the embedded archive in an isolated directory before loading.",
                            owasp_llm="LLM04:2025 Supply Chain",
                        )
                    ]
                )
        else:
            if ops_budget[0] <= 0:
                nested_ops_exhausted = True
                break
            nmeta, nf = scan_pickle_bytes(
                blob,
                label,
                _depth=depth,
                _ops_budget=ops_budget,
                _nested_zip_budget=nested_zip_budget,
                _nested_zip_entries=nested_zip_entries,
            )
            if not explicit_nested and not _confirmed_pickle_trace(nmeta, nf, allow_bare_global=True):
                continue
            meta["imports"] = sorted(set(meta["imports"]) | set(nmeta["imports"]))[:50]
            _add_nested_findings(nf)
    if nested_ops_exhausted:
        _add_nested_findings(
            [
                Finding(
                    rule_id="PS-PKL-009",
                    category="pickle_nested_ops_budget_exceeded",
                    severity="HIGH",
                    confidence="HIGH",
                    title="Nested pickle/ZIP inspection exceeded aggregate opcode budget",
                    location=location,
                    detail=(
                        f"Stopped sniffing or tracing nested pickle/ZIP members after exceeding "
                        f"MAX_PICKLE_OPS={MAX_PICKLE_OPS:,} total opcodes (CPU-exhaustion defense)."
                    ),
                    remediation="Do not load with pickle.load / torch.load(weights_only=False); extract and inspect individual files.",
                    owasp_llm="LLM04:2025 Supply Chain",
                )
            ]
        )
    findings.extend(nested_findings)
    if nested_omitted > 0:
        findings.append(
            Finding(
                rule_id="PS-PKL-009",
                category="pickle_nested_findings_capped",
                severity=nested_omitted_max_sev,
                confidence="HIGH",
                title=f"{nested_omitted} additional nested pickle finding(s) omitted",
                location=location,
                detail=(
                    f"Capped emitted findings from nested pickles/ZIPs at MAX_NESTED_FINDINGS={MAX_NESTED_FINDINGS} "
                    f"to prevent report-size DoS; {nested_omitted} additional finding(s) were omitted "
                    f"(highest omitted severity: {nested_omitted_max_sev})."
                ),
                remediation="Do not load with pickle.load / torch.load(weights_only=False); quarantine and convert to SafeTensors.",
                owasp_llm="LLM04:2025 Supply Chain",
            )
        )
    if t["nested"]:
        meta["nested_pickles"] = len(t["nested"])

    dangerous_hits, unallowlisted_hits = t["dangerous"], t["unlisted"]
    opaque_stack_globals = t["opaque"]
    ext_registry_hits, suspicious_persid_hits = t["ext"], t["persid"]
    stream_error = None if truncated else t["error"]
    op_count = t["ops"]
    if dangerous_hits:
        findings.append(
            Finding(
                rule_id="PS-PKL-001",
                category="pickle_arbitrary_code_execution",
                severity="CRITICAL",
                confidence="HIGH",
                title="Pickle deserialization executes arbitrary Python code",
                location=location,
                detail=(
                    f"Detected dangerous executable pickle callables ({', '.join(dangerous_hits[:6])}). "
                    "Loading this file with pickle.load or torch.load(weights_only=False) runs attacker code immediately."
                ),
                evidence=", ".join(dangerous_hits[:8]),
                remediation="Quarantine this file. Never load untrusted pickle checkpoints; require SafeTensors or GGUF.",
                mitre_atlas="AML.T0010",
                owasp_llm="LLM04:2025 Supply Chain",
            )
        )
    elif opaque_stack_globals > 0:
        findings.append(
            Finding(
                rule_id="PS-PKL-002",
                category="pickle_obfuscated_stack_global",
                severity="HIGH",
                confidence="MEDIUM",
                title="Dynamically constructed STACK_GLOBAL opcode in pickle stream",
                location=location,
                detail=f"Found {opaque_stack_globals} STACK_GLOBAL opcode(s) whose module/callable could not be statically resolved.",
                evidence=f"opaque_stack_globals={opaque_stack_globals}",
                remediation="Inspect with Fickling or reject legacy pickle format in favor of SafeTensors/GGUF.",
                mitre_atlas="AML.T0010",
                owasp_llm="LLM04:2025 Supply Chain",
            )
        )

    if unallowlisted_hits and not dangerous_hits:
        findings.append(
            Finding(
                rule_id="PS-PKL-008",
                category="pickle_non_allowlisted_callable",
                severity="HIGH",
                confidence="HIGH",
                title="Pickle invokes non-allowlisted Python callable (strict weights_only allowlist violation)",
                location=location,
                detail=(
                    f"Pickle references callable(s) outside the safe tensor-storage allowlist ({', '.join(unallowlisted_hits[:6])}). "
                    "Structural allowlisting blocks novel unlisted gadget chains even when they evade denylists."
                ),
                evidence=", ".join(unallowlisted_hits[:8]),
                remediation="Do NOT load with weights_only=False. Inspect the referenced callable or require SafeTensors/GGUF.",
                mitre_atlas="AML.T0010",
                owasp_llm="LLM04:2025 Supply Chain",
            )
        )

    if t["library"] and not dangerous_hits and not unallowlisted_hits:
        findings.append(
            Finding(
                rule_id="PS-PKL-011",
                category="pickle_library_classes",
                severity="MEDIUM",
                confidence="HIGH",
                title="Pickle rebuilds ML library classes (cannot load with weights_only=True)",
                location=location,
                detail=(
                    f"References library classes outside the weights-only list ({', '.join(t['library'][:6])}). "
                    "Typical of training_args.bin and other saved settings; loading still runs those classes' code."
                ),
                evidence=", ".join(t["library"][:8]),
                remediation="Load only if you need it and trust the source; it is not required to run the model.",
                owasp_llm="LLM04:2025 Supply Chain",
            )
        )

    if ext_registry_hits:
        findings.append(
            Finding(
                rule_id="PS-PKL-006",
                category="pickle_extension_registry_bypass",
                severity="HIGH",
                confidence="HIGH",
                title="Pickle uses copyreg extension-registry opcode (EXT1/EXT2/EXT4)",
                location=location,
                detail=(
                    f"Detected extension registry opcode(s) ({', '.join(ext_registry_hits[:6])}). "
                    "EXT opcodes bypass naive GLOBAL/STACK_GLOBAL allowlists by resolving callables via copyreg._inverted_registry."
                ),
                evidence=", ".join(ext_registry_hits[:8]),
                remediation="Reject legacy pickle files using EXT opcodes; convert to SafeTensors or GGUF.",
                mitre_atlas="AML.T0010",
                owasp_llm="LLM04:2025 Supply Chain",
            )
        )
    if suspicious_persid_hits:
        findings.append(
            Finding(
                rule_id="PS-PKL-007",
                category="pickle_non_storage_persid",
                severity="MEDIUM",
                confidence="MEDIUM",
                title="Pickle invokes non-storage persistent_load hook (PERSID/BINPERSID)",
                location=location,
                detail=f"Found PERSID/BINPERSID opcode(s) referencing non-storage IDs ({', '.join(suspicious_persid_hits[:5])}).",
                evidence=", ".join(suspicious_persid_hits[:6]),
                remediation="Verify custom persistent_load behavior or convert checkpoint to SafeTensors.",
                owasp_llm="LLM04:2025 Supply Chain",
            )
        )

    if t["depth_exceeded"]:
        findings.append(
            Finding(
                rule_id="PS-PKL-012",
                category="pickle_nesting_depth_exceeded",
                severity="HIGH",
                confidence="HIGH",
                title="Nested pickle depth exceeded scan limit (possible scanner-evasion nesting)",
                location=location,
                detail=(
                    f"Encountered {t['depth_exceeded']} nested pickle/archive payload(s) deeper than "
                    f"MAX_PICKLE_NESTING={MAX_PICKLE_NESTING}. Legitimate checkpoints do not nest pickles this deeply."
                ),
                evidence=f"depth_exceeded={t['depth_exceeded']}, max_depth={MAX_PICKLE_NESTING}",
                remediation="Do NOT load with pickle.load / torch.load(weights_only=False). Quarantine or convert to SafeTensors.",
                mitre_atlas="AML.T0010",
                owasp_llm="LLM04:2025 Supply Chain",
            )
        )

    if truncated or t["stack_capped"]:
        reason = t["limit_reason"]
        if reason == "ops":
            sev = "HIGH"
            title = "Pickle opcode count exceeded scan limit (possible scanner-evasion filler)"
            detail = (
                f"Stopped after {MAX_PICKLE_OPS:,} pickle opcodes; opcodes after that point were not inspected. "
                "Legitimate checkpoints rarely exceed this opcode count; padding with no-op opcodes is a known evasion trick."
            )
        elif reason == "nested_count":
            sev = "MEDIUM"
            title = "Nested pickle blob count/byte limit reached; remaining nested blobs were not inspected"
            detail = (
                f"Stopped queueing additional nested pickle blobs after hitting MAX_NESTED_PICKLES={MAX_NESTED_PICKLES:,} "
                f"or MAX_NESTED_TOTAL_BYTES={MAX_NESTED_TOTAL_BYTES:,} bytes ({t.get('nested_cap_exceeded', 0)} skipped)."
            )
        elif t["stack_capped"] and not truncated:
            sev = "HIGH"
            title = "Pickle virtual stack exceeded depth cap (stack-bomb / evasion indicator)"
            detail = (
                f"Virtual stack exceeded {MAX_PICKLE_STACK:,} items; remaining opcodes were still traced "
                "with trimmed stack state, so STACK_GLOBAL resolution after the cap may be incomplete."
            )
        else:
            sev = "MEDIUM"
            title = "Pickle stream larger than the scan limit; only the start was inspected"
            detail = (
                f"Inspected the first {MAX_PICKLE_SCAN_BYTES:,} bytes of pickle opcodes"
                + (f" in a {total_size:,}-byte file" if total_size else "")
                + "; callables referenced after that point were not checked."
            )
        findings.append(
            Finding(
                rule_id="PS-PKL-009",
                category="pickle_partially_scanned",
                severity=sev,
                confidence="HIGH",
                title=title,
                location=location,
                detail=detail,
                remediation="Do not load with pickle.load / torch.load(weights_only=False); prefer SafeTensors or GGUF.",
                owasp_llm="LLM04:2025 Supply Chain",
            )
        )

    if t.get("io_error"):
        findings.append(
            Finding(
                rule_id="PS-PKL-009",
                category="pickle_io_error",
                severity="MEDIUM",
                confidence="HIGH",
                title="Pickle stream read failed before inspection completed",
                location=location,
                detail=f"Stream read failed after {op_count} opcodes: {t['io_error']}",
                remediation="Retry the scan or download the file into an isolated directory to inspect it completely.",
                owasp_llm="LLM04:2025 Supply Chain",
            )
        )

    if stream_error:
        stream_error_disp = stream_error[:200]
        if dangerous_hits:
            findings.append(
                Finding(
                    rule_id="PS-PKL-004",
                    category="nullifai_broken_pickle_evasion",
                    severity="CRITICAL",
                    confidence="HIGH",
                    title="Broken-pickle scanner evasion detected after executable payload (nullifAI pattern)",
                    location=location,
                    detail=(
                        f"Pickle stream intentionally corrupted after {op_count} opcodes ({stream_error_disp}) following "
                        "executable payload opcodes—matching the ReversingLabs nullifAI Picklescan bypass technique."
                    ),
                    evidence=f"opcodes_before_error={op_count}, error={stream_error_disp[:140]}",
                    remediation="Quarantine immediately. This is a deliberate anti-scanner malware evasion technique.",
                    mitre_atlas="AML.T0010",
                    owasp_llm="LLM04:2025 Supply Chain",
                )
            )
        else:
            findings.append(
                Finding(
                    rule_id="PS-PKL-000",
                    category="pickle_malformed",
                    severity="HIGH",
                    confidence="MEDIUM",
                    title="Malformed or truncated pickle opcode stream",
                    location=location,
                    detail=f"pickletools halted after {op_count} opcodes: {stream_error_disp}",
                    remediation="Do not load with pickle.load / torch.load(weights_only=False). Convert to SafeTensors or GGUF.",
                    owasp_llm="LLM04:2025 Supply Chain",
                )
            )
    return meta, findings


def scan_pickle_file(path: Path, *, fileobj: Any = None, size: int | None = None, name: str | None = None) -> tuple[dict[str, Any], list[Finding]]:
    """Inspect a .pt/.pth/.pkl/.ckpt/.bin/.joblib model file statically (including 7z/nullifAI containers).

    `fileobj`/`size`/`name` let the remote scanner pass an HTTP Range reader instead of a local path.
    """
    label = name or path.name
    size = size if size is not None else path.stat().st_size

    def _open() -> Any:
        if fileobj is not None:
            fileobj.seek(0)
            return contextlib.nullcontext(fileobj)
        return path.open("rb")

    with _open() as f:
        sample = f.read(64 * 1024)
    head = sample[:16]
    is_compressed = head[:2] in _ZLIB_PREFIXES or head.startswith(_COMPRESSED_PICKLE_PREFIXES)
    pre_trace: tuple[dict[str, Any], list[Finding]] | None = None
    bin_probe_trace: tuple[dict[str, Any], list[Finding]] | None = None
    zip_err_bin: str | None = None
    if label.lower().endswith(".bin") and not head.startswith((b"PK\x03\x04", b"7z\xbc\xaf\x27\x1c")):
        if not _has_explicit_pickle_header(sample):
            with _open() as pf:
                probe_meta, probe_findings = scan_pickle_bytes(pf, label, total_size=size)
                trailing_zip_bin, zip_err_bin = _check_trailing_zip(pf, size=size)
            if is_compressed:
                if probe_meta.get("io_error") and not any(
                    f.rule_id in ("PS-PKL-001", "PS-PKL-004") for f in probe_findings
                ):
                    raise OSError(probe_meta["io_error"])
                bin_probe_trace = (probe_meta, probe_findings)
            elif not _confirmed_pickle_trace(probe_meta, probe_findings, allow_bare_global=True):
                if trailing_zip_bin:
                    from .archive_parsers import scan_zip_archive

                    zmeta, zfindings = scan_zip_archive(label if fileobj is not None else path, is_pytorch_zip=True, fileobj=fileobj, size=size)
                    out_meta: dict[str, Any] = {"format": "pytorch_zip", "size_bytes": size, **zmeta}
                    if probe_meta.get("io_error"):
                        out_meta["io_error"] = probe_meta["io_error"]
                    return out_meta, zfindings
                if probe_meta.get("io_error"):
                    raise OSError(probe_meta["io_error"])
                # Plenty of .bin files are raw data (CoreML weights, tokenizer blobs, old ggml); torch.load would reject them too.
                res_bin: dict[str, Any] = {"format": "binary_data", "size_bytes": size}
                if zip_err_bin:
                    res_bin["trailing_zip_error"] = zip_err_bin
                return res_bin, []
            else:
                pre_trace = (probe_meta, probe_findings)
    findings: list[Finding] = [
        Finding(
            rule_id="PS-PKL-003",
            category="unsafe_serialization_format",
            severity="MEDIUM",
            confidence="HIGH",
            title="Legacy Pickle / PyTorch serialization format",
            location=label,
            detail="Pickle-based checkpoints can embed arbitrary Python execution on load. Prefer SafeTensors or GGUF.",
            remediation="Convert to SafeTensors or load strictly with torch.load(..., weights_only=True) if trusted.",
            owasp_llm="LLM04:2025 Supply Chain",
        )
    ]
    meta: dict[str, Any] = {"format": "pickle", "size_bytes": size}
    if head.startswith(b"7z\xbc\xaf\x27\x1c"):
        meta["container"] = "7z_evasion"
        findings.append(
            Finding(
                rule_id="PS-PKL-005",
                category="nullifai_7z_container_bypass",
                severity="CRITICAL",
                confidence="HIGH",
                title="7-Zip compressed PyTorch/pickle file (nullifAI scanner-bypass pattern)",
                location=label,
                detail=(
                    "File uses 7z magic (`7z\\xbc\\xaf\\x27\\x1c`) under a PyTorch/pickle extension. "
                    "Standard PyTorch uses ZIP; 7z wrapping was used in the wild by nullifAI to evade Hugging Face Picklescan."
                ),
                evidence="magic=377abcaf271c",
                remediation="Do NOT extract or pass to torch.load. Quarantine immediately.",
                mitre_atlas="AML.T0010",
                owasp_llm="LLM04:2025 Supply Chain",
            )
        )
        return meta, findings
    if head.startswith(b"PK\x03\x04"):
        from .archive_parsers import scan_zip_archive

        meta["container"] = "pytorch_zip"
        zmeta, zfindings = scan_zip_archive(label if fileobj is not None else path, is_pytorch_zip=True, fileobj=fileobj, size=size)
        meta.update(zmeta)
        findings.extend(zfindings)
    elif is_compressed:
        # Trace first so pickles disguised with compression-magic prefixes (e.g. 'BZh' -> BINBYTES) are not skipped.
        real_pickle = pre_trace is not None
        if pre_trace is None:
            if bin_probe_trace is not None:
                cmeta, cfindings = bin_probe_trace
            else:
                with _open() as f:
                    f.seek(0)
                    cmeta, cfindings = scan_pickle_bytes(f, label, total_size=size)
            real_pickle = bool(
                cmeta.get("imports")
                or any(
                    f.rule_id in ("PS-PKL-001", "PS-PKL-002", "PS-PKL-004", "PS-PKL-006", "PS-PKL-007", "PS-PKL-012")
                    for f in cfindings
                )
                or int(cmeta.get("exec_ops", 0)) >= 1
                or (
                    not cmeta.get("broken_stream")
                    and cmeta.get("stack_valid", True)
                    and not any(f.rule_id == "PS-PKL-009" for f in cfindings)
                    and int(cmeta.get("opcodes", 0)) >= 2
                )
            )
            if real_pickle:
                pre_trace = (cmeta, cfindings)
        if real_pickle and pre_trace is not None:
            pmeta, pfindings = pre_trace
            meta.update(pmeta)
            findings.extend(pfindings)
            with _open() as f:
                trailing_zip, zip_err = _check_trailing_zip(f, size=size)
            eff_zip_err = zip_err or zip_err_bin
            if eff_zip_err:
                meta["trailing_zip_error"] = eff_zip_err
            if trailing_zip:
                from .archive_parsers import scan_zip_archive

                findings.append(
                    Finding(
                        rule_id="PS-ZIP-006",
                        category="zip_pickle_polyglot",
                        severity="HIGH",
                        confidence="HIGH",
                        title="Prepended pickle / ZIP polyglot archive detected (scanner-confusion attack)",
                        location=label,
                        detail="File begins with Python pickle opcodes followed by a valid ZIP archive EOCD; loaders may disagree on whether to parse it as pickle or ZIP.",
                        remediation="Quarantine this file; legitimate checkpoints are never pickle/ZIP polyglots.",
                        mitre_atlas="AML.T0010",
                        owasp_llm="LLM04:2025 Supply Chain",
                    )
                )
                zmeta, zfindings = scan_zip_archive(label if fileobj is not None else path, is_pytorch_zip=True, fileobj=fileobj, size=size)
                meta["polyglot_zip"] = zmeta
                findings.extend(zfindings)
        else:
            meta["container"] = "compressed"
            if cmeta.get("io_error"):
                meta["io_error"] = cmeta["io_error"]
            if zip_err_bin:
                meta["trailing_zip_error"] = zip_err_bin
            findings.append(
                Finding(
                    rule_id="PS-PKL-010",
                    category="pickle_compressed_not_inspected",
                    severity="MEDIUM",
                    confidence="HIGH",
                    title="Compressed pickle (e.g. joblib compress=) was not inspected",
                    location=label,
                    detail=f"File starts with compression magic {head[:4].hex()}; the pickle inside was not decompressed or checked.",
                    remediation="Treat as unverified: do not load with joblib/pickle unless you trust the source.",
                    owasp_llm="LLM04:2025 Supply Chain",
                )
            )
    elif pre_trace is not None:
        pmeta, pfindings = pre_trace
        meta.update(pmeta)
        findings.extend(pfindings)
        with _open() as f:
            trailing_zip, zip_err = _check_trailing_zip(f, size=size)
        if zip_err:
            meta["trailing_zip_error"] = zip_err
        if trailing_zip:
            from .archive_parsers import scan_zip_archive

            findings.append(
                Finding(
                    rule_id="PS-ZIP-006",
                    category="zip_pickle_polyglot",
                    severity="HIGH",
                    confidence="HIGH",
                    title="Prepended pickle / ZIP polyglot archive detected (scanner-confusion attack)",
                    location=label,
                    detail="File begins with Python pickle opcodes followed by a valid ZIP archive EOCD; loaders may disagree on whether to parse it as pickle or ZIP.",
                    remediation="Quarantine this file; legitimate checkpoints are never pickle/ZIP polyglots.",
                    mitre_atlas="AML.T0010",
                    owasp_llm="LLM04:2025 Supply Chain",
                )
            )
            zmeta, zfindings = scan_zip_archive(label if fileobj is not None else path, is_pytorch_zip=True, fileobj=fileobj, size=size)
            meta["polyglot_zip"] = zmeta
            findings.extend(zfindings)
    else:
        with _open() as f:
            f.seek(0)
            pmeta, pfindings = scan_pickle_bytes(f, label, total_size=size)
            trailing_zip, zip_err = _check_trailing_zip(f, size=size)
        meta.update(pmeta)
        if zip_err:
            meta["trailing_zip_error"] = zip_err
        findings.extend(pfindings)
        if trailing_zip:
            from .archive_parsers import scan_zip_archive

            findings.append(
                Finding(
                    rule_id="PS-ZIP-006",
                    category="zip_pickle_polyglot",
                    severity="HIGH",
                    confidence="HIGH",
                    title="Prepended pickle / ZIP polyglot archive detected (scanner-confusion attack)",
                    location=label,
                    detail="File begins with Python pickle opcodes followed by a valid ZIP archive EOCD; loaders may disagree on whether to parse it as pickle or ZIP.",
                    remediation="Quarantine this file; legitimate checkpoints are never pickle/ZIP polyglots.",
                    mitre_atlas="AML.T0010",
                    owasp_llm="LLM04:2025 Supply Chain",
                )
            )
            zmeta, zfindings = scan_zip_archive(label if fileobj is not None else path, is_pytorch_zip=True, fileobj=fileobj, size=size)
            meta["polyglot_zip"] = zmeta
            findings.extend(zfindings)
    if (
        len(findings) == 1
        and meta.get("container") != "compressed"
        and not meta.get("trailing_zip_error")
        and not meta.get("io_error")
        and (meta.get("opcodes") or meta.get("pickled_members"))
    ):
        # Every callable is on PyTorch's weights_only list: torch>=2.6 loads it safely by default.
        findings[0].severity = "LOW"
        findings[0].title = "Pickle-based checkpoint (all references are weights-only safe)"
        findings[0].detail = (
            "Every Python callable this pickle references is on PyTorch's weights_only allowlist, so "
            "torch.load(..., weights_only=True) (the default since PyTorch 2.6) loads it without running code. "
            "Older loaders and weights_only=False would still execute whatever the file references."
        )
    return meta, findings


def _is_raw_tensor_storage(member_name: str) -> bool:
    """PyTorch zip archives keep raw tensor bytes in `<root>/data/<key>`; they are not pickles."""
    return bool(re.search(r"(^|/)data/\d+$", member_name)) or member_name.rsplit("/", 1)[-1] in ("byteorder", "version", ".format_version", ".storage_alignment", "serialization_id")


def _npy_descr_has_object(descr: Any, _depth: int = 0) -> bool:
    """Recursively check whether a NumPy dtype descriptor contains an object ('O') field."""
    if _depth > 16:
        return True
    if isinstance(descr, str):
        return "O" in descr
    if isinstance(descr, (list, tuple)):
        for item in descr:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                if _npy_descr_has_object(item[1], _depth + 1):
                    return True
            elif _npy_descr_has_object(item, _depth + 1):
                return True
        return False
    return True


def _scan_npy_stream(
    stream: Any,
    location: str,
    total_size: int | None,
    *,
    _ops_budget: list[int] | None = None,
    _depth: int = 0,
    _nested_zip_budget: list[int] | None = None,
    _nested_zip_entries: list[int] | None = None,
    io_errors: list[str] | None = None,
) -> list[Finding]:
    """NumPy .npy: object arrays (dtype 'O') store a pickle after the header; numpy.load(allow_pickle=True) runs it."""
    head = stream.read(10)
    if not head.startswith(b"\x93NUMPY") or len(head) < 10:
        return []
    major = head[6]
    if major == 1:
        hlen = struct.unpack("<H", head[8:10])[0]
        header = stream.read(hlen)
        used = 10 + hlen
    else:
        hlen = struct.unpack("<I", head[8:10] + stream.read(2))[0]
        header = stream.read(min(hlen, 1 << 20))
        used = 12 + hlen
    parsed_descr_clean = False
    try:
        hdr_obj = ast.literal_eval(header.decode("latin-1").strip())
        if isinstance(hdr_obj, dict) and "descr" in hdr_obj:
            if not _npy_descr_has_object(hdr_obj["descr"]):
                return []
            parsed_descr_clean = True
    except Exception:
        pass
    if not parsed_descr_clean:
        descr = re.search(rb"'descr'\s*:\s*('[^']*'|\[)", header)
        if not descr or (b"O" not in descr.group(1) and descr.group(1) != b"["):
            return []
    pmeta, found = scan_pickle_bytes(
        stream,
        location,
        total_size=None if total_size is None else max(0, total_size - used),
        _depth=_depth,
        _ops_budget=_ops_budget,
        _nested_zip_budget=_nested_zip_budget,
        _nested_zip_entries=_nested_zip_entries,
    )
    if io_errors is not None and pmeta.get("io_error"):
        io_errors.append(str(pmeta["io_error"]))
    return [
        Finding(
            rule_id="PS-NPY-001",
            category="numpy_object_array_pickle",
            severity="MEDIUM",
            confidence="HIGH",
            title="NumPy object array stores a Python pickle",
            location=location,
            detail="Loading it needs numpy.load(..., allow_pickle=True), which runs the embedded pickle.",
            remediation="Load with allow_pickle=False, or convert to a plain numeric array / SafeTensors.",
            owasp_llm="LLM04:2025 Supply Chain",
        ),
        *found,
    ]


def scan_npy_file(path: Path) -> tuple[dict[str, Any], list[Finding]]:
    with path.open("rb") as f:
        return {"format": "npy", "size_bytes": path.stat().st_size}, _scan_npy_stream(f, path.name, path.stat().st_size)


def _is_truncated_pickle_literal(head: bytes) -> bool:
    """True only when a >=64 KiB prefix genuinely cuts off inside a pickle literal (never complete short streams + text)."""
    if len(head) < SNIFF_SAMPLE_BYTES:
        return False
    ops = 0
    try:
        for op, _arg, _pos in pickletools.genops(io.BytesIO(head)):
            ops += 1
            if op.name == "STOP" or ops >= 64:
                return False
    except Exception as exc:
        return _truncated_length_literal(exc, head, ops) or _truncated_newline_literal(exc, head, ops, strict_text=False)
    return False


def looks_like_pickle_magic(head: bytes, *, _ops_budget: list[int] | None = None) -> bool:
    """Detect raw Python pickle framing bytes (protocols 2-5, protocol 0 GLOBAL, or stack-valid protocol 0/1 streams)."""
    max_ops = 4096
    if _ops_budget is not None:
        if _ops_budget[0] <= 0:
            return False
        max_ops = min(max_ops, _ops_budget[0])
    matched, ops = _sniff_pickle_ops(head, max_ops=max_ops, strict_text=True)
    if _ops_budget is not None:
        _ops_budget[0] -= ops
    return matched
