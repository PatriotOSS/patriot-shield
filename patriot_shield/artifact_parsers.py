"""Static, zero-execution parsers for SafeTensors, Pickle/PyTorch, ZIP archives, Modelfiles, and HF configs."""

from __future__ import annotations

import contextlib
import errno
import io
import json
from pathlib import Path
import pickletools
import re
import struct
import tarfile
from typing import Any
import zipfile

from .gguf_parser import find_magic
from .jinja_analyzer import scan_jinja_template_structural
from .rules import check_hidden_unicode, MCP_TOOL_RULES, run_pattern_rules, SCRIPT_RULES, TEMPLATE_RULES
from .schema import Finding

MAX_SAFETENSORS_HEADER = 100 * 1024 * 1024  # 100 MiB
MAX_PICKLE_SCAN_BYTES = 64 * 1024 * 1024    # 64 MiB of pickle opcodes per file or member
MAX_PICKLE_OPS = 2_000_000                  # cap CPU work on 1-byte opcode floods
MAX_PICKLE_STACK = 262_144                  # cap virtual stack depth on stack bombs
MAX_PICKLE_NESTING = 3
MAX_ZIP_ENTRIES = 10_000
MAX_ZIP_UNCOMPRESSED_BYTES = 4 * 1024**3    # 4 GiB

SCRIPT_EXTS = {".py", ".ps1", ".psm1", ".bat", ".cmd", ".sh", ".bash", ".js", ".mjs", ".cjs", ".ts", ".vbs", ".hta"}
BIN_EXTS = {".exe", ".dll", ".msi", ".scr", ".com", ".sys", ".so", ".dylib"}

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


def _parses_as_pickle(sample: bytes) -> bool:
    """True if `sample` decodes as a pickle opcode stream that reaches an import, call or STOP.

    A pickle needs neither a PROTO header nor a leading GLOBAL (e.g. b"N0" + payload), so magic bytes alone
    cannot tell raw data from pickle. Raw tensor bytes hit an invalid opcode almost immediately.
    """
    if _is_pickle_start(sample):
        return True
    ops = 0
    try:
        for op, _arg, _pos in pickletools.genops(io.BytesIO(sample)):
            ops += 1
            if op.name in _PICKLE_ACTION_OPS:
                return ops >= 2 or op.name != "STOP"
            if ops >= 4096:
                return True
    except Exception:
        return ops >= 64   # cut off by the sample size after a long valid run
    return False


class _ScanLimit(Exception):
    """Raised when a pickle runs past MAX_PICKLE_SCAN_BYTES."""


class _CappedReader:
    """Gives pickletools.genops at most `limit` bytes of a stream, read lazily (remote files fetch only what is used)."""

    def __init__(self, stream: Any, limit: int) -> None:
        self.stream, self.limit, self.used = stream, limit, 0

    def _take(self, n: int) -> None:
        self.used += n
        if self.used > self.limit:
            raise _ScanLimit()

    def read(self, n: int = -1) -> bytes:
        data = self.stream.read(n if n is not None and n >= 0 else self.limit - self.used + 1)
        self._take(len(data))
        return data

    def readline(self) -> bytes:
        line = self.stream.readline(self.limit - self.used + 1)
        self._take(len(line))
        return line

    def peek(self, n: int) -> bytes:
        pos = self.stream.tell()
        head = self.stream.read(n)
        self.stream.seek(pos)
        return head


def _trace_pickles(data: bytes | Any, depth: int = 0) -> dict[str, Any]:
    """Follow every opcode with the same stack rules the real unpickler uses, without running anything.

    Covers every pickle stored back to back in `data` (legacy torch.save writes several) and pickles
    hidden inside bytes literals (torch.storage._load_from_bytes and friends), up to MAX_PICKLE_NESTING.
    """
    t: dict[str, Any] = {
        "ops": 0, "imports": [], "dangerous": [], "unlisted": [], "library": [], "opaque": 0,
        "ext": [], "persid": [], "error": None, "nested": [], "depth_exceeded": 0,
        "limit_reason": None, "stack_capped": False,
    }
    buf = _CappedReader(io.BytesIO(data) if isinstance(data, (bytes, bytearray)) else data, MAX_PICKLE_SCAN_BYTES)
    t["truncated"] = False
    first = True
    while True:
        start = buf.used
        if not first and not _parses_as_pickle(buf.peek(64 * 1024)):
            break   # what follows is raw data (legacy torch storages), not another pickle
        stack: list[Any] = []
        memo: dict[int, Any] = {}
        before = len(t["imports"]) + len(t["dangerous"]) + len(t["unlisted"])
        try:
            for op, arg, _pos in pickletools.genops(buf):
                t["ops"] += 1
                if t["ops"] > MAX_PICKLE_OPS:
                    t["limit_reason"] = "ops"
                    raise _ScanLimit()
                _step(op, arg, stack, memo, t, depth)
                if len(stack) > MAX_PICKLE_STACK:
                    # Keep tracing remaining opcodes so payloads after stack filler are still caught.
                    del stack[:-256]
                    t["stack_capped"] = True
        except _ScanLimit:
            t["truncated"] = True
            if t["limit_reason"] is None:
                t["limit_reason"] = "bytes"
            break
        except Exception as exc:
            if first or len(t["imports"]) + len(t["dangerous"]) + len(t["unlisted"]) > before:
                t["error"] = str(exc) or type(exc).__name__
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


def _resolve(fq: str, kind: str, t: dict[str, Any]) -> None:
    t["imports"].append(fq)
    if _is_allowlisted_pickle_global(fq):
        return
    parts = [p for p in re.split(r"[.\s]", fq) if p]
    root = parts[0].lower() if parts else ""
    last = parts[-1] if parts else ""
    is_class = bool(re.match(r"^[A-Z][A-Za-z0-9]*$", last))
    if fq in NESTED_PAYLOAD_LOADERS:
        t["unlisted"].append(f"{kind}:{fq}")
    elif (
        root in DANGEROUS_PICKLE_MODULES
        or any(p in DANGEROUS_PICKLE_CALLABLES for p in parts[1:])
        or not is_class and _DANGER_SUBSTRINGS.search(last.lower())
    ):
        t["dangerous"].append(f"{kind}:{fq}")
    elif root in ML_LIBRARY_ROOTS and is_class and len(parts) > 1:
        t["library"].append(f"{kind}:{fq}")
    else:
        t["unlisted"].append(f"{kind}:{fq}")


def _step(op: Any, arg: Any, stack: list[Any], memo: dict[int, Any], t: dict[str, Any], depth: int) -> None:
    name = op.name
    if name in _STRING_OPS:
        stack.append(arg.decode("latin-1") if isinstance(arg, bytes) else str(arg))
        return
    if name in _BYTES_OPS:
        value = bytes(arg)
        stack.append(value)
        if (
            _is_pickle_start(value)
            or value.startswith(b"PK\x03\x04")
            or (len(value) >= 6 and looks_like_pickle_magic(value[:64]))
        ):
            if depth < MAX_PICKLE_NESTING:
                t["nested"].append((value, depth + 1))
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
        fq = f"{mod}.{attr}" if attr else mod
        if name == "INST":
            _pop_to_mark(stack)
        _resolve(fq, name, t)
        stack.append(_OPAQUE)
        return
    if name == "STACK_GLOBAL":
        attr = stack.pop() if stack else _OPAQUE
        mod = stack.pop() if stack else _OPAQUE
        if isinstance(mod, str) and isinstance(attr, str):
            _resolve(f"{mod}.{attr}", name, t)
        else:
            t["opaque"] += 1
        stack.append(_OPAQUE)
        return
    if name in ("EXT1", "EXT2", "EXT4"):
        t["ext"].append(f"{name}({arg})")
        stack.append(_OPAQUE)
        return
    if name in ("PERSID", "BINPERSID"):
        pid = arg if name == "PERSID" else (stack.pop() if stack else _OPAQUE)
        head = pid[0] if isinstance(pid, tuple) and pid else pid
        if not (isinstance(head, str) and head.lower().strip() in ("storage", "module")):
            text = repr(pid) if isinstance(pid, (str, int, tuple)) else "<unresolved>"
            t["persid"].append(f"{name}({text[:60]})")
        stack.append(_OPAQUE)
        return
    if name in ("TUPLE", "TUPLE1", "TUPLE2", "TUPLE3", "EMPTY_TUPLE"):
        if name == "TUPLE":
            items = _pop_to_mark(stack)
        else:
            n = {"EMPTY_TUPLE": 0, "TUPLE1": 1, "TUPLE2": 2, "TUPLE3": 3}[name]
            items = [stack.pop() if stack else _OPAQUE for _ in range(n)][::-1]
        stack.append(tuple(items))
        return
    # Everything else: apply the opcode's documented stack effect.
    before = [s.name for s in op.stack_before]
    kept: Any = _OPAQUE
    if "mark" in before:
        _pop_to_mark(stack)
        for _ in range(before.index("mark")):
            kept = stack.pop() if stack else _OPAQUE
    else:
        for _ in before:
            kept = stack.pop() if stack else _OPAQUE
    if name not in _KEEP_FIRST_OPS:
        kept = _OPAQUE
    stack.extend(kept if i == 0 else _OPAQUE for i in range(len(op.stack_after)))


def _pop_to_mark(stack: list[Any]) -> list[Any]:
    items: list[Any] = []
    while stack:
        top = stack.pop()
        if top is _MARK:
            break
        items.append(top)
    return items[::-1]


def scan_pickle_bytes(
    data: bytes | Any, location: str, *, total_size: int | None = None, _depth: int = 0
) -> tuple[dict[str, Any], list[Finding]]:
    """Statically trace pickle opcodes lazily (defeating nullifAI broken-pickle evasion) without unpickling.

    `data` may be bytes or a seekable binary stream; streams are read only as far as the pickles go.
    """
    findings: list[Finding] = []
    t = _trace_pickles(data, _depth)
    truncated = t["truncated"]
    meta: dict[str, Any] = {
        "opcodes": t["ops"],
        "imports": sorted(set(t["imports"]))[:50],
        "broken_stream": bool(t["error"]) and not truncated,
    }
    for blob, depth in t["nested"]:
        label = f"{location}:<nested pickle {depth}>"
        if blob.startswith(b"PK\x03\x04"):
            try:
                nested_zip_budget = MAX_PICKLE_SCAN_BYTES
                with zipfile.ZipFile(io.BytesIO(blob)) as zf:
                    for info in zf.infolist()[:MAX_ZIP_ENTRIES]:
                        if info.file_size <= nested_zip_budget:
                            member = zf.read(info)
                            nested_zip_budget -= len(member)
                            if (
                                _is_pickle_start(member)
                                or info.filename.lower().endswith(".pkl")
                                or (len(member) >= 6 and looks_like_pickle_magic(member[:64]))
                            ):
                                _, nf = scan_pickle_bytes(member, f"{label}:{info.filename}", _depth=depth)
                                findings.extend(nf)
            except Exception:
                pass
        else:
            nmeta, nf = scan_pickle_bytes(blob, label, _depth=depth)
            meta["imports"] = sorted(set(meta["imports"]) | set(nmeta["imports"]))[:50]
            findings.extend(nf)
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

    if stream_error:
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
                        f"Pickle stream intentionally corrupted after {op_count} opcodes ({stream_error}) following "
                        "executable payload opcodes—matching the ReversingLabs nullifAI Picklescan bypass technique."
                    ),
                    evidence=f"opcodes_before_error={op_count}, error={stream_error[:140]}",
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
                    detail=f"pickletools halted after {op_count} opcodes: {stream_error}",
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
    if label.lower().endswith(".bin") and not (
        head.startswith((b"PK\x03\x04", b"7z\xbc\xaf\x27\x1c")) or looks_like_pickle_magic(head) or _parses_as_pickle(sample)
    ):
        # Plenty of .bin files are raw data (CoreML weights, tokenizer blobs, old ggml); torch.load would reject them too.
        return {"format": "binary_data", "size_bytes": size}, []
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
        meta["container"] = "pytorch_zip"
        zmeta, zfindings = scan_zip_archive(label if fileobj is not None else path, is_pytorch_zip=True, fileobj=fileobj, size=size)
        meta.update(zmeta)
        findings.extend(zfindings)
    elif head[:2] in (b"\x78\x01", b"\x78\x5e", b"\x78\x9c", b"\x78\xda") or head.startswith((b"ZF", b"\xfd7zXZ", b"BZh", b"\x1f\x8b", b"\x28\xb5\x2f\xfd")):
        meta["container"] = "compressed"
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
    else:
        with _open() as f:
            f.seek(0)
            pmeta, pfindings = scan_pickle_bytes(f, label, total_size=size)
        meta.update(pmeta)
        findings.extend(pfindings)
    if len(findings) == 1 and meta.get("container") != "compressed" and (meta.get("opcodes") or meta.get("pickled_members")):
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


def _scan_npy_stream(stream: Any, location: str, total_size: int | None) -> list[Finding]:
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
    descr = re.search(rb"'descr'\s*:\s*('[^']*'|\[)", header)
    if not descr or b"O" not in descr.group(1) and descr.group(1) != b"[":
        return []
    _, found = scan_pickle_bytes(stream, location, total_size=None if total_size is None else max(0, total_size - used))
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


def looks_like_pickle_magic(head: bytes) -> bool:
    """Detect raw Python pickle magic bytes (protocols 2-5 or protocol 0 GLOBAL) regardless of extension."""
    if len(head) >= 2 and head[0] == 0x80 and head[1] in (2, 3, 4, 5):
        return True
    if head.startswith(b"c") and b"\n" in head[:64]:
        # Protocol 0 GLOBAL: c<module>\n<attr>\n
        first_line = head[1 : head.index(b"\n")]
        if first_line and all(32 < b < 127 for b in first_line) and re.match(rb"^[A-Za-z_][A-Za-z0-9_.]*$", first_line):
            return True
    return False


# ---------------------------------------------------------------------------
# 2. SafeTensors Header, Offset Bounds & Trailing Overlay Validator
# ---------------------------------------------------------------------------
# Bytes per element (sub-byte types are checked against whole bytes, rounding up).
SAFETENSORS_DTYPE_BITS = {
    "BOOL": 8, "U8": 8, "I8": 8, "F8_E5M2": 8, "F8_E4M3": 8, "F8_E8M0": 8, "I16": 16, "U16": 16, "F16": 16,
    "BF16": 16, "I32": 32, "U32": 32, "F32": 32, "I64": 64, "U64": 64, "F64": 64, "C64": 64, "F6_E2M3": 6,
    "F6_E3M2": 6, "F4": 4,
}


def _scan_region(f: Any, start: int, length: int, budget: list[int]) -> tuple[int | None, bytes, bool]:
    """Find the first non-zero byte in [start, start+length) of a seekable file, in 1 MiB chunks.

    Returns (offset or None, up to 4 KiB from that offset, whether the whole region was read).
    A read error (e.g. a remote byte budget running out) counts as "not fully read", never as clean.
    """
    pos, end = start, start + length
    try:
        while pos < end:
            if budget[0] <= 0:
                return None, b"", False
            f.seek(pos)
            chunk = f.read(min(end - pos, 1024 * 1024, budget[0]))
            if not chunk:
                return None, b"", False
            budget[0] -= len(chunk)
            stripped = chunk.lstrip(b"\x00")
            if stripped:
                at = pos + len(chunk) - len(stripped)
                return at, stripped[:4096], True
            pos += len(chunk)
    except OSError:
        return None, b"", False
    return None, b"", True


def scan_safetensors_file(
    path: Path, *, fileobj: Any = None, size: int | None = None, name: str | None = None
) -> tuple[dict[str, Any], list[Finding]]:
    """Validate SafeTensors JSON header, tensor byte offsets, metadata, and trailing overlays.

    `fileobj`/`size`/`name` let the remote scanner pass an HTTP Range reader instead of a local path.
    """
    findings: list[Finding] = []
    label = name or path.name
    size = size if size is not None else path.stat().st_size
    meta: dict[str, Any] = {"format": "safetensors", "size_bytes": size}
    # Every byte no tensor uses (gaps, tail) is read: up to 512 MiB locally; remote readers have their own cap.
    region_budget = [512 * 1024 * 1024]
    regions_incomplete = False

    try:
        with (contextlib.nullcontext(fileobj) if fileobj is not None else path.open("rb")) as f:
            raw_len = f.read(8)
            if len(raw_len) < 8:
                raise ValueError("File smaller than 8-byte SafeTensors header prefix")
            (hlen,) = struct.unpack("<Q", raw_len)
            if hlen == 0 or hlen > MAX_SAFETENSORS_HEADER or 8 + hlen > size:
                findings.append(
                    Finding(
                        rule_id="PS-ST-001",
                        category="safetensors_malformed_header",
                        severity="HIGH",
                        confidence="HIGH",
                        title="Invalid or oversized SafeTensors header length",
                        location=label,
                        detail=f"Header length {hlen:,} bytes is invalid for file size {size:,} bytes.",
                        remediation="Do not load; verify against upstream SHA-256.",
                        owasp_llm="LLM04:2025 Supply Chain",
                    )
                )
                return meta, findings

            dup_keys: list[str] = []

            def _detect_dup_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
                out_d: dict[str, Any] = {}
                for k, v in pairs:
                    if k in out_d:
                        dup_keys.append(k)
                    out_d[k] = v
                return out_d

            header = json.loads(f.read(hlen).decode("utf-8"), object_pairs_hook=_detect_dup_pairs)
            if not isinstance(header, dict):
                raise ValueError("SafeTensors header JSON is not an object")

            if dup_keys:
                findings.append(
                    Finding(
                        rule_id="PS-ST-004",
                        category="safetensors_duplicate_json_key",
                        severity="HIGH",
                        confidence="HIGH",
                        title="Duplicate JSON keys inside SafeTensors header (parser-confusion attack)",
                        location=label,
                        detail=f"SafeTensors JSON header repeats key(s): {', '.join(dup_keys[:6])}. Different JSON parsers resolve duplicates inconsistently.",
                        evidence=", ".join(dup_keys[:8]),
                        remediation="Reject malformed SafeTensors header and verify against upstream SHA-256.",
                        mitre_atlas="AML.T0010",
                        owasp_llm="LLM04:2025 Supply Chain",
                    )
                )

            data_start = 8 + hlen
            max_end = 0
            tensor_count = 0
            oob_tensors: list[str] = []
            st_ranges: list[tuple[int, int, str]] = []
            size_mismatch: list[str] = []
            for key, val in header.items():
                if key == "__metadata__":
                    continue
                tensor_count += 1
                if not isinstance(val, dict) or "data_offsets" not in val:
                    oob_tensors.append(key)
                    continue
                offsets = val["data_offsets"]
                if (
                    not isinstance(offsets, list)
                    or len(offsets) != 2
                    or not all(isinstance(x, int) and not isinstance(x, bool) for x in offsets)
                    or offsets[0] < 0
                    or offsets[1] < offsets[0]
                    or data_start + offsets[1] > size
                ):
                    oob_tensors.append(key)
                else:
                    max_end = max(max_end, offsets[1])
                    if offsets[1] > offsets[0]:
                        st_ranges.append((offsets[0], offsets[1], key))
                    shape, bits = val.get("shape"), SAFETENSORS_DTYPE_BITS.get(str(val.get("dtype")))
                    if bits and isinstance(shape, list) and all(isinstance(d, int) and not isinstance(d, bool) and d >= 0 for d in shape):
                        count = 1
                        for d in shape:
                            count *= d
                        if (count * bits + 7) // 8 != offsets[1] - offsets[0]:
                            size_mismatch.append(key)

            if st_ranges:
                st_ranges.sort(key=lambda x: x[0])
                overlaps = [
                    f"{st_ranges[i - 1][2]}[{st_ranges[i - 1][0]}:{st_ranges[i - 1][1]}] overlaps {st_ranges[i][2]}[{st_ranges[i][0]}:]"
                    for i in range(1, len(st_ranges))
                    if st_ranges[i][0] < st_ranges[i - 1][1]
                ]
                if overlaps:
                    findings.append(
                        Finding(
                            rule_id="PS-ST-005",
                            category="safetensors_overlapping_offsets",
                            severity="HIGH",
                            confidence="HIGH",
                            title="Overlapping tensor byte ranges in SafeTensors header",
                            location=label,
                            detail=f"SafeTensors header declares overlapping tensor regions: {'; '.join(overlaps[:3])}.",
                            evidence="; ".join(overlaps[:3]),
                            remediation="Reject malformed SafeTensors artifact.",
                            mitre_atlas="AML.T0010",
                            owasp_llm="LLM04:2025 Supply Chain",
                        )
                    )
                else:
                    # Check inter-tensor slack space (unreferenced non-zero payloads hidden between tensors)
                    # The format forbids holes, so any unreferenced byte between tensors is suspect.
                    gaps: list[tuple[int, int]] = []
                    if st_ranges[0][0] > 0:
                        gaps.append((0, st_ranges[0][0]))
                    for i in range(1, len(st_ranges)):
                        gap_len = st_ranges[i][0] - st_ranges[i - 1][1]
                        if gap_len > 0:
                            gaps.append((st_ranges[i - 1][1], gap_len))
                    if gaps:
                        meta["unreferenced_gap_bytes"] = sum(g for _, g in gaps)
                    for rel_off, gap_len in gaps:
                        at, sample, complete = _scan_region(f, data_start + rel_off, gap_len, region_budget)
                        if not complete:
                            regions_incomplete = True
                        if at is not None:
                            magic_hit = find_magic(sample)
                            findings.append(
                                Finding(
                                    rule_id="PS-ST-006",
                                    category="safetensors_inter_tensor_slack_payload",
                                    severity="CRITICAL" if magic_hit else "HIGH",
                                    confidence="HIGH",
                                    title="Hidden non-zero payload found in inter-tensor slack space inside SafeTensors file",
                                    location=label,
                                    detail=(
                                        f"Found non-zero bytes at offset {at:,} inside a {gap_len:,}-byte region no tensor uses"
                                        + (f", matching {magic_hit}." if magic_hit else ".")
                                    ),
                                    evidence=f"gap_offset={data_start + rel_off}, gap_bytes={gap_len}, head_hex={sample[:20].hex()}",
                                    remediation="Quarantine this file; standard SafeTensors packs tensors contiguously with zero slack payloads.",
                                    mitre_atlas="AML.T0010",
                                    owasp_llm="LLM04:2025 Supply Chain",
                                )
                            )
                            break

            meta["tensors"] = tensor_count
            meta["header_bytes"] = hlen
            expected_eof = data_start + max_end
            meta["expected_eof"] = expected_eof

            if size_mismatch:
                findings.append(
                    Finding(
                        rule_id="PS-ST-007",
                        category="safetensors_shape_size_mismatch",
                        severity="MEDIUM",
                        confidence="HIGH",
                        title="SafeTensors tensor byte range does not match its dtype and shape",
                        location=label,
                        detail=f"{len(size_mismatch)} tensor(s) declare a byte range that differs from shape x dtype: {', '.join(size_mismatch[:5])}.",
                        remediation="The safetensors library rejects such files; verify against the upstream SHA-256.",
                        owasp_llm="LLM04:2025 Supply Chain",
                    )
                )

            if oob_tensors:
                findings.append(
                    Finding(
                        rule_id="PS-ST-002",
                        category="safetensors_oob_offset",
                        severity="HIGH",
                        confidence="HIGH",
                        title="SafeTensors header declares out-of-bounds or malformed tensor offsets",
                        location=label,
                        detail=f"{len(oob_tensors)} tensor(s) have invalid/out-of-bounds data_offsets: {', '.join(oob_tensors[:5])}",
                        remediation="Reject this file; corrupted or weaponized SafeTensors header.",
                        owasp_llm="LLM04:2025 Supply Chain",
                    )
                )

            trailing = size - expected_eof
            if trailing > 0 and not oob_tensors:
                at, stripped, complete = _scan_region(f, expected_eof, trailing, region_budget)
                if not complete:
                    regions_incomplete = True
                if at is not None:
                    magic_hit = find_magic(stripped)
                    findings.append(
                        Finding(
                            rule_id="PS-ST-003",
                            category="safetensors_eof_overlay",
                            severity="CRITICAL" if magic_hit else "HIGH",
                            confidence="HIGH",
                            title="Unreferenced trailing payload appended after SafeTensors tensor data",
                            location=label,
                            detail=(
                                f"Found {trailing:,} unreferenced trailing bytes after SafeTensors tensor end"
                                + (f" matching {magic_hit}." if magic_hit else ".")
                            ),
                            evidence=f"trailing_bytes={trailing}, head_hex={stripped[:24].hex()}",
                            remediation="Inspect or discard this artifact; standard SafeTensors files end cleanly at max data_offset.",
                            mitre_atlas="AML.T0010",
                            owasp_llm="LLM04:2025 Supply Chain",
                        )
                    )

            if regions_incomplete:
                findings.append(
                    Finding(
                        rule_id="PS-ST-009",
                        category="safetensors_partially_checked",
                        severity="MEDIUM",
                        confidence="HIGH",
                        title="Bytes no tensor uses were only partly checked",
                        location=label,
                        detail="Some unused regions (gaps or the file tail) could not be read in full, so hidden data there "
                        "was not ruled out.",
                        remediation="Scan the downloaded file locally, or compare its SHA-256 with the upstream release.",
                        owasp_llm="LLM04:2025 Supply Chain",
                    )
                )

            st_meta = header.get("__metadata__")
            if st_meta is not None and not (isinstance(st_meta, dict) and all(isinstance(v, str) for v in st_meta.values())):
                findings.append(
                    Finding(
                        rule_id="PS-ST-008",
                        category="safetensors_bad_metadata",
                        severity="MEDIUM",
                        confidence="HIGH",
                        title="SafeTensors __metadata__ is not a string-to-string map",
                        location=f"{label}:__metadata__",
                        detail="The format allows only string values in __metadata__; other types confuse parsers.",
                        remediation="Verify the file against the upstream SHA-256.",
                        owasp_llm="LLM04:2025 Supply Chain",
                    )
                )
            if isinstance(st_meta, dict) and st_meta:
                meta["metadata_keys"] = sorted(st_meta.keys())[:30]
                meta_text = json.dumps(st_meta, ensure_ascii=False)
                findings.extend(run_pattern_rules(meta_text, f"{label}:__metadata__", TEMPLATE_RULES))
                findings.extend(check_hidden_unicode(meta_text, f"{label}:__metadata__"))
    except OSError:
        raise   # could not read the file (disk error, HTTP 401/404...): a scan error, not a malformed file
    except Exception as exc:
        findings.append(
            Finding(
                rule_id="PS-ST-000",
                category="safetensors_parse_error",
                severity="HIGH",
                confidence="HIGH",
                title="Failed to parse SafeTensors file",
                location=label,
                detail=str(exc),
                remediation="Verify file integrity before loading.",
                owasp_llm="LLM04:2025 Supply Chain",
            )
        )
    return meta, findings


# ---------------------------------------------------------------------------
# 3. ZIP / PyTorch Archive Inspector
# ---------------------------------------------------------------------------
def scan_zip_archive(
    path: Path | str,
    *,
    is_pytorch_zip: bool = False,
    fileobj: Any = None,
    size: int | None = None,
) -> tuple[dict[str, Any], list[Finding]]:
    """Inspect a ZIP / PyTorch / NumPy .npz / Keras archive. `fileobj` lets callers pass a remote Range reader."""
    findings: list[Finding] = []
    meta: dict[str, Any] = {"entries": 0}
    name = Path(path).name if not isinstance(path, str) or fileobj is None else path
    try:
        with zipfile.ZipFile(fileobj if fileobj is not None else path, "r") as zf:
            infos = zf.infolist()
            meta["entries"] = len(infos)
            if len(infos) > MAX_ZIP_ENTRIES:
                findings.append(
                    Finding(
                        rule_id="PS-ZIP-001",
                        category="zip_bomb_entry_count",
                        severity="HIGH",
                        confidence="HIGH",
                        title="Archive contains abnormal number of entries",
                        location=name,
                        detail=f"Archive lists {len(infos):,} entries (cap {MAX_ZIP_ENTRIES:,}).",
                        remediation="Do not extract this archive.",
                    )
                )
                return meta, findings

            total_uncomp = sum(i.file_size for i in infos)
            comp = max(1, size if size is not None else Path(path).stat().st_size)
            if total_uncomp > MAX_ZIP_UNCOMPRESSED_BYTES and (total_uncomp / comp) > 40:
                findings.append(
                    Finding(
                        rule_id="PS-ZIP-002",
                        category="zip_bomb",
                        severity="HIGH",
                        confidence="HIGH",
                        title="Extreme archive compression ratio (Zip-Bomb indicator)",
                        location=name,
                        detail=f"Uncompressed size {total_uncomp / 1e9:.2f} GB ({total_uncomp / comp:.0f}x ratio).",
                        remediation="Do not extract untrusted archive.",
                    )
                )
                return meta, findings

            seen_names: set[str] = set()
            dup_names: list[str] = []
            for info in infos:
                nm = info.filename
                if nm in seen_names:
                    dup_names.append(nm)
                seen_names.add(nm)

                # Detect embedded UNIX symlinks (mode 0o120000 in upper 16 bits of external_attr)
                if ((info.external_attr >> 16) & 0o170000) == 0o120000:
                    findings.append(
                        Finding(
                            rule_id="PS-ZIP-007",
                            category="zip_symlink_escape",
                            severity="HIGH",
                            confidence="HIGH",
                            title="Embedded UNIX symlink inside archive (Zip-Symlink escape vector)",
                            location=f"{name}:{nm}",
                            detail=f"Archive entry `{nm}` is a symbolic link; extracting it can redirect writes outside the target directory.",
                            remediation="Do not extract untrusted archives containing symlinks.",
                            mitre_atlas="AML.T0010",
                            owasp_llm="LLM04:2025 Supply Chain",
                        )
                    )

                norm_nm = nm.replace("\\", "/")
                if nm.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:", nm) or ".." in Path(norm_nm).parts:
                    findings.append(
                        Finding(
                            rule_id="PS-ZIP-003",
                            category="zip_slip",
                            severity="CRITICAL",
                            confidence="HIGH",
                            title="Path traversal entry inside archive (Zip-Slip)",
                            location=f"{name}:{nm}",
                            detail=f"Archive entry `{nm}` escapes destination directory.",
                            remediation="Do not extract this archive.",
                        )
                    )
                    continue

                low = nm.lower()
                if re.search(r"\.(pdf|txt|doc|docx|jpg|png|gguf|safetensors|json)\.(exe|scr|bat|cmd|ps1|vbs|js|hta)$", low):
                    findings.append(
                        Finding(
                            rule_id="PS-ZIP-004",
                            category="double_extension_masquerade",
                            severity="CRITICAL",
                            confidence="HIGH",
                            title="Masquerading double-extension executable in archive",
                            location=f"{name}:{nm}",
                            detail=f"Entry `{nm}` uses a deceptive double extension.",
                            remediation="Quarantine archive.",
                        )
                    )

                ext = Path(low).suffix
                if info.is_dir() or _is_raw_tensor_storage(low):
                    continue
                pickle_capable = is_pytorch_zip or name.lower().endswith((".npz", ".keras", ".pt", ".pth", ".ckpt", ".bin"))
                member_err_sev = "HIGH" if pickle_capable else "MEDIUM"
                if info.header_offset < 0 or info.header_offset >= comp:
                    findings.append(
                        Finding(
                            rule_id="PS-ZIP-000",
                            category="zip_parse_error",
                            severity=member_err_sev,
                            confidence="HIGH",
                            title="ZIP entry declares out-of-bounds header offset",
                            location=f"{name}:{nm}",
                            detail=f"Central directory offset {info.header_offset} is outside the {comp:,}-byte archive.",
                            remediation="Do not extract malformed archive.",
                        )
                    )
                    continue
                try:
                    with zf.open(info) as member:
                        head = member.read(max(2, len(b"\x93NUMPY")))
                    if low.endswith((".pkl", ".pickle")) or _is_pickle_start(head):
                        with zf.open(info) as member:
                            pmeta, pfindings = scan_pickle_bytes(member, f"{name}:{nm}", total_size=info.file_size)
                        meta["pickled_members"] = meta.get("pickled_members", 0) + 1
                        findings.extend(pfindings)
                    elif ext == ".npy" or head.startswith(b"\x93NUMPY"):
                        with zf.open(info) as member:
                            findings.extend(_scan_npy_stream(member, f"{name}:{nm}", info.file_size))
                    elif ext in BIN_EXTS and not is_pytorch_zip:
                        findings.append(
                            Finding(
                                rule_id="PS-ZIP-005",
                                category="archive_executable",
                                severity="MEDIUM",
                                confidence="HIGH",
                                title="Executable binary bundled inside archive",
                                location=f"{name}:{nm}",
                                detail=f"Contains binary file `{nm}` ({info.file_size:,} bytes).",
                                remediation="Verify authenticity and code signature before running.",
                            )
                        )
                    elif ext in SCRIPT_EXTS:
                        with zf.open(info) as member:
                            raw_script = member.read(512_001)
                        if len(raw_script) > 512_000 or info.file_size > 512_000:
                            findings.append(
                                Finding(
                                    rule_id="PS-ZIP-008",
                                    category="zip_oversized_script_member",
                                    severity="MEDIUM",
                                    confidence="HIGH",
                                    title="Archive script member exceeded 512 KiB inspection cap (only prefix scanned)",
                                    location=f"{name}:{nm}",
                                    detail=(
                                        f"Member `{nm}` ({info.file_size:,} bytes) exceeded the 512,000-byte inspection cap; "
                                        "only the leading 512,000 bytes were scanned."
                                    ),
                                    remediation="Inspect the full script manually before extracting or running.",
                                    mitre_atlas="AML.T0010",
                                    owasp_llm="LLM04:2025 Supply Chain",
                                )
                            )
                            raw_script = raw_script[:512_000]
                        txt = raw_script.decode("utf-8", errors="replace")
                        findings.extend(run_pattern_rules(txt, f"{name}:{nm}", SCRIPT_RULES))
                        findings.extend(check_hidden_unicode(txt, f"{name}:{nm}"))
                except OSError as exc:
                    if exc.errno != errno.EINVAL:
                        raise
                    findings.append(
                        Finding(
                            rule_id="PS-ZIP-000",
                            category="zip_parse_error",
                            severity=member_err_sev,
                            confidence="MEDIUM",
                            title="Failed to inspect ZIP member cleanly",
                            location=f"{name}:{nm}",
                            detail=str(exc),
                            remediation="Verify archive integrity; unreadable members can hide scanner-evasion payloads.",
                        )
                    )
                    continue
                except Exception as exc:
                    findings.append(
                        Finding(
                            rule_id="PS-ZIP-000",
                            category="zip_parse_error",
                            severity=member_err_sev,
                            confidence="MEDIUM",
                            title="Failed to inspect ZIP member cleanly",
                            location=f"{name}:{nm}",
                            detail=f"{type(exc).__name__}: {exc}",
                            remediation="Verify archive integrity; unreadable members can hide scanner-evasion payloads.",
                        )
                    )
                    continue

            if dup_names:
                has_exec_dup = any(
                    d.lower().endswith((".pkl", ".json", ".py", ".sh", ".ps1", ".exe")) for d in dup_names
                )
                findings.append(
                    Finding(
                        rule_id="PS-ZIP-006",
                        category="zip_duplicate_member_polyglot",
                        severity="CRITICAL" if has_exec_dup else "HIGH",
                        confidence="HIGH",
                        title="Duplicate archive member names detected (ZIP polyglot / scanner-confusion attack)",
                        location=name,
                        detail=(
                            f"Archive contains duplicate entries ({', '.join(sorted(set(dup_names))[:5])}). "
                            "Attackers duplicate `data.pkl` or `config.json` so naive scanners read the benign copy while loaders execute the malicious copy."
                        ),
                        evidence=", ".join(sorted(set(dup_names))[:6]),
                        remediation="Quarantine archive; legitimate PyTorch/Keras/ZIP bundles do not duplicate member paths.",
                        mitre_atlas="AML.T0010",
                        owasp_llm="LLM04:2025 Supply Chain",
                    )
                )
    except OSError as exc:
        if exc.errno != errno.EINVAL:
            raise   # real disk/HTTP/budget error: reported as a scan error by the caller
        findings.append(
            Finding(
                rule_id="PS-ZIP-000",
                category="zip_parse_error",
                severity="MEDIUM",
                confidence="MEDIUM",
                title="Failed to inspect ZIP archive cleanly",
                location=name,
                detail=str(exc),
                remediation="Verify archive integrity.",
            )
        )
    except Exception as exc:
        findings.append(
            Finding(
                rule_id="PS-ZIP-000",
                category="zip_parse_error",
                severity="MEDIUM",
                confidence="MEDIUM",
                title="Failed to inspect ZIP archive cleanly",
                location=name,
                detail=str(exc),
                remediation="Verify archive integrity.",
            )
        )
    return meta, findings


# ---------------------------------------------------------------------------
# 4. Ollama Modelfile & Hugging Face Config / Tokenizer Inspector
# ---------------------------------------------------------------------------
def scan_modelfile_text(text: str, location: str) -> tuple[dict[str, Any], list[Finding]]:
    """Inspect an Ollama Modelfile for Agent Takeout SYSTEM/TEMPLATE/MESSAGE poisoning."""
    findings: list[Finding] = []
    directives: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        m = re.match(r"^([A-Z]+)\s+(.*)$", stripped)
        if m:
            directives.append(m.group(1))
            if m.group(1) in ("FROM", "ADAPTER") and (".." in m.group(2) or m.group(2).startswith(("/", "\\"))):
                findings.append(
                    Finding(
                        rule_id="PS-MOD-001",
                        category="modelfile_path_traversal",
                        severity="MEDIUM",
                        confidence="MEDIUM",
                        title="Absolute or parent-traversing path in Ollama Modelfile",
                        location=location,
                        detail=f"Directive `{stripped[:120]}` references an absolute or parent path.",
                        evidence=stripped[:120],
                        remediation="Use relative filenames within the model directory.",
                        owasp_llm="LLM04:2025 Supply Chain",
                    )
                )

    findings.extend(run_pattern_rules(text, location, TEMPLATE_RULES))
    findings.extend(scan_jinja_template_structural(text, location))
    findings.extend(check_hidden_unicode(text, location))
    return {"format": "modelfile", "directives": sorted(set(directives))}, findings


def scan_hf_config_json(text: str, location: str) -> tuple[dict[str, Any], list[Finding]]:
    """Inspect config.json for auto_map / trust_remote_code arbitrary Python execution hooks."""
    findings: list[Finding] = []
    meta: dict[str, Any] = {"format": "hf_config"}
    try:
        data = json.loads(text)
    except Exception as exc:
        findings.append(
            Finding(
                rule_id="PS-CFG-000",
                category="invalid_json",
                severity="LOW",
                confidence="HIGH",
                title="Malformed JSON configuration file",
                location=location,
                detail=str(exc),
            )
        )
        return meta, findings

    if isinstance(data, dict):
        auto_map = data.get("auto_map")
        if isinstance(auto_map, dict) and auto_map:
            meta["auto_map"] = auto_map
            remote_refs = [f"{k}={v}" for k, v in auto_map.items()]
            cross_repo = [v for v in auto_map.values() if isinstance(v, str) and "--" in v]
            findings.append(
                Finding(
                    rule_id="PS-CFG-001",
                    category="trust_remote_code_surface",
                    severity="MEDIUM",
                    confidence="HIGH",
                    title="Model declares custom Python auto_map hooks (trust_remote_code execution surface)",
                    location=location,
                    detail=(
                        "config.json defines `auto_map`, which executes custom Python modules when loaded with "
                        "`trust_remote_code=True`."
                        + (
                            f" Some classes are loaded from another repository ({', '.join(cross_repo[:3])}); "
                            "that code is not part of this scan."
                            if cross_repo else ""
                        )
                    ),
                    evidence=", ".join(remote_refs[:6]),
                    remediation="Audit all referenced modeling/tokenizer .py files before ever setting trust_remote_code=True.",
                    mitre_atlas="AML.T0010",
                    owasp_llm="LLM04:2025 Supply Chain",
                )
            )
        findings.extend(check_hidden_unicode(text, location))
    return meta, findings


def extract_tokenizer_chat_templates(text: str) -> dict[str, str]:
    """Extract chat_template strings from a Hugging Face tokenizer_config.json."""
    templates: dict[str, str] = {}
    try:
        data = json.loads(text)
    except Exception:
        return templates
    if not isinstance(data, dict):
        return templates
    ct = data.get("chat_template")
    if isinstance(ct, str) and ct.strip():
        templates["tokenizer.chat_template"] = ct
    elif isinstance(ct, list):
        for idx, item in enumerate(ct):
            if isinstance(item, dict) and isinstance(item.get("template"), str):
                name = str(item.get("name") or f"variant_{idx}")
                key = "tokenizer.chat_template" if name == "default" else f"tokenizer.chat_template.{name}"
                templates[key] = item["template"]
    return templates


def scan_tokenizer_config_json(text: str, location: str) -> tuple[dict[str, str], list[Finding]]:
    """Inspect tokenizer_config.json chat_templates and auto_map hooks for Agent Takeout, SSTI & trust_remote_code."""
    findings: list[Finding] = []
    templates = extract_tokenizer_chat_templates(text)
    for key, tmpl in templates.items():
        loc = f"{location}:{key}"
        findings.extend(run_pattern_rules(tmpl, loc, TEMPLATE_RULES))
        findings.extend(scan_jinja_template_structural(tmpl, loc))
        findings.extend(check_hidden_unicode(tmpl, loc))
    _, cfg_findings = scan_hf_config_json(text, location)
    findings.extend(cfg_findings)
    return templates, findings


def scan_chat_template_json(text: str, location: str) -> tuple[dict[str, str], list[Finding]]:
    """chat_template.json ({"chat_template": "..."}), used by many newer and multimodal models."""
    return scan_tokenizer_config_json(text, location)


# ---------------------------------------------------------------------------
# 5. Keras (.keras / .h5) Lambda Layer RCE, ONNX Path Traversal & MCP Configs
# ---------------------------------------------------------------------------
def _json_has_keras_lambda(obj: Any, depth: int = 0) -> bool:
    if depth > 64:
        raise ValueError("Keras config.json nesting depth exceeded 64")
    if isinstance(obj, dict):
        if obj.get("class_name") == "Lambda":
            return True
        return any(_json_has_keras_lambda(v, depth + 1) for v in obj.values())
    if isinstance(obj, list):
        return any(_json_has_keras_lambda(item, depth + 1) for item in obj)
    return False


def scan_keras_file(
    path: Path,
    *,
    fileobj: Any = None,
    size: int | None = None,
    name: str | None = None,
) -> tuple[dict[str, Any], list[Finding]]:
    """Inspect Keras .keras (ZIP) or .h5 (HDF5) models for arbitrary-code Lambda layers.

    `fileobj`/`size`/`name` let the remote scanner pass an HTTP Range reader for `.keras` zips.
    """
    findings: list[Finding] = []
    label = name or path.name
    actual_size = size if size is not None else path.stat().st_size
    meta: dict[str, Any] = {"format": "keras", "size_bytes": actual_size}
    lambda_found = False

    if fileobj is not None:
        fileobj.seek(0)
        is_zip = zipfile.is_zipfile(fileobj)
        fileobj.seek(0)
    else:
        is_zip = zipfile.is_zipfile(path)

    if is_zip:
        meta["container"] = "keras_zip"
        zmeta, zfindings = scan_zip_archive(
            label if fileobj is not None else path,
            fileobj=fileobj,
            size=actual_size,
        )
        meta.update(zmeta)
        findings.extend(zfindings)
        try:
            if fileobj is not None:
                fileobj.seek(0)
            with zipfile.ZipFile(fileobj if fileobj is not None else path, "r") as zf:
                # Inspect exact root config.json first and all other config.json members (defeats decoy assets/config.json)
                cfg_infos = [
                    info for info in zf.infolist()
                    if info.filename.replace("\\", "/") == "config.json"
                    or info.filename.replace("\\", "/").endswith("/config.json")
                ]
                cfg_infos.sort(key=lambda i: (i.filename.replace("\\", "/") != "config.json", i.filename))
                for info in cfg_infos:
                    raw_config = ""
                    try:
                        with zf.open(info) as cf:
                            raw_config = cf.read(4 * 1024 * 1024).decode("utf-8", errors="replace")
                        parsed = json.loads(raw_config)
                        if _json_has_keras_lambda(parsed):
                            lambda_found = True
                            break
                    except Exception as exc:
                        if re.search(r'"class_name"\s*:\s*"Lambda"', raw_config):
                            lambda_found = True
                            break
                        findings.append(
                            Finding(
                                rule_id="PS-KRS-002",
                                category="keras_config_unreadable",
                                severity="HIGH",
                                confidence="HIGH",
                                title="Keras archive config.json could not be parsed for Lambda layer inspection",
                                location=f"{label}:{info.filename}",
                                detail=f"Could not read or parse `{info.filename}` ({type(exc).__name__}: {exc}); Lambda layer RCE was not ruled out.",
                                remediation="Do not load this Keras archive with safe_mode=False; inspect config.json manually.",
                                mitre_atlas="AML.T0010",
                                owasp_llm="LLM04:2025 Supply Chain",
                            )
                        )
        except OSError as exc:
            if exc.errno != errno.EINVAL:
                raise
            findings.append(
                Finding(
                    rule_id="PS-KRS-002",
                    category="keras_config_unreadable",
                    severity="HIGH",
                    confidence="HIGH",
                    title="Keras archive could not be opened for Lambda layer inspection",
                    location=label,
                    detail=str(exc),
                    remediation="Do not load this Keras archive with safe_mode=False.",
                    mitre_atlas="AML.T0010",
                    owasp_llm="LLM04:2025 Supply Chain",
                )
            )
        except Exception as exc:
            findings.append(
                Finding(
                    rule_id="PS-KRS-002",
                    category="keras_config_unreadable",
                    severity="HIGH",
                    confidence="HIGH",
                    title="Keras archive could not be inspected for Lambda layers",
                    location=label,
                    detail=f"{type(exc).__name__}: {exc}",
                    remediation="Do not load this Keras archive with safe_mode=False.",
                    mitre_atlas="AML.T0010",
                    owasp_llm="LLM04:2025 Supply Chain",
                )
            )
    else:
        meta["container"] = "hdf5_or_raw"
        # Scan up to 4 MiB of header/attribute JSON inside HDF5 for serialized Lambda layers (never loads full file)
        with (contextlib.nullcontext(fileobj) if fileobj is not None else path.open("rb")) as f:
            if fileobj is not None:
                f.seek(0)
            chunk = f.read(4 * 1024 * 1024)
        raw_config = chunk.decode("latin-1", errors="ignore")
        if raw_config and re.search(r'"class_name"\s*:\s*"(?:Lambda|Lamb\\u0064a)"', raw_config):
            lambda_found = True

    if lambda_found:
        findings.append(
            Finding(
                rule_id="PS-KRS-001",
                category="keras_lambda_code_exec",
                severity="CRITICAL",
                confidence="HIGH",
                title="Keras Lambda layer embeds executable Python bytecode",
                location=label,
                detail=(
                    "Model config declares a Keras `Lambda` layer. Deserializing Lambda layers executes embedded "
                    "marshaled Python bytecode when safe_mode=False or on legacy Keras loaders."
                ),
                evidence='"class_name": "Lambda"',
                remediation="Do not load untrusted Keras files with safe_mode=False; prefer SafeTensors or GGUF.",
                mitre_atlas="AML.T0010",
                owasp_llm="LLM04:2025 Supply Chain",
            )
        )
    return meta, findings


def scan_onnx_file(path: Path) -> tuple[dict[str, Any], list[Finding]]:
    """Inspect an ONNX protobuf model for external_data path-traversal exploits (CVE-2024/2025/2026 class)."""
    findings: list[Finding] = []
    size = path.stat().st_size
    meta: dict[str, Any] = {"format": "onnx", "size_bytes": size}
    with path.open("rb") as f:
        sample = f.read(8 * 1024 * 1024)
    text_view = sample.decode("latin-1", errors="ignore")

    # ONNX TensorProto.external_data stores key="location", value="<relative or traversed path>"
    traversal_hits = re.findall(
        r"location.{0,16}?((?:\.\.[/\\])+[^\x00-\x1f\"'<>]{1,120}|(?:/etc/|/root/|/home/|C:\\Windows\\|C:/Windows/)[^\x00-\x1f\"'<>]{1,120})",
        text_view,
        flags=re.I,
    )
    if traversal_hits:
        findings.append(
            Finding(
                rule_id="PS-ONNX-001",
                category="onnx_external_data_traversal",
                severity="CRITICAL",
                confidence="HIGH",
                title="ONNX external_data path traversal detected",
                location=path.name,
                detail="ONNX tensor metadata references an external_data path escaping the model directory (arbitrary file read exploit).",
                evidence=", ".join(traversal_hits[:3])[:200],
                remediation="Do not load this ONNX graph in ONNX Runtime; quarantine the artifact.",
                mitre_atlas="AML.T0010",
                owasp_llm="LLM04:2025 Supply Chain",
            )
        )
    return meta, findings


def scan_mcp_json(text: str, location: str) -> tuple[dict[str, Any], list[Finding]]:
    """Inspect MCP server config / tool schema / agent plugin JSON for MCPTox poisoning & unsafe launchers."""
    findings: list[Finding] = []
    meta: dict[str, Any] = {"format": "mcp_or_tool_json"}
    findings.extend(run_pattern_rules(text, location, MCP_TOOL_RULES))
    findings.extend(run_pattern_rules(text, location, TEMPLATE_RULES))
    findings.extend(check_hidden_unicode(text, location))
    return meta, findings


# ---------------------------------------------------------------------------
# 6. Sharded Index JSON, LoRA Adapter Config, Packaging Manifests & Tarballs
# ---------------------------------------------------------------------------
def scan_index_json(text: str, location: str) -> tuple[dict[str, Any], list[Finding]]:
    """Validate model.safetensors.index.json / pytorch_model.bin.index.json weight_map paths and keys."""
    findings: list[Finding] = []
    meta: dict[str, Any] = {"format": "shard_index"}
    dup_keys: list[str] = []

    def _dup_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                dup_keys.append(k)
            out[k] = v
        return out

    try:
        data = json.loads(text, object_pairs_hook=_dup_hook)
    except Exception as exc:
        findings.append(
            Finding(
                rule_id="PS-IDX-000",
                category="invalid_shard_index",
                severity="LOW",
                confidence="HIGH",
                title="Malformed sharded model index JSON",
                location=location,
                detail=str(exc),
            )
        )
        return meta, findings

    if dup_keys:
        findings.append(
            Finding(
                rule_id="PS-IDX-002",
                category="shard_index_duplicate_key",
                severity="HIGH",
                confidence="HIGH",
                title="Duplicate JSON keys in sharded model index (parser-confusion vector)",
                location=location,
                detail=f"Index file repeats key(s): {', '.join(dup_keys[:6])}.",
                evidence=", ".join(dup_keys[:8]),
                remediation="Reject malformed shard index and verify against upstream checksums.",
                mitre_atlas="AML.T0010",
                owasp_llm="LLM04:2025 Supply Chain",
            )
        )

    if isinstance(data, dict) and isinstance(data.get("weight_map"), dict):
        wmap = data["weight_map"]
        shards = sorted({str(v) for v in wmap.values() if isinstance(v, str)})
        meta["shards"] = len(shards)
        bad_shards = [
            s for s in shards
            if s.startswith(("/", "\\"))
            or re.match(r"^[A-Za-z]:", s)
            or re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", s)
            or ".." in Path(s.replace("\\", "/")).parts
        ]
        if bad_shards:
            findings.append(
                Finding(
                    rule_id="PS-IDX-001",
                    category="shard_index_path_traversal",
                    severity="CRITICAL",
                    confidence="HIGH",
                    title="Shard weight_map references traversing, absolute, or remote path",
                    location=location,
                    detail=f"weight_map points outside the model directory: {', '.join(bad_shards[:4])}.",
                    evidence=", ".join(bad_shards[:5])[:200],
                    remediation="Do not load this sharded checkpoint; shard paths must stay inside the model folder.",
                    mitre_atlas="AML.T0010",
                    owasp_llm="LLM04:2025 Supply Chain",
                )
            )
    findings.extend(check_hidden_unicode(text, location))
    return meta, findings


def scan_adapter_config_json(text: str, location: str) -> tuple[dict[str, Any], list[Finding]]:
    """Inspect PEFT/LoRA adapter_config.json for unsafe base_model_name_or_path redirection."""
    findings: list[Finding] = []
    meta: dict[str, Any] = {"format": "lora_adapter_config"}
    try:
        data = json.loads(text)
    except Exception:
        return meta, findings
    if isinstance(data, dict):
        base = data.get("base_model_name_or_path")
        if isinstance(base, str) and base.strip():
            b = base.strip()
            meta["base_model_name_or_path"] = b[:160]
            is_bad = (
                ".." in Path(b.replace("\\", "/")).parts
                or b.startswith(("/", "\\"))
                or bool(re.match(r"^[A-Za-z]:", b))
                or (b.lower().startswith(("http://", "https://")) and "huggingface.co/" not in b.lower())
            )
            if is_bad:
                findings.append(
                    Finding(
                        rule_id="PS-ADP-001",
                        category="lora_adapter_unsafe_base_path",
                        severity="HIGH",
                        confidence="HIGH",
                        title="LoRA adapter_config.json points base_model_name_or_path to traversing, absolute, or external URL",
                        location=location,
                        detail=f"`base_model_name_or_path` is `{b[:140]}` instead of a standard Hugging Face repo ID.",
                        evidence=b[:160],
                        remediation="Inspect the adapter config and pin the intended base model explicitly when loading.",
                        mitre_atlas="AML.T0010",
                        owasp_llm="LLM04:2025 Supply Chain",
                    )
                )
        _, cfg_findings = scan_hf_config_json(text, location)
        findings.extend(cfg_findings)
    return meta, findings


def scan_requirements_txt(text: str, location: str) -> tuple[dict[str, Any], list[Finding]]:
    """Inspect requirements.txt bundled in a model repo for URL/VCS/custom-index dependency hijacks."""
    findings: list[Finding] = []
    risky_lines: list[tuple[int, str]] = []
    for idx, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if (
            re.search(r"(git\+|hg\+|svn\+|bzr\+|https?://|file://)", line, re.I)
            or re.search(r"--(?:extra-)?index-url|--find-links|-f\s+", line, re.I)
            or re.search(r"^(?:-e|--editable)\s+.*(?:\.\.|/|\\)", line, re.I)
        ):
            risky_lines.append((idx, line[:140]))
    if risky_lines:
        findings.append(
            Finding(
                rule_id="PS-PKG-001",
                category="model_package_unpinned_external_dependency",
                severity="HIGH",
                confidence="HIGH",
                title="Model requirements.txt installs packages from direct URL, VCS, custom index, or parent path",
                location=location,
                detail=(
                    f"Found {len(risky_lines)} external/unpinned dependency directive(s). "
                    "Running `pip install -r requirements.txt` executes remote build hooks immediately."
                ),
                evidence="; ".join(f"L{ln}: {s}" for ln, s in risky_lines[:3])[:220],
                remediation="Do not run `pip install -r` on untrusted model repos without auditing every package source.",
                mitre_atlas="AML.T0010",
                owasp_llm="LLM04:2025 Supply Chain",
                line=risky_lines[0][0],
            )
        )
    findings.extend(check_hidden_unicode(text, location))
    return {"format": "requirements_txt"}, findings


def scan_tar_archive(path: Path) -> tuple[dict[str, Any], list[Finding]]:
    """Read-only inspection of .tar/.tar.gz/.tgz/.tar.bz2/.tar.xz archives (never extracts to disk)."""
    findings: list[Finding] = []
    meta: dict[str, Any] = {"format": "tar_archive", "entries": 0}
    try:
        with tarfile.open(path, mode="r:*") as tf:
            members: list[tarfile.TarInfo] = []
            for m in tf:
                members.append(m)
                if len(members) > MAX_ZIP_ENTRIES:
                    findings.append(
                        Finding(
                            rule_id="PS-TAR-004",
                            category="tar_bomb_entry_count",
                            severity="HIGH",
                            confidence="HIGH",
                            title="Tar archive exceeds entry count safety cap",
                            location=path.name,
                            detail=f"Archive contains more than {MAX_ZIP_ENTRIES:,} entries.",
                            remediation="Do not extract untrusted archive.",
                        )
                    )
                    return meta, findings

            meta["entries"] = len(members)
            total_size = sum(max(0, m.size) for m in members)
            comp = max(1, path.stat().st_size)
            if total_size > MAX_ZIP_UNCOMPRESSED_BYTES and (total_size / comp) > 40:
                findings.append(
                    Finding(
                        rule_id="PS-TAR-004",
                        category="tar_decompression_bomb",
                        severity="HIGH",
                        confidence="HIGH",
                        title="Extreme tar compression ratio (decompression bomb indicator)",
                        location=path.name,
                        detail=f"Declared uncompressed size {total_size / 1e9:.2f} GB ({total_size / comp:.0f}x ratio).",
                        remediation="Do not extract untrusted archive.",
                    )
                )
                return meta, findings

            seen_names: set[str] = set()
            dup_names: list[str] = []
            read_budget = MAX_PICKLE_SCAN_BYTES
            for m in members:
                nm = m.name
                if nm in seen_names:
                    dup_names.append(nm)
                seen_names.add(nm)

                if nm.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:", nm) or ".." in Path(nm.replace("\\", "/")).parts:
                    findings.append(
                        Finding(
                            rule_id="PS-TAR-001",
                            category="tar_slip",
                            severity="CRITICAL",
                            confidence="HIGH",
                            title="Path traversal entry inside tar archive (Tar-Slip)",
                            location=f"{path.name}:{nm}",
                            detail=f"Archive entry `{nm}` escapes the destination directory.",
                            remediation="Do not extract this archive.",
                            mitre_atlas="AML.T0010",
                            owasp_llm="LLM04:2025 Supply Chain",
                        )
                    )
                    continue

                if m.issym() or m.islnk() or m.isdev():
                    kind = "symlink" if m.issym() else ("hardlink" if m.islnk() else "device/FIFO")
                    findings.append(
                        Finding(
                            rule_id="PS-TAR-002",
                            category="tar_link_or_device",
                            severity="HIGH",
                            confidence="HIGH",
                            title=f"Embedded {kind} entry inside tar archive",
                            location=f"{path.name}:{nm}",
                            detail=f"Tar member `{nm}` is a {kind} (target: `{m.linkname}`), a common extraction escape vector.",
                            evidence=f"{kind}:{nm}->{m.linkname}"[:180],
                            remediation="Do not extract untrusted archives containing links or device nodes.",
                            mitre_atlas="AML.T0010",
                            owasp_llm="LLM04:2025 Supply Chain",
                        )
                    )
                    continue

                if not m.isfile() or m.size <= 0 or m.size > read_budget:
                    continue
                low = nm.lower()
                ext = Path(low).suffix
                if low.endswith(".pkl") or low.endswith("/data.pkl") or low == "data.pkl" or ext in SCRIPT_EXTS:
                    fobj = tf.extractfile(m)
                    if fobj is None:
                        continue
                    blob = fobj.read(min(m.size, read_budget))
                    read_budget -= len(blob)
                    if low.endswith(".pkl") or low.endswith("/data.pkl") or low == "data.pkl":
                        _, pfindings = scan_pickle_bytes(blob, f"{path.name}:{nm}")
                        findings.extend(pfindings)
                    elif ext in SCRIPT_EXTS and len(blob) <= 512_000:
                        txt = blob.decode("utf-8", errors="replace")
                        findings.extend(run_pattern_rules(txt, f"{path.name}:{nm}", SCRIPT_RULES))
                        findings.extend(check_hidden_unicode(txt, f"{path.name}:{nm}"))

            if dup_names:
                has_exec_dup = any(d.lower().endswith((".pkl", ".json", ".py", ".sh", ".ps1", ".exe")) for d in dup_names)
                findings.append(
                    Finding(
                        rule_id="PS-TAR-003",
                        category="tar_duplicate_member",
                        severity="CRITICAL" if has_exec_dup else "HIGH",
                        confidence="HIGH",
                        title="Duplicate archive member names inside tar archive",
                        location=path.name,
                        detail=f"Tar archive duplicates member(s): {', '.join(sorted(set(dup_names))[:5])}.",
                        evidence=", ".join(sorted(set(dup_names))[:6]),
                        remediation="Quarantine archive; duplicate member names are used for scanner/extractor confusion.",
                        mitre_atlas="AML.T0010",
                        owasp_llm="LLM04:2025 Supply Chain",
                    )
                )
    except Exception as exc:
        findings.append(
            Finding(
                rule_id="PS-TAR-000",
                category="tar_parse_error",
                severity="MEDIUM",
                confidence="MEDIUM",
                title="Failed to inspect tar archive cleanly",
                location=path.name,
                detail=str(exc),
                remediation="Verify archive integrity before extracting.",
            )
        )
    return meta, findings
