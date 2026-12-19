"""Static, zero-execution Pickle / PyTorch / NumPy opcode tracer and weights_only allowlist."""

from __future__ import annotations

import contextlib
import io
from pathlib import Path
import pickletools
import re
import struct
from typing import Any
import zipfile

from .schema import Finding

MAX_PICKLE_SCAN_BYTES = 64 * 1024 * 1024    # 64 MiB of pickle opcodes per file or member
MAX_PICKLE_OPS = 2_000_000                  # cap CPU work on 1-byte opcode floods
MAX_PICKLE_STACK = 262_144                  # cap virtual stack depth on stack bombs
MAX_PICKLE_NESTING = 3
MAX_ZIP_ENTRIES = 10_000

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
    """Raised when a pickle runs past MAX_PICKLE_SCAN_BYTES or MAX_PICKLE_OPS."""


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
        except MemoryError:
            raise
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
            except MemoryError:
                raise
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
        from .archive_parsers import scan_zip_archive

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
