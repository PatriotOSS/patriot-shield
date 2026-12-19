"""Read-only inspectors for ZIP, TAR, Keras (.keras/.h5), and ONNX model artifacts."""

from __future__ import annotations

import ast
import contextlib
import errno
import io
import json
import math
from pathlib import Path
import re
import struct
import tarfile
from typing import Any
import zipfile

from .ast_analyzer import scan_python_ast
from .pickle_vm import (
    SNIFF_SAMPLE_BYTES,
    _COMPRESSED_PICKLE_PREFIXES,
    _ZLIB_PREFIXES,
    _confirmed_pickle_trace,
    _has_explicit_pickle_header,
    _is_raw_tensor_storage,
    _is_trivial_pure_data_pickle,
    _scan_npy_stream,
    MAX_PICKLE_OPS,
    MAX_PICKLE_SCAN_BYTES,
    MAX_ZIP_ENTRIES,
    looks_like_pickle_magic,
    scan_pickle_bytes,
)
from .rules import check_hidden_unicode, run_pattern_rules, SCRIPT_RULES
from .safetensors_parser import MAX_SAFETENSORS_HEADER, SAFETENSORS_SNIFF_PROBE, sniff_safetensors_stream
from .schema import Finding

MAX_ZIP_UNCOMPRESSED_BYTES = 4 * 1024**3    # 4 GiB
MAX_ARCHIVE_NESTING = 3
MAX_ARCHIVE_MEMBER_FINDINGS = 64
_SEV_RANK = {"INFO": 0, "LOW": 1, "MEDIUM": 2, "HIGH": 3, "CRITICAL": 4}
_ARCHIVE_PICKLE_EXTS = (".pkl", ".pickle", ".pt", ".pth", ".ckpt", ".bin", ".joblib")
_ARCHIVE_SKIP_SNIFF_EXTS = (".md", ".json", ".safetensors", ".gguf", ".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg")
SCRIPT_EXTS = {".py", ".ps1", ".psm1", ".bat", ".cmd", ".sh", ".bash", ".js", ".mjs", ".cjs", ".ts", ".vbs", ".hta"}
BIN_EXTS = {".exe", ".dll", ".msi", ".scr", ".com", ".sys", ".so", ".dylib"}


def _parses_as_python(text: str) -> bool:
    try:
        ast.parse(text)
        return True
    except Exception:
        return False


def _is_hash_blob_name(nm: str) -> bool:
    return bool(re.fullmatch(r"[0-9a-f]{64}", Path(nm).name.lower()))


def _has_safetensors_head_hint(head: bytes, total_size: int) -> int | None:
    """Return declared SafeTensors header length when `head` begins like a SafeTensors file."""
    if not isinstance(total_size, int) or total_size < 9 or len(head) < 9:
        return None
    (hlen,) = struct.unpack("<Q", head[:8])
    if hlen < 2 or hlen > MAX_SAFETENSORS_HEADER or 8 + hlen > total_size:
        return None
    if not head[8:].lstrip().startswith(b"{"):
        return None
    return hlen


def _compressed_pickle_finding(loc: str, head: bytes) -> Finding:
    return Finding(
        rule_id="PS-PKL-010",
        category="pickle_compressed_not_inspected",
        severity="MEDIUM",
        confidence="HIGH",
        title="Compressed pickle (e.g. joblib compress=) was not inspected",
        location=loc,
        detail=f"File starts with compression magic {head[:4].hex()}; the pickle inside was not decompressed or checked.",
        remediation="Treat as unverified: do not load with joblib/pickle unless you trust the source.",
        owasp_llm="LLM04:2025 Supply Chain",
    )


def _is_confirmed_compressed_pickle(pmeta: dict[str, Any], pfindings: list[Finding]) -> bool:
    return bool(
        pmeta.get("imports")
        or any(
            f.rule_id in ("PS-PKL-001", "PS-PKL-002", "PS-PKL-004", "PS-PKL-006", "PS-PKL-007", "PS-PKL-012")
            for f in pfindings
        )
        or int(pmeta.get("exec_ops", 0)) >= 1
        or (
            not pmeta.get("broken_stream")
            and pmeta.get("stack_valid", True)
            and not any(f.rule_id == "PS-PKL-009" for f in pfindings)
            and int(pmeta.get("opcodes", 0)) >= 2
        )
    )


def _npy_expected_total_size(head: bytes) -> int | None:
    """Compute exact expected byte length of a fixed-width non-object .npy member, or None."""
    if len(head) < 10 or not head.startswith(b"\x93NUMPY"):
        return None
    major = head[6]
    if major == 1:
        hlen = struct.unpack("<H", head[8:10])[0]
        hdr_start = 10
    elif major in (2, 3) and len(head) >= 12:
        hlen = struct.unpack("<I", head[8:12])[0]
        hdr_start = 12
    else:
        return None
    hdr_end = hdr_start + hlen
    if hdr_end > len(head):
        return None
    try:
        hdr_dict = ast.literal_eval(head[hdr_start:hdr_end].decode("latin-1").strip())
    except Exception:
        return None
    if not isinstance(hdr_dict, dict):
        return None
    descr = hdr_dict.get("descr")
    shape = hdr_dict.get("shape")
    if not isinstance(descr, str) or not isinstance(shape, tuple):
        return None
    if not all(isinstance(d, int) and not isinstance(d, bool) and d >= 0 for d in shape):
        return None
    m = re.fullmatch(r"[<>|=]?([biufcmMSVU])(\d+)", descr)
    if not m:
        return None
    kind, width = m.group(1), int(m.group(2))
    if width <= 0 or width > 1024:
        return None
    itemsize = width * 4 if kind == "U" else width
    return hdr_end + math.prod(shape) * itemsize


def _disguised_st_finding(loc: str, nm: str, ext: str, container_kind: str) -> Finding:
    return Finding(
        rule_id="PS-FMT-003",
        category="extension_mismatch_safetensors",
        severity="HIGH",
        confidence="HIGH",
        title="SafeTensors payload disguised under non-.safetensors extension",
        location=loc,
        detail=f"{container_kind} member `{nm}` contains a valid SafeTensors header despite extension `{ext or '(none)'}`.",
        remediation="Treat it as SafeTensors and verify against the upstream SHA-256; do not rely on extension allowlists.",
        mitre_atlas="AML.T0010",
        owasp_llm="LLM04:2025 Supply Chain",
    )


def _zip_trailing_polyglot_finding(loc: str, nm: str) -> Finding:
    return Finding(
        rule_id="PS-ZIP-006",
        category="zip_pickle_polyglot",
        severity="HIGH",
        confidence="HIGH",
        title="Prepended data / ZIP polyglot member inside archive",
        location=loc,
        detail=f"Archive member `{nm}` starts with non-ZIP bytes before a valid ZIP archive EOCD.",
        remediation="Quarantine archive; legitimate model files are never ZIP polyglots.",
        mitre_atlas="AML.T0010",
        owasp_llm="LLM04:2025 Supply Chain",
    )


def _scan_zip_bounded_nested(
    zf: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    name: str,
    nm: str,
    ext: str,
    budget: list[int],
    ops_budget: list[int],
    _depth: int,
    member_findings: _BoundedFindings,
    *,
    is_polyglot_ext: bool = False,
    head: bytes = b"",
    require_eocd_tail: bool = False,
    check_keras: bool = False,
) -> None:
    loc = f"{name}:{nm}"
    if not require_eocd_tail and _depth >= MAX_ARCHIVE_NESTING:
        member_findings.append(
            Finding(
                rule_id="PS-ZIP-009",
                category="zip_nesting_depth_exceeded",
                severity="HIGH",
                confidence="HIGH",
                title="Nested archive depth exceeded scan limit (possible scanner-evasion nesting)",
                location=loc,
                detail=(
                    f"Nested archive `{nm}` reached depth {_depth + 1} "
                    f"(cap MAX_ARCHIVE_NESTING={MAX_ARCHIVE_NESTING}) and was not unpacked."
                ),
                remediation="Do not extract deeply nested untrusted archives.",
                mitre_atlas="AML.T0010",
                owasp_llm="LLM04:2025 Supply Chain",
            )
        )
        return
    if budget[0] <= 0 or info.file_size > budget[0]:
        member_findings.append(
            Finding(
                rule_id="PS-ZIP-008",
                category="zip_oversized_nested_archive",
                severity="MEDIUM",
                confidence="HIGH",
                title="Nested archive member exceeded inspection cap (not unpacked)",
                location=loc,
                detail=(
                    f"Nested archive candidate `{nm}` ({info.file_size:,} bytes) exceeded the remaining "
                    f"{budget[0]:,}-byte inspection budget"
                    + (" (trailing ZIP not checked)." if require_eocd_tail else ".")
                ),
                remediation="Extract into an isolated directory and scan manually.",
                mitre_atlas="AML.T0010",
                owasp_llm="LLM04:2025 Supply Chain",
            )
        )
        return
    read_cap = budget[0]
    budget_debited = False
    try:
        with zf.open(info) as member:
            nested_raw = member.read(read_cap + 1)
        if len(nested_raw) > read_cap:
            budget[0] = 0
            budget_debited = True
            member_findings.append(
                Finding(
                    rule_id="PS-ZIP-008",
                    category="zip_oversized_nested_archive",
                    severity="MEDIUM",
                    confidence="HIGH",
                    title="Nested archive member exceeded inspection cap (not unpacked)",
                    location=loc,
                    detail=(
                        f"Nested archive candidate `{nm}` exceeded the remaining {read_cap:,}-byte "
                        "inspection budget while reading."
                    ),
                    remediation="Extract into an isolated directory and scan manually.",
                    mitre_atlas="AML.T0010",
                    owasp_llm="LLM04:2025 Supply Chain",
                )
            )
            return
        budget[0] -= len(nested_raw)
        budget_debited = True
    except MemoryError:
        raise
    except Exception:
        if not budget_debited:
            budget[0] = max(0, budget[0] - min(max(1, info.file_size), read_cap))
        raise
    if require_eocd_tail:
        tail_win = nested_raw[-65_558:]
        if b"PK\x05\x06" not in tail_win and b"PK\x06\x06" not in tail_win:
            return
    nbuf = io.BytesIO(nested_raw)
    if not zipfile.is_zipfile(nbuf):
        return
    if is_polyglot_ext and not head.startswith(b"PK\x03\x04"):
        member_findings.append(_zip_trailing_polyglot_finding(loc, nm))
    if _depth >= MAX_ARCHIVE_NESTING:
        member_findings.append(
            Finding(
                rule_id="PS-ZIP-009",
                category="zip_nesting_depth_exceeded",
                severity="HIGH",
                confidence="HIGH",
                title="Nested archive depth exceeded scan limit (possible scanner-evasion nesting)",
                location=loc,
                detail=(
                    f"Nested archive `{nm}` reached depth {_depth + 1} "
                    f"(cap MAX_ARCHIVE_NESTING={MAX_ARCHIVE_NESTING}) and was not unpacked."
                ),
                remediation="Do not extract deeply nested untrusted archives.",
                mitre_atlas="AML.T0010",
                owasp_llm="LLM04:2025 Supply Chain",
            )
        )
        return
    nbuf.seek(0)
    zmeta, nfindings = scan_zip_archive(
        loc,
        is_pytorch_zip=ext in (".pt", ".pth", ".ckpt"),
        fileobj=nbuf,
        size=len(nested_raw),
        _depth=_depth + 1,
        _budget=budget,
        _ops_budget=ops_budget,
    )
    member_findings.extend(nfindings)
    if check_keras and ext == ".keras" and not zmeta.get("rejected"):
        nbuf.seek(0)
        with zipfile.ZipFile(nbuf, "r") as kzf:
            k_lambda, k_cfg_findings = _scan_keras_zip_configs(kzf, loc, _budget=budget)
        member_findings.extend(k_cfg_findings)
        if k_lambda:
            member_findings.append(_keras_lambda_finding(loc))


class _BoundedFindings:
    """Collect up to `cap` findings, always keeping at least one CRITICAL and summarizing omissions."""

    def __init__(self, cap: int = MAX_ARCHIVE_MEMBER_FINDINGS) -> None:
        self.cap = cap
        self.items: list[Finding] = []
        self.has_critical = False
        self.omitted = 0
        self.max_omitted_sev = "INFO"

    def append(self, finding: Finding) -> None:
        if len(self.items) < self.cap:
            self.items.append(finding)
            if finding.severity == "CRITICAL":
                self.has_critical = True
            return
        if finding.severity == "CRITICAL" and not self.has_critical:
            idx = next((i for i in range(len(self.items) - 1, -1, -1) if self.items[i].severity != "CRITICAL"), None)
            if idx is not None:
                displaced = self.items[idx]
                self.items[idx] = finding
                self.has_critical = True
                self.omitted += 1
                if _SEV_RANK.get(displaced.severity, 0) > _SEV_RANK.get(self.max_omitted_sev, 0):
                    self.max_omitted_sev = displaced.severity
                return
        self.omitted += 1
        if _SEV_RANK.get(finding.severity, 0) > _SEV_RANK.get(self.max_omitted_sev, 0):
            self.max_omitted_sev = finding.severity

    def extend(self, findings: list[Finding]) -> None:
        for f in findings:
            self.append(f)


def _keras_lambda_finding(label: str) -> Finding:
    return Finding(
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


def _scan_keras_zip_configs(
    zf: zipfile.ZipFile,
    label: str,
    *,
    _budget: list[int] | None = None,
) -> tuple[bool, list[Finding]]:
    """Inspect root and nested config.json members inside a Keras ZIP archive for Lambda layers."""
    lambda_found = False
    cfg_findings: list[Finding] = []
    cfg_budget = _budget if _budget is not None else [MAX_PICKLE_SCAN_BYTES]
    cfg_infos = [
        info for info in zf.infolist()[:MAX_ZIP_ENTRIES]
        if info.filename.replace("\\", "/") == "config.json"
        or info.filename.replace("\\", "/").endswith("/config.json")
    ]
    cfg_infos.sort(key=lambda i: (i.filename.replace("\\", "/") != "config.json", i.filename))
    for info in cfg_infos:
        raw_config = ""
        if cfg_budget[0] <= 0 or info.file_size > cfg_budget[0]:
            cfg_findings.append(
                Finding(
                    rule_id="PS-KRS-002",
                    category="keras_config_unreadable",
                    severity="HIGH",
                    confidence="HIGH",
                    title="Keras archive config.json exceeded aggregate inspection budget",
                    location=f"{label}:{info.filename}",
                    detail=(
                        f"Stopped inspecting `{info.filename}` ({info.file_size:,} bytes) because remaining "
                        f"aggregate byte budget was {cfg_budget[0]:,} bytes; Lambda layer RCE was not ruled out."
                    ),
                    remediation="Do not load this Keras archive with safe_mode=False; inspect config.json manually.",
                    mitre_atlas="AML.T0010",
                    owasp_llm="LLM04:2025 Supply Chain",
                )
            )
            break
        budget_debited = False
        read_cap = min(4 * 1024 * 1024, cfg_budget[0])
        try:
            with zf.open(info) as cf:
                raw_bytes = cf.read(read_cap + 1)
            if len(raw_bytes) > cfg_budget[0]:
                cfg_budget[0] = 0
                budget_debited = True
                cfg_findings.append(
                    Finding(
                        rule_id="PS-KRS-002",
                        category="keras_config_unreadable",
                        severity="HIGH",
                        confidence="HIGH",
                        title="Keras archive config.json exceeded aggregate inspection budget",
                        location=f"{label}:{info.filename}",
                        detail=(
                            f"Reading `{info.filename}` exceeded the remaining aggregate inspection budget; "
                            "Lambda layer RCE was not ruled out."
                        ),
                        remediation="Do not load this Keras archive with safe_mode=False; inspect config.json manually.",
                        mitre_atlas="AML.T0010",
                        owasp_llm="LLM04:2025 Supply Chain",
                    )
                )
                break
            cfg_budget[0] -= len(raw_bytes)
            budget_debited = True
            if len(raw_bytes) > 4 * 1024 * 1024:
                raw_bytes = raw_bytes[: 4 * 1024 * 1024]
            raw_config = raw_bytes.decode("utf-8", errors="replace")
            parsed = json.loads(raw_config)
            if _json_has_keras_lambda(parsed):
                lambda_found = True
                break
        except Exception as exc:
            if not budget_debited:
                cfg_budget[0] = max(0, cfg_budget[0] - min(max(1, info.file_size), read_cap))
            if _raw_text_has_keras_lambda(raw_config):
                lambda_found = True
                break
            cfg_findings.append(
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
    return lambda_found, cfg_findings


# ---------------------------------------------------------------------------
# 1. ZIP / PyTorch Archive Inspector
# ---------------------------------------------------------------------------
def scan_zip_archive(
    path: Path | str,
    *,
    is_pytorch_zip: bool = False,
    fileobj: Any = None,
    size: int | None = None,
    _depth: int = 0,
    _budget: list[int] | None = None,
    _ops_budget: list[int] | None = None,
) -> tuple[dict[str, Any], list[Finding]]:
    """Inspect a ZIP / PyTorch / NumPy .npz / Keras archive. `fileobj` lets callers pass a remote Range reader."""
    findings: list[Finding] = []
    member_findings = _BoundedFindings(MAX_ARCHIVE_MEMBER_FINDINGS)
    budget = _budget if _budget is not None else [MAX_PICKLE_SCAN_BYTES]
    prefix_budget = [MAX_PICKLE_SCAN_BYTES]
    ops_budget = _ops_budget if _ops_budget is not None else [MAX_PICKLE_OPS]
    ops_exhausted = False
    meta: dict[str, Any] = {"entries": 0}
    name = Path(path).name if not isinstance(path, str) or fileobj is None else path
    try:
        with zipfile.ZipFile(fileobj if fileobj is not None else path, "r") as zf:
            infos = zf.infolist()
            meta["entries"] = len(infos)
            if len(infos) > MAX_ZIP_ENTRIES:
                meta["rejected"] = True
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
                meta["rejected"] = True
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
            pickle_capable = is_pytorch_zip or name.lower().endswith((".npz", ".keras", ".pt", ".pth", ".ckpt", ".bin"))
            member_err_sev = "HIGH" if pickle_capable else "MEDIUM"

            for info in infos:
                nm = info.filename
                if nm in seen_names:
                    dup_names.append(nm)
                seen_names.add(nm)

                # Detect embedded UNIX symlinks (mode 0o120000 in upper 16 bits of external_attr)
                if ((info.external_attr >> 16) & 0o170000) == 0o120000:
                    member_findings.append(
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
                    member_findings.append(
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
                    member_findings.append(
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
                if info.header_offset < 0 or info.header_offset >= comp:
                    member_findings.append(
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
                if prefix_budget[0] <= 0:
                    member_findings.append(
                        Finding(
                            rule_id="PS-ZIP-008",
                            category="zip_prefix_budget_exceeded",
                            severity="MEDIUM",
                            confidence="HIGH",
                            title="ZIP archive exceeded aggregate member prefix inspection budget",
                            location=name,
                            detail=(
                                f"Stopped reading additional member prefixes after exhausting the "
                                f"{MAX_PICKLE_SCAN_BYTES:,}-byte aggregate prefix budget."
                            ),
                            remediation="Extract into an isolated directory and scan members individually.",
                            mitre_atlas="AML.T0010",
                            owasp_llm="LLM04:2025 Supply Chain",
                        )
                    )
                    break
                want_head = min(info.file_size, SNIFF_SAMPLE_BYTES, prefix_budget[0])
                head_debited = False
                try:
                    with zf.open(info) as member:
                        head = member.read(want_head)
                    prefix_budget[0] = max(0, prefix_budget[0] - len(head))
                    head_debited = True
                    is_explicit_pkl_name = low.endswith((".pkl", ".pickle"))
                    is_pkl_ext = ext in (".pt", ".pth", ".ckpt", ".joblib", ".bin")
                    has_explicit_hdr = _has_explicit_pickle_header(head)
                    sniffed_pkl = False
                    if (
                        not is_explicit_pkl_name
                        and not is_pkl_ext
                        and ext != ".npy"
                        and not has_explicit_hdr
                        and ext not in SCRIPT_EXTS
                    ):
                        if ops_budget[0] <= 0:
                            if not ops_exhausted:
                                ops_exhausted = True
                                member_findings.append(
                                    Finding(
                                        rule_id="PS-PKL-009",
                                        category="archive_pickle_ops_budget_exceeded",
                                        severity="HIGH",
                                        confidence="HIGH",
                                        title="Archive exceeded aggregate pickle opcode inspection budget",
                                        location=name,
                                        detail=(
                                            f"Stopped sniffing additional pickle members after exceeding MAX_PICKLE_OPS={MAX_PICKLE_OPS:,} "
                                            "total opcodes across the archive (CPU-exhaustion defense)."
                                        ),
                                        remediation="Do not load with pickle.load / torch.load(weights_only=False); extract and inspect individual files.",
                                        owasp_llm="LLM04:2025 Supply Chain",
                                    )
                                )
                        else:
                            sniffed_pkl = looks_like_pickle_magic(head, _ops_budget=ops_budget)
                    want_pickle = (
                        is_explicit_pkl_name
                        or (is_pkl_ext and not head.startswith(b"PK\x03\x04"))
                        or (ext == ".npy" and not head.startswith(b"\x93NUMPY"))
                        or has_explicit_hdr
                        or sniffed_pkl
                    )
                    # A. Pickle inspection (never skips nested ZIP or script checks below)
                    st_checked = False
                    confirmed_pickle = False
                    if want_pickle:
                        if ops_budget[0] <= 0:
                            if not ops_exhausted:
                                ops_exhausted = True
                                member_findings.append(
                                    Finding(
                                        rule_id="PS-PKL-009",
                                        category="archive_pickle_ops_budget_exceeded",
                                        severity="HIGH",
                                        confidence="HIGH",
                                        title="Archive exceeded aggregate pickle opcode inspection budget",
                                        location=name,
                                        detail=(
                                            f"Stopped tracing additional pickle members after exceeding MAX_PICKLE_OPS={MAX_PICKLE_OPS:,} "
                                            "total opcodes across the archive (CPU-exhaustion defense)."
                                        ),
                                        remediation="Do not load with pickle.load / torch.load(weights_only=False); extract and inspect individual files.",
                                        owasp_llm="LLM04:2025 Supply Chain",
                                    )
                                )
                        else:
                            with zf.open(info) as member:
                                pmeta, pfindings = scan_pickle_bytes(
                                    member, f"{name}:{nm}", total_size=info.file_size, _ops_budget=ops_budget
                                )
                            is_st_collision = False
                            if info.file_size >= 9 and (
                                not _confirmed_pickle_trace(pmeta, pfindings, allow_bare_global=True)
                                or _is_trivial_pure_data_pickle(pmeta, pfindings)
                            ):
                                st_checked = True
                                st_hdr_len = _has_safetensors_head_hint(head, info.file_size)
                                if st_hdr_len is not None:
                                    probe_need = 8 + min(st_hdr_len, SAFETENSORS_SNIFF_PROBE)
                                    try:
                                        if probe_need <= len(head):
                                            is_st_collision = sniff_safetensors_stream(io.BytesIO(head), info.file_size)
                                        elif probe_need <= budget[0]:
                                            with zf.open(info) as smem:
                                                st_buf = smem.read(probe_need)
                                            budget[0] = max(0, budget[0] - len(st_buf))
                                            is_st_collision = sniff_safetensors_stream(io.BytesIO(st_buf), info.file_size)
                                    except (OSError, ValueError, TypeError):
                                        is_st_collision = False
                            if is_st_collision:
                                if ext != ".safetensors" and not _is_hash_blob_name(nm):
                                    member_findings.append(
                                        _disguised_st_finding(f"{name}:{nm}", nm, ext, "Archive")
                                    )
                            else:
                                is_compressed_pkl = (is_explicit_pkl_name or is_pkl_ext) and (
                                    head[:2] in _ZLIB_PREFIXES or head.startswith(_COMPRESSED_PICKLE_PREFIXES)
                                )
                                if is_compressed_pkl:
                                    if _is_confirmed_compressed_pickle(pmeta, pfindings):
                                        confirmed_pickle = True
                                        meta["pickled_members"] = meta.get("pickled_members", 0) + 1
                                        member_findings.extend(pfindings)
                                    else:
                                        member_findings.append(_compressed_pickle_finding(f"{name}:{nm}", head))
                                else:
                                    allow_bare = ext == ".bin"
                                    confirmed = (
                                        is_explicit_pkl_name
                                        or ext in (".pt", ".pth", ".ckpt", ".joblib")
                                        or has_explicit_hdr
                                        or _confirmed_pickle_trace(pmeta, pfindings, allow_bare_global=allow_bare)
                                    )
                                    if confirmed:
                                        confirmed_pickle = True
                                        meta["pickled_members"] = meta.get("pickled_members", 0) + 1
                                        member_findings.extend(pfindings)

                    # A2. Independent SafeTensors sniffing for eligible non-.safetensors members
                    if (
                        not st_checked
                        and not confirmed_pickle
                        and ext != ".safetensors"
                        and ext not in SCRIPT_EXTS
                        and ext not in _ARCHIVE_SKIP_SNIFF_EXTS
                        and not _is_hash_blob_name(nm)
                        and not head.startswith((b"PK\x03\x04", b"\x93NUMPY", b"GGUF"))
                    ):
                        st_hdr_len = _has_safetensors_head_hint(head, info.file_size)
                        if st_hdr_len is not None:
                            probe_need = 8 + min(st_hdr_len, SAFETENSORS_SNIFF_PROBE)
                            is_st_ind = False
                            try:
                                if probe_need <= len(head):
                                    is_st_ind = sniff_safetensors_stream(io.BytesIO(head), info.file_size)
                                elif probe_need <= budget[0]:
                                    with zf.open(info) as smem:
                                        st_buf = smem.read(probe_need)
                                    budget[0] = max(0, budget[0] - len(st_buf))
                                    is_st_ind = sniff_safetensors_stream(io.BytesIO(st_buf), info.file_size)
                            except (OSError, ValueError, TypeError):
                                is_st_ind = False
                            if is_st_ind:
                                member_findings.append(_disguised_st_finding(f"{name}:{nm}", nm, ext, "Archive"))

                    # B. NumPy .npy object-array inspection
                    if (ext == ".npy" and head.startswith(b"\x93NUMPY")) or head.startswith(b"\x93NUMPY"):
                        if ops_budget[0] > 0:
                            with zf.open(info) as member:
                                member_findings.extend(
                                    _scan_npy_stream(member, f"{name}:{nm}", info.file_size, _ops_budget=ops_budget)
                                )
                        elif not ops_exhausted:
                            ops_exhausted = True
                            member_findings.append(
                                Finding(
                                    rule_id="PS-PKL-009",
                                    category="archive_pickle_ops_budget_exceeded",
                                    severity="HIGH",
                                    confidence="HIGH",
                                    title="Archive exceeded aggregate pickle opcode inspection budget",
                                    location=name,
                                    detail=(
                                        f"Stopped tracing additional pickle/NumPy members after exceeding MAX_PICKLE_OPS={MAX_PICKLE_OPS:,} "
                                        "total opcodes across the archive (CPU-exhaustion defense)."
                                    ),
                                    remediation="Do not load with allow_pickle=True or weights_only=False; extract and inspect individual files.",
                                    owasp_llm="LLM04:2025 Supply Chain",
                                )
                            )

                    # C. Nested ZIP / NPZ / Keras / polyglot ZIP inspection (independent of pickle check)
                    is_polyglot_ext = is_explicit_pkl_name or ext in (".pt", ".pth", ".ckpt", ".joblib", ".bin", ".npy")
                    has_pk_hint = head.startswith(b"PK\x03\x04") or b"PK\x03\x04" in head
                    small_zip_hit = (
                        not has_pk_hint
                        and len(head) == info.file_size
                        and info.file_size >= 22
                        and zipfile.is_zipfile(io.BytesIO(head))
                    )
                    maybe_nested_zip = (
                        has_pk_hint
                        or small_zip_hit
                        or ext in (".zip", ".npz", ".keras")
                    )
                    skip_complete_npy = (
                        ext == ".npy"
                        and head.startswith(b"\x93NUMPY")
                        and _npy_expected_total_size(head) == info.file_size
                    )
                    if maybe_nested_zip and not skip_complete_npy:
                        _scan_zip_bounded_nested(
                            zf,
                            info,
                            name,
                            nm,
                            ext,
                            budget,
                            ops_budget,
                            _depth,
                            member_findings,
                            is_polyglot_ext=is_polyglot_ext,
                            head=head,
                            require_eocd_tail=False,
                            check_keras=True,
                        )
                    elif is_polyglot_ext and not skip_complete_npy and info.file_size > len(head) and info.file_size >= 22:
                        _scan_zip_bounded_nested(
                            zf,
                            info,
                            name,
                            nm,
                            ext,
                            budget,
                            ops_budget,
                            _depth,
                            member_findings,
                            is_polyglot_ext=True,
                            head=head,
                            require_eocd_tail=True,
                            check_keras=False,
                        )

                    # D. Bundled executable check
                    if ext in BIN_EXTS and not is_pytorch_zip:
                        member_findings.append(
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

                    # E. Script check (always runs for SCRIPT_EXTS, never masked by pickle sniffing)
                    if ext in SCRIPT_EXTS:
                        with zf.open(info) as member:
                            raw_script = member.read(512_001)
                        if len(raw_script) > 512_000 or info.file_size > 512_000:
                            member_findings.append(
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
                        s_rules = SCRIPT_RULES
                        if ext == ".py" and _parses_as_python(txt):
                            s_rules = tuple(r for r in SCRIPT_RULES if r.rule_id != "PS-SCR-006")
                        member_findings.extend(run_pattern_rules(txt, f"{name}:{nm}", s_rules))
                        if ext == ".py":
                            member_findings.extend(scan_python_ast(txt, f"{name}:{nm}"))
                        member_findings.extend(check_hidden_unicode(txt, f"{name}:{nm}"))
                except MemoryError:
                    raise
                except OSError as exc:
                    if not head_debited:
                        prefix_budget[0] = max(0, prefix_budget[0] - min(max(1, want_head), prefix_budget[0]))
                    if exc.errno != errno.EINVAL:
                        raise
                    member_findings.append(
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
                    if not head_debited:
                        prefix_budget[0] = max(0, prefix_budget[0] - min(max(1, want_head), prefix_budget[0]))
                    member_findings.append(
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

            findings.extend(member_findings.items)
            if member_findings.omitted:
                findings.append(
                    Finding(
                        rule_id="PS-ZIP-001",
                        category="zip_member_findings_capped",
                        severity=member_findings.max_omitted_sev,
                        confidence="HIGH",
                        title=f"{member_findings.omitted} additional archive member finding(s) omitted",
                        location=name,
                        detail=(
                            f"Capped per-member archive findings at MAX_ARCHIVE_MEMBER_FINDINGS={MAX_ARCHIVE_MEMBER_FINDINGS}; "
                            f"{member_findings.omitted} additional finding(s) were omitted "
                            f"(highest omitted severity: {member_findings.max_omitted_sev})."
                        ),
                        remediation="Do not extract this archive; inspect members in an isolated environment.",
                        owasp_llm="LLM04:2025 Supply Chain",
                    )
                )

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
    except MemoryError:
        raise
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
# 2. Keras (.keras / .h5) Lambda Layer RCE & ONNX Path Traversal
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


_KV_STRING_PAIR_RE = re.compile(r'"((?:[^"\\\r\n]|\\.){1,64})"\s*:\s*"((?:[^"\\\r\n]|\\.){1,64})"')
MAX_H5_PREFIX_BYTES = 4 * 1024 * 1024
MAX_ONNX_PREFIX_BYTES = 8 * 1024 * 1024


def _decode_json_str(raw: str) -> str:
    if "\\" not in raw:
        return raw
    try:
        val = json.loads(f'"{raw}"')
        return val if isinstance(val, str) else raw
    except Exception:
        return raw


def _raw_text_has_keras_lambda(raw_text: str) -> bool:
    """Detect `"class_name": "Lambda"` in raw HDF5/JSON text, decoding any JSON `\\uXXXX` escapes in key or value."""
    for m in _KV_STRING_PAIR_RE.finditer(raw_text):
        k_raw, v_raw = m.group(1), m.group(2)
        if k_raw == "class_name" and v_raw == "Lambda":
            return True
        if "\\" in k_raw or "\\" in v_raw:
            if _decode_json_str(k_raw) == "class_name" and _decode_json_str(v_raw) == "Lambda":
                return True
    return False


def scan_keras_file(
    path: Path,
    *,
    fileobj: Any = None,
    size: int | None = None,
    name: str | None = None,
) -> tuple[dict[str, Any], list[Finding]]:
    """Inspect Keras .keras (ZIP) or .h5 (HDF5) models for arbitrary-code Lambda layers.

    `fileobj`/`size`/`name` let the remote scanner pass an HTTP Range reader for `.keras` zips or `.h5` prefixes.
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
        if not zmeta.get("rejected"):
            try:
                if fileobj is not None:
                    fileobj.seek(0)
                with zipfile.ZipFile(fileobj if fileobj is not None else path, "r") as zf:
                    lambda_found, cfg_findings = _scan_keras_zip_configs(zf, label)
                    findings.extend(cfg_findings)
            except MemoryError:
                raise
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
            chunk = f.read(MAX_H5_PREFIX_BYTES)
        raw_config = chunk.decode("latin-1", errors="ignore")
        if raw_config and _raw_text_has_keras_lambda(raw_config):
            lambda_found = True
        if actual_size > MAX_H5_PREFIX_BYTES:
            findings.append(
                Finding(
                    rule_id="PS-KRS-003",
                    category="keras_h5_prefix_only",
                    severity="MEDIUM",
                    confidence="HIGH",
                    title="HDF5 Keras file larger than 4 MiB; only leading prefix was scanned",
                    location=label,
                    detail=(
                        f"`{label}` is {actual_size:,} bytes; only the leading {MAX_H5_PREFIX_BYTES:,} bytes were "
                        "inspected for Keras Lambda layers. Attributes stored later in the HDF5 heap were not checked."
                    ),
                    remediation="Load untrusted Keras models only with safe_mode=True, or convert to SafeTensors/GGUF.",
                    owasp_llm="LLM04:2025 Supply Chain",
                )
            )

    if lambda_found:
        findings.append(_keras_lambda_finding(label))
    return meta, findings


def _read_varint(buf: bytes, pos: int) -> tuple[int, int] | None:
    """Decode an unsigned protobuf varint starting at `pos`, returning (value, next_pos) or None."""
    val = 0
    shift = 0
    n = len(buf)
    while pos < n and shift < 64:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7
    return None


def _is_unsafe_onnx_external_path(val: str) -> bool:
    s = val.strip()
    if not s:
        return False
    norm = s.replace("\\", "/")
    return (
        ".." in Path(norm).parts
        or s.startswith(("/", "\\", "~"))
        or bool(re.match(r"^[A-Za-z]:", s))
        or bool(re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", s))
    )


def _extract_onnx_unsafe_locations(sample: bytes) -> list[str]:
    """Find unsafe ONNX TensorProto.external_data `location` paths in either protobuf field order."""
    hits: list[str] = []
    seen: set[str] = set()
    key_tag = b"\x0a\x08location"

    def _record(candidate: str) -> None:
        if _is_unsafe_onnx_external_path(candidate) and candidate not in seen:
            seen.add(candidate)
            hits.append(candidate)

    # 1. Exact protobuf StringStringEntryProto scan: field 1 ("location") followed by field 2 (value), OR field 2 before field 1
    idx = 0
    n = len(sample)
    while True:
        pos = sample.find(key_tag, idx)
        if pos == -1:
            break
        idx = pos + len(key_tag)
        # Forward order: \x0a\x08location \x12 <varint len> <value>
        if idx < n and sample[idx] == 0x12:
            vr = _read_varint(sample, idx + 1)
            if vr is not None:
                vlen, vstart = vr
                if 0 < vlen <= 1024 and vstart + vlen <= n:
                    _record(sample[vstart : vstart + vlen].decode("utf-8", errors="replace"))
        # Reversed order: \x12 <varint len> <value> \x0a\x08location (scan up to 512 bytes backwards)
        win_start = max(0, pos - 512)
        search = win_start
        while search < pos:
            tag_pos = sample.find(b"\x12", search, pos)
            if tag_pos == -1:
                break
            vr = _read_varint(sample, tag_pos + 1)
            if vr is not None:
                vlen, vstart = vr
                if vstart + vlen == pos and 0 < vlen <= 512:
                    _record(sample[vstart : vstart + vlen].decode("utf-8", errors="replace"))
            search = tag_pos + 1

    # 2. Fallback regex with re.S (so 10-byte length byte 0x0A does not break matching)
    if not hits:
        text_view = sample.decode("latin-1", errors="ignore")
        path_pat = (
            r"(?:(?:\.\.[/\\])+[^\x00-\x1f\"'<>]{1,120}"
            r"|(?:/etc/|/root/|/home/|/proc/|/var/|/tmp/|~/|[A-Za-z]:[/\\]|\\\\[A-Za-z0-9._-]+\\)[^\x00-\x1f\"'<>]{1,120})"
        )
        for m in re.finditer(rf"location.{{0,16}}?({path_pat})|({path_pat}).{{0,16}}?location", text_view, flags=re.I | re.S):
            cand = m.group(1) or m.group(2) or ""
            _record(cand)
    return hits


def scan_onnx_file(
    path: Path,
    *,
    fileobj: Any = None,
    size: int | None = None,
    name: str | None = None,
) -> tuple[dict[str, Any], list[Finding]]:
    """Inspect an ONNX protobuf model for external_data path-traversal exploits (CVE-2024/2025/2026 class).

    `fileobj`/`size`/`name` let the remote scanner inspect the leading 8 MiB prefix over HTTP Range.
    """
    findings: list[Finding] = []
    label = name or path.name
    actual_size = size if size is not None else path.stat().st_size
    meta: dict[str, Any] = {"format": "onnx", "size_bytes": actual_size}
    with (contextlib.nullcontext(fileobj) if fileobj is not None else path.open("rb")) as f:
        if fileobj is not None:
            f.seek(0)
        sample = f.read(MAX_ONNX_PREFIX_BYTES)

    traversal_hits = _extract_onnx_unsafe_locations(sample)
    if traversal_hits:
        findings.append(
            Finding(
                rule_id="PS-ONNX-001",
                category="onnx_external_data_traversal",
                severity="CRITICAL",
                confidence="HIGH",
                title="ONNX external_data path traversal detected",
                location=label,
                detail="ONNX tensor metadata references an external_data path escaping the model directory (arbitrary file read exploit).",
                evidence=", ".join(traversal_hits[:3])[:200],
                remediation="Do not load this ONNX graph in ONNX Runtime; quarantine the artifact.",
                mitre_atlas="AML.T0010",
                owasp_llm="LLM04:2025 Supply Chain",
            )
        )
    if actual_size > MAX_ONNX_PREFIX_BYTES:
        findings.append(
            Finding(
                rule_id="PS-ONNX-002",
                category="onnx_prefix_only",
                severity="MEDIUM",
                confidence="HIGH",
                title="ONNX file larger than 8 MiB; only leading prefix was scanned",
                location=label,
                detail=(
                    f"`{label}` is {actual_size:,} bytes; only the leading {MAX_ONNX_PREFIX_BYTES:,} bytes were "
                    "inspected for external_data path traversal. Tensor entries after inline weights were not checked."
                ),
                remediation="Verify the ONNX graph with an ONNX protobuf parser or compare its SHA-256 with the upstream release.",
                owasp_llm="LLM04:2025 Supply Chain",
            )
        )
    return meta, findings


# ---------------------------------------------------------------------------
# 3. Tarball Inspector (.tar / .tar.gz / .tgz / .tar.bz2 / .tar.xz)
# ---------------------------------------------------------------------------
def scan_tar_archive(path: Path) -> tuple[dict[str, Any], list[Finding]]:
    """Read-only inspection of .tar/.tar.gz/.tgz/.tar.bz2/.tar.xz archives (never extracts to disk)."""
    findings: list[Finding] = []
    meta: dict[str, Any] = {"format": "tar_archive", "entries": 0}
    member_findings = _BoundedFindings(MAX_ARCHIVE_MEMBER_FINDINGS)
    ops_exhausted = False
    skipped_members = 0
    dup_names: list[str] = []
    flushed = False

    def _flush_tar_findings() -> None:
        nonlocal flushed
        if flushed:
            return
        flushed = True
        if ops_exhausted:
            findings.append(
                Finding(
                    rule_id="PS-PKL-009",
                    category="tar_pickle_ops_budget_exceeded",
                    severity="HIGH",
                    confidence="HIGH",
                    title="Tar archive exceeded aggregate pickle opcode inspection budget",
                    location=path.name,
                    detail=(
                        f"Stopped tracing additional pickle members after exceeding MAX_PICKLE_OPS={MAX_PICKLE_OPS:,} "
                        "total opcodes across the archive (CPU-exhaustion defense)."
                    ),
                    remediation="Extract into an isolated directory and scan individual files before use.",
                    owasp_llm="LLM04:2025 Supply Chain",
                )
            )
        findings.extend(member_findings.items)
        if member_findings.omitted:
            findings.append(
                Finding(
                    rule_id="PS-TAR-004",
                    category="tar_member_findings_capped",
                    severity=member_findings.max_omitted_sev,
                    confidence="HIGH",
                    title=f"{member_findings.omitted} additional tar member finding(s) omitted",
                    location=path.name,
                    detail=(
                        f"Capped per-member tar findings at MAX_ARCHIVE_MEMBER_FINDINGS={MAX_ARCHIVE_MEMBER_FINDINGS}; "
                        f"{member_findings.omitted} additional finding(s) were omitted "
                        f"(highest omitted severity: {member_findings.max_omitted_sev})."
                    ),
                    remediation="Do not extract this tar archive; inspect members in an isolated environment.",
                    owasp_llm="LLM04:2025 Supply Chain",
                )
            )
        if skipped_members:
            findings.append(
                Finding(
                    rule_id="PS-TAR-004",
                    category="tar_partially_scanned",
                    severity="MEDIUM",
                    confidence="HIGH",
                    title="Tar archive exceeded inspection byte budget (some members not fully scanned)",
                    location=path.name,
                    detail=f"{skipped_members} pickle, archive, or script member(s) exceeded the inspection byte budget and were skipped or truncated.",
                    remediation="Extract into an isolated directory and scan individual files before use.",
                    owasp_llm="LLM04:2025 Supply Chain",
                )
            )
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

    try:
        comp = max(1, path.stat().st_size)
        with tarfile.open(path, mode="r:*") as tf:
            members: list[tarfile.TarInfo] = []
            total_size = 0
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
                total_size += max(0, m.size)
                if (total_size > MAX_ZIP_UNCOMPRESSED_BYTES and (total_size / comp) > 40) or (
                    total_size > 256 * 1024 * 1024 and (total_size / comp) > 100
                ):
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

            meta["entries"] = len(members)

            seen_names: set[str] = set()
            read_budget = MAX_PICKLE_SCAN_BYTES
            ops_budget = [MAX_PICKLE_OPS]
            for m in members:
                nm = m.name
                if nm in seen_names:
                    dup_names.append(nm)
                seen_names.add(nm)

                if nm.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:", nm) or ".." in Path(nm.replace("\\", "/")).parts:
                    member_findings.append(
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
                    member_findings.append(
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

                if not m.isfile() or m.size <= 0:
                    continue
                low = nm.lower()
                ext = Path(low).suffix
                is_pkl_member = ext in _ARCHIVE_PICKLE_EXTS or low.endswith("/data.pkl") or low == "data.pkl"
                is_zip_member = ext in (".zip", ".npz", ".keras")
                is_npy_member = ext == ".npy"
                is_script_member = ext in SCRIPT_EXTS
                if is_pkl_member or is_zip_member or is_npy_member or is_script_member:
                    try:
                        if not is_script_member and m.size > read_budget:
                            skipped_members += 1
                            continue
                        fobj = tf.extractfile(m)
                        if fobj is None:
                            continue
                        if is_script_member:
                            cap_read = min(m.size, max(0, read_budget), 512_001)
                            blob = fobj.read(cap_read) if cap_read > 0 else b""
                        else:
                            cap_read = min(m.size, read_budget)
                            blob = fobj.read(cap_read)
                        read_budget -= len(blob)
                        loc = f"{path.name}:{nm}"
                        if is_zip_member:
                            nbuf = io.BytesIO(blob)
                            if not blob.startswith(b"PK\x03\x04") and ops_budget[0] > 0:
                                pmeta, pfindings = scan_pickle_bytes(blob, loc, _ops_budget=ops_budget)
                                if _has_explicit_pickle_header(blob) or _confirmed_pickle_trace(pmeta, pfindings):
                                    member_findings.append(
                                        Finding(
                                            rule_id="PS-FMT-001",
                                            category="extension_mismatch_pickle",
                                            severity="HIGH",
                                            confidence="HIGH",
                                            title=f"Python pickle hidden under archive extension `{ext}`",
                                            location=loc,
                                            detail=f"Tar member `{nm}` contains Python pickle opcodes despite extension `{ext}`.",
                                            remediation="Do not load or unpickle this archive member.",
                                            mitre_atlas="AML.T0010",
                                            owasp_llm="LLM04:2025 Supply Chain",
                                        )
                                    )
                                    member_findings.extend(pfindings)
                            elif not blob.startswith(b"PK\x03\x04") and ops_budget[0] <= 0:
                                ops_exhausted = True
                            if zipfile.is_zipfile(nbuf):
                                nbuf.seek(0)
                                zbudget = [read_budget]
                                zmeta, zf_findings = scan_zip_archive(
                                    loc, fileobj=nbuf, size=len(blob), _depth=1, _budget=zbudget, _ops_budget=ops_budget
                                )
                                member_findings.extend(zf_findings)
                                if ext == ".keras" and not zmeta.get("rejected"):
                                    nbuf.seek(0)
                                    with zipfile.ZipFile(nbuf, "r") as kzf:
                                        k_lambda, k_cfg_findings = _scan_keras_zip_configs(kzf, loc, _budget=zbudget)
                                    member_findings.extend(k_cfg_findings)
                                    if k_lambda:
                                        member_findings.append(_keras_lambda_finding(loc))
                                read_budget = zbudget[0]
                        elif is_npy_member:
                            if blob.startswith(b"\x93NUMPY"):
                                if ops_budget[0] > 0:
                                    member_findings.extend(
                                        _scan_npy_stream(io.BytesIO(blob), loc, len(blob), _ops_budget=ops_budget)
                                    )
                                else:
                                    ops_exhausted = True
                            elif ops_budget[0] > 0:
                                pmeta, pfindings = scan_pickle_bytes(blob, loc, _ops_budget=ops_budget)
                                unconfirmed_npy = not _confirmed_pickle_trace(pmeta, pfindings, allow_bare_global=True)
                                is_st_npy = False
                                if (unconfirmed_npy or _is_trivial_pure_data_pickle(pmeta, pfindings)) and len(blob) >= 9:
                                    try:
                                        is_st_npy = sniff_safetensors_stream(io.BytesIO(blob), len(blob))
                                    except (OSError, ValueError, TypeError):
                                        is_st_npy = False
                                if is_st_npy:
                                    if not _is_hash_blob_name(nm):
                                        member_findings.append(_disguised_st_finding(loc, nm, ext, "Tar"))
                                elif _has_explicit_pickle_header(blob) or _confirmed_pickle_trace(pmeta, pfindings):
                                    member_findings.append(
                                        Finding(
                                            rule_id="PS-FMT-001",
                                            category="extension_mismatch_pickle",
                                            severity="HIGH",
                                            confidence="HIGH",
                                            title="Python pickle hidden under `.npy` extension",
                                            location=loc,
                                            detail=f"Tar member `{nm}` contains Python pickle opcodes instead of a NumPy header.",
                                            remediation="Do not load with numpy.load(..., allow_pickle=True).",
                                            mitre_atlas="AML.T0010",
                                            owasp_llm="LLM04:2025 Supply Chain",
                                        )
                                    )
                                    member_findings.extend(pfindings)
                            else:
                                ops_exhausted = True
                            nbuf = io.BytesIO(blob)
                            if zipfile.is_zipfile(nbuf):
                                member_findings.append(
                                    Finding(
                                        rule_id="PS-ZIP-006",
                                        category="zip_pickle_polyglot",
                                        severity="HIGH",
                                        confidence="HIGH",
                                        title="Prepended data / ZIP polyglot member inside tar archive",
                                        location=loc,
                                        detail=f"Tar member `{nm}` is a `.npy` file followed by a valid ZIP archive EOCD.",
                                        remediation="Quarantine archive; legitimate NumPy files are never ZIP polyglots.",
                                        mitre_atlas="AML.T0010",
                                        owasp_llm="LLM04:2025 Supply Chain",
                                    )
                                )
                                nbuf.seek(0)
                                zbudget = [read_budget]
                                _, zf_findings = scan_zip_archive(
                                    loc, fileobj=nbuf, size=len(blob), _depth=1, _budget=zbudget, _ops_budget=ops_budget
                                )
                                read_budget = zbudget[0]
                                member_findings.extend(zf_findings)
                        elif is_pkl_member:
                            nbuf = io.BytesIO(blob)
                            if blob.startswith(b"PK\x03\x04"):
                                zbudget = [read_budget]
                                _, zf_findings = scan_zip_archive(
                                    loc,
                                    is_pytorch_zip=True,
                                    fileobj=nbuf,
                                    size=len(blob),
                                    _depth=1,
                                    _budget=zbudget,
                                    _ops_budget=ops_budget,
                                )
                                read_budget = zbudget[0]
                                member_findings.extend(zf_findings)
                            else:
                                # Trace pickle FIRST so prepended-pickle/ZIP polyglots (e.g. model.pt = M + okzip) never evade PS-PKL-001.
                                head = blob[:SNIFF_SAMPLE_BYTES]
                                if ops_budget[0] <= 0:
                                    ops_exhausted = True
                                else:
                                    pmeta, pfindings = scan_pickle_bytes(blob, loc, _ops_budget=ops_budget)
                                    unconfirmed_pkl = not _confirmed_pickle_trace(
                                        pmeta, pfindings, allow_bare_global=True
                                    )
                                    is_st_pkl = False
                                    if (unconfirmed_pkl or _is_trivial_pure_data_pickle(pmeta, pfindings)) and len(blob) >= 9:
                                        try:
                                            is_st_pkl = sniff_safetensors_stream(io.BytesIO(blob), len(blob))
                                        except (OSError, ValueError, TypeError):
                                            is_st_pkl = False
                                    if is_st_pkl:
                                        if ext != ".safetensors" and not _is_hash_blob_name(nm):
                                            member_findings.append(_disguised_st_finding(loc, nm, ext, "Tar"))
                                    elif head[:2] in _ZLIB_PREFIXES or head.startswith(_COMPRESSED_PICKLE_PREFIXES):
                                        if _is_confirmed_compressed_pickle(pmeta, pfindings):
                                            member_findings.extend(pfindings)
                                        else:
                                            member_findings.append(_compressed_pickle_finding(loc, head))
                                    elif ext == ".bin":
                                        if _has_explicit_pickle_header(head) or not unconfirmed_pkl:
                                            member_findings.extend(pfindings)
                                    else:
                                        member_findings.extend(pfindings)
                                if zipfile.is_zipfile(nbuf):
                                    member_findings.append(
                                        Finding(
                                            rule_id="PS-ZIP-006",
                                            category="zip_pickle_polyglot",
                                            severity="HIGH",
                                            confidence="HIGH",
                                            title="Prepended pickle / ZIP polyglot member inside tar archive",
                                            location=loc,
                                            detail=f"Tar member `{nm}` starts with non-ZIP bytes before a valid ZIP archive EOCD.",
                                            remediation="Quarantine archive; legitimate checkpoints are never pickle/ZIP polyglots.",
                                            mitre_atlas="AML.T0010",
                                            owasp_llm="LLM04:2025 Supply Chain",
                                        )
                                    )
                                    nbuf.seek(0)
                                    zbudget = [read_budget]
                                    _, zf_findings = scan_zip_archive(
                                        loc,
                                        is_pytorch_zip=True,
                                        fileobj=nbuf,
                                        size=len(blob),
                                        _depth=1,
                                        _budget=zbudget,
                                        _ops_budget=ops_budget,
                                    )
                                    read_budget = zbudget[0]
                                    member_findings.extend(zf_findings)
                        elif is_script_member:
                            if _has_explicit_pickle_header(blob):
                                if ops_budget[0] <= 0:
                                    ops_exhausted = True
                                else:
                                    _, pfindings = scan_pickle_bytes(blob, loc, total_size=m.size, _ops_budget=ops_budget)
                                    member_findings.extend(pfindings)
                            if len(blob) < m.size or len(blob) > 512_000:
                                skipped_members += 1
                                blob = blob[:512_000]
                            if not blob:
                                continue
                            txt = blob.decode("utf-8", errors="replace")
                            s_rules = SCRIPT_RULES
                            if ext == ".py" and _parses_as_python(txt):
                                s_rules = tuple(r for r in SCRIPT_RULES if r.rule_id != "PS-SCR-006")
                            member_findings.extend(run_pattern_rules(txt, loc, s_rules))
                            if ext == ".py":
                                member_findings.extend(scan_python_ast(txt, loc))
                            member_findings.extend(check_hidden_unicode(txt, loc))
                    except MemoryError:
                        raise
                    except Exception as exc:
                        member_findings.append(
                            Finding(
                                rule_id="PS-TAR-000",
                                category="tar_parse_error",
                                severity="MEDIUM",
                                confidence="MEDIUM",
                                title="Failed to inspect tar member cleanly",
                                location=f"{path.name}:{nm}",
                                detail=f"{type(exc).__name__}: {exc}",
                                remediation="Verify archive integrity; unreadable members can hide scanner-evasion payloads.",
                            )
                        )
                elif ext not in _ARCHIVE_SKIP_SNIFF_EXTS:
                    try:
                        if read_budget <= 0 or m.size > read_budget:
                            skipped_members += 1
                            continue
                        fobj = tf.extractfile(m)
                        if fobj is None:
                            continue
                        head = fobj.read(min(m.size, SNIFF_SAMPLE_BYTES, read_budget))
                        read_budget -= len(head)
                        has_zip_hint = head.startswith(b"PK\x03\x04") or b"PK\x03\x04" in head
                        has_npy_hint = head.startswith(b"\x93NUMPY")
                        has_pkl_hint = _has_explicit_pickle_header(head)
                        st_hdr_len = (
                            None
                            if (
                                ext == ".safetensors"
                                or _is_hash_blob_name(nm)
                                or has_npy_hint
                                or head.startswith((b"PK\x03\x04", b"GGUF"))
                            )
                            else _has_safetensors_head_hint(head, m.size)
                        )
                        if not has_pkl_hint:
                            if ops_budget[0] <= 0:
                                ops_exhausted = True
                            else:
                                has_pkl_hint = looks_like_pickle_magic(head, _ops_budget=ops_budget)
                        if has_zip_hint or has_npy_hint or has_pkl_hint:
                            need = m.size - len(head)
                            if need > read_budget:
                                skipped_members += 1
                                continue
                            rest = fobj.read(need) if need > 0 else b""
                            read_budget -= len(rest)
                            blob = head + rest
                            loc = f"{path.name}:{nm}"
                            st_checked_tar = False
                            if has_pkl_hint and not has_npy_hint:
                                if ops_budget[0] > 0:
                                    pmeta, pfindings = scan_pickle_bytes(blob, loc, _ops_budget=ops_budget)
                                    unconfirmed_unk = not _confirmed_pickle_trace(
                                        pmeta, pfindings, allow_bare_global=True
                                    )
                                    is_st_unk = False
                                    if (unconfirmed_unk or _is_trivial_pure_data_pickle(pmeta, pfindings)) and len(blob) >= 9:
                                        st_checked_tar = True
                                        try:
                                            is_st_unk = sniff_safetensors_stream(io.BytesIO(blob), len(blob))
                                        except (OSError, ValueError, TypeError):
                                            is_st_unk = False
                                    if is_st_unk:
                                        if ext != ".safetensors" and not _is_hash_blob_name(nm):
                                            member_findings.append(_disguised_st_finding(loc, nm, ext, "Tar"))
                                    elif _has_explicit_pickle_header(head) or _confirmed_pickle_trace(pmeta, pfindings):
                                        member_findings.extend(pfindings)
                                else:
                                    ops_exhausted = True
                            if not st_checked_tar and st_hdr_len is not None:
                                try:
                                    if sniff_safetensors_stream(io.BytesIO(blob), len(blob)):
                                        member_findings.append(_disguised_st_finding(loc, nm, ext, "Tar"))
                                except (OSError, ValueError, TypeError):
                                    pass
                            if has_npy_hint:
                                if ops_budget[0] > 0:
                                    member_findings.extend(
                                        _scan_npy_stream(io.BytesIO(blob), loc, len(blob), _ops_budget=ops_budget)
                                    )
                                else:
                                    ops_exhausted = True
                            if has_zip_hint:
                                nbuf = io.BytesIO(blob)
                                if zipfile.is_zipfile(nbuf):
                                    nbuf.seek(0)
                                    zbudget = [read_budget]
                                    _, zf_findings = scan_zip_archive(
                                        loc, fileobj=nbuf, size=len(blob), _depth=1, _budget=zbudget, _ops_budget=ops_budget
                                    )
                                    read_budget = zbudget[0]
                                    member_findings.extend(zf_findings)
                        elif st_hdr_len is not None:
                            probe_need = 8 + min(st_hdr_len, SAFETENSORS_SNIFF_PROBE)
                            st_buf = head
                            if probe_need > len(head):
                                extra_need = probe_need - len(head)
                                if extra_need > read_budget:
                                    skipped_members += 1
                                    continue
                                extra = fobj.read(extra_need)
                                read_budget -= len(extra)
                                st_buf = head + extra
                            try:
                                if sniff_safetensors_stream(io.BytesIO(st_buf), m.size):
                                    member_findings.append(_disguised_st_finding(f"{path.name}:{nm}", nm, ext, "Tar"))
                            except (OSError, ValueError, TypeError):
                                pass
                    except MemoryError:
                        raise
                    except Exception as exc:
                        member_findings.append(
                            Finding(
                                rule_id="PS-TAR-000",
                                category="tar_parse_error",
                                severity="MEDIUM",
                                confidence="MEDIUM",
                                title="Failed to inspect tar member cleanly",
                                location=f"{path.name}:{nm}",
                                detail=f"{type(exc).__name__}: {exc}",
                                remediation="Verify archive integrity; unreadable members can hide scanner-evasion payloads.",
                            )
                        )

            _flush_tar_findings()
    except MemoryError:
        raise
    except Exception as exc:
        _flush_tar_findings()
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
