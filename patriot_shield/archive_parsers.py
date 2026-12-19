"""Read-only inspectors for ZIP, TAR, Keras (.keras/.h5), and ONNX model artifacts."""

from __future__ import annotations

import contextlib
import errno
import json
from pathlib import Path
import re
import tarfile
from typing import Any
import zipfile

from .pickle_vm import (
    _is_pickle_start,
    _is_raw_tensor_storage,
    _scan_npy_stream,
    MAX_PICKLE_SCAN_BYTES,
    MAX_ZIP_ENTRIES,
    scan_pickle_bytes,
)
from .rules import check_hidden_unicode, run_pattern_rules, SCRIPT_RULES
from .schema import Finding

MAX_ZIP_UNCOMPRESSED_BYTES = 4 * 1024**3    # 4 GiB
SCRIPT_EXTS = {".py", ".ps1", ".psm1", ".bat", ".cmd", ".sh", ".bash", ".js", ".mjs", ".cjs", ".ts", ".vbs", ".hta"}
BIN_EXTS = {".exe", ".dll", ".msi", ".scr", ".com", ".sys", ".so", ".dylib"}


# ---------------------------------------------------------------------------
# 1. ZIP / PyTorch Archive Inspector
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
            pickle_capable = is_pytorch_zip or name.lower().endswith((".npz", ".keras", ".pt", ".pth", ".ckpt", ".bin"))
            member_err_sev = "HIGH" if pickle_capable else "MEDIUM"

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
                except MemoryError:
                    raise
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
                        if _raw_text_has_keras_lambda(raw_config):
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
    except MemoryError:
        raise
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
