"""Static, read-only SafeTensors header, offset bounds, slack-space, and trailing overlay validator."""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
import struct
from typing import Any

from .gguf_parser import find_magic
from .rules import check_hidden_unicode, run_pattern_rules, TEMPLATE_RULES
from .schema import Finding

MAX_SAFETENSORS_HEADER = 100 * 1024 * 1024  # 100 MiB
SAFETENSORS_SNIFF_PROBE = 64 * 1024        # bounded JSON-header probe used for extension-independent sniffing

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
    except MemoryError:
        raise
    except OSError:
        return None, b"", False
    return None, b"", True


def sniff_safetensors_stream(fileobj: Any, size: int) -> bool:
    """Return True if the stream starts with a plausible SafeTensors header, regardless of extension.

    Reads only the 8-byte header length and a bounded JSON-header probe so it can run on local and
    HTTP-Range streams before format dispatch. The full validator still decides severity/findings.
    """
    try:
        if not isinstance(size, int) or size < 9:
            return False
        fileobj.seek(0)
        raw_len = fileobj.read(8)
        if len(raw_len) < 8:
            return False
        (hlen,) = struct.unpack("<Q", raw_len)
        if hlen == 0 or hlen > MAX_SAFETENSORS_HEADER or 8 + hlen > size:
            return False
        probe_len = min(hlen, SAFETENSORS_SNIFF_PROBE)
        probe = fileobj.read(probe_len)
        if len(probe) < probe_len:
            return False
        if hlen <= SAFETENSORS_SNIFF_PROBE:
            header = json.loads(probe.decode("utf-8"))
            if not isinstance(header, dict) or not header:
                return False
            if "__metadata__" in header:
                return True
            return any(
                isinstance(v, dict) and "dtype" in v and "shape" in v and "data_offsets" in v
                for v in header.values()
            )
        stripped = probe.lstrip()
        return b"\x00" not in probe and stripped.startswith(b"{") and (
            (b'"dtype"' in probe and b'"shape"' in probe and b'"data_offsets"' in probe)
            or b'"__metadata__"' in probe
        )
    except (ValueError, UnicodeDecodeError, struct.error, TypeError):
        return False


def sniff_safetensors_file(path: Path, *, size: int | None = None) -> bool:
    """Extension-independent SafeTensors sniff for a local file."""
    size = size if size is not None else path.stat().st_size
    try:
        with path.open("rb") as f:
            return sniff_safetensors_stream(f, size)
    except OSError:
        return False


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
    except MemoryError:
        raise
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
