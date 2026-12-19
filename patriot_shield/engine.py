"""Unified scan orchestration engine for local files, local model bundles, and remote Hugging Face repos."""

from __future__ import annotations

import ast
import dataclasses
import hashlib
import os
from pathlib import Path
import re
from typing import Any

from .adapters import run_external_adapters
from .ast_analyzer import scan_python_ast
from .artifact_parsers import (
    BIN_EXTS,
    looks_like_pickle_magic,
    scan_adapter_config_json,
    scan_hf_config_json,
    scan_index_json,
    scan_keras_file,
    scan_mcp_json,
    scan_modelfile_text,
    scan_npy_file,
    _scan_npy_stream,
    scan_chat_template_json,
    scan_onnx_file,
    scan_pickle_bytes,
    scan_pickle_file,
    scan_requirements_txt,
    scan_safetensors_file,
    scan_tar_archive,
    scan_tokenizer_config_json,
    scan_zip_archive,
    SCRIPT_EXTS,
)
from .gguf_parser import GGUFInspectResult, scan_local_gguf, scan_remote_gguf
from .jinja_analyzer import scan_jinja_template_structural
from .hf_remote import (
    fetch_hf_repo_metadata,
    fetch_hf_text_file,
    get_hf_headers,
    hf_resolve_url,
    parse_hf_target,
    RemoteRangeFile,
)
from .rules import check_hidden_unicode, MCP_TOOL_RULES, run_pattern_rules, SCRIPT_RULES, TEMPLATE_RULES
from .schema import AssessmentReport, Finding, SubjectInfo
from .template_diff import compare_chat_templates, load_base_chat_template

PICKLE_EXTS = {".pt", ".pth", ".pkl", ".pickle", ".ckpt", ".bin", ".joblib"}
NUMPY_EXTS = {".npy", ".npz"}
MAX_REMOTE_SNIFFS = 200
# Big tokenizer / vocabulary data, not configuration.
REMOTE_JSON_DATA_FILES = {"tokenizer.json", "vocab.json", "merges.txt", "tokenizer.model", "spiece.model", "sentencepiece.bpe.model"}
# Formats that are checked elsewhere or are plain media / docs; no need to sniff their first bytes.
REMOTE_KNOWN_DATA_EXTS = {
    ".gguf", ".safetensors", ".md", ".txt", ".gitattributes", ".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg",
    ".model", ".tiktoken", ".json", ".yaml", ".yml", ".csv", ".parquet", ".arrow", ".mlmodel", ".msgpack", ".pdf",
}
KERAS_EXTS = {".keras", ".h5", ".hdf5"}
DOC_EXTS = {".md", ".txt", ".yaml", ".yml", ".toml", ".jinja", ".jinja2", ".tmpl", ".cursorrules", ".windsurfrules"}
MCP_JSON_HINTS = ("mcp", "tool", "plugin", "skill", "claude_desktop_config", "agent")
# Only git's own object store is skipped (its contents are compressed copies); every other folder is scanned,
# because "node_modules" or ".venv" inside a model package is exactly where a payload would hide.
SKIP_DIRS = {".git"}
MAX_DIR_FILES = 5000
MAX_TEXT_READ_BYTES = 8 * 1024 * 1024
# Magic bytes for files whose extension says nothing (or lies).
EXEC_MAGIC = (
    (b"MZ", "Windows PE executable"),
    (b"\x7fELF", "ELF executable"),
    (b"\xcf\xfa\xed\xfe", "Mach-O executable"),
    (b"\xce\xfa\xed\xfe", "Mach-O executable"),
    (b"\xfe\xed\xfa\xcf", "Mach-O executable"),
)
COMPRESSED_MAGIC = (
    (b"\x1f\x8b", "gzip"), (b"BZh", "bzip2"), (b"\xfd7zXZ\x00", "xz"), (b"\x28\xb5\x2f\xfd", "zstd"),
    (b"7z\xbc\xaf\x27\x1c", "7-Zip"), (b"Rar!", "RAR"),
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(4 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _extract_repo_from_url(url: str) -> str | None:
    m = re.search(r"huggingface\.co/([A-Za-z0-9._-]+/[A-Za-z0-9._-]+)", url or "")
    return m.group(1) if m else None


def _is_modelfile(name: str) -> bool:
    low = Path(name).name.lower()
    return low == "modelfile" or low.startswith("modelfile.") or low.endswith(".modelfile")


# Human documentation: install one-liners, PowerShell and demo IPs are normal here, unlike in templates
# or agent instruction files (.cursorrules), which are fed to a model verbatim.
PROSE_EXTS = {".md", ".txt", ".rst"}
_DOC_SOFTEN = {"PS-TPL-002": "MEDIUM", "PS-TPL-004": "MEDIUM", "PS-TPL-010": "LOW", "PS-TPL-008": "LOW", "PS-TPL-005": "HIGH"}


def _soften_doc_finding(f: Finding) -> Finding:
    sev = _DOC_SOFTEN.get(f.rule_id)
    if not sev:
        return f
    return dataclasses.replace(
        f,
        severity=sev,
        detail=f.detail + " Found in documentation, where install commands and example addresses are common; "
        "it only matters if you or an agent follow it.",
    )


def _parses_as_python(text: str) -> bool:
    try:
        ast.parse(text)
        return True
    except Exception:
        return False


def _scan_text_companion(text: str, rel: str, filename: str) -> tuple[dict[str, str], list[Finding]]:
    """Inspect a companion text/config/script/Modelfile inside a local or remote package."""
    low = Path(filename).name.lower()
    ext = Path(low).suffix
    templates: dict[str, str] = {}
    findings: list[Finding] = []

    if _is_modelfile(low):
        _, mf_findings = scan_modelfile_text(text, rel)
        findings.extend(mf_findings)
    elif low in ("config.json", "preprocessor_config.json", "processor_config.json", "feature_extractor_config.json"):
        _, cfg_findings = scan_hf_config_json(text, rel)
        findings.extend(cfg_findings)
    elif low == "tokenizer_config.json":
        templates, tc_findings = scan_tokenizer_config_json(text, rel)
        findings.extend(tc_findings)
    elif low == "chat_template.json":
        templates, ct_findings = scan_chat_template_json(text, rel)
        findings.extend(ct_findings)
    elif low == "adapter_config.json":
        _, adp_findings = scan_adapter_config_json(text, rel)
        findings.extend(adp_findings)
    elif low.endswith(".index.json"):
        _, idx_findings = scan_index_json(text, rel)
        findings.extend(idx_findings)
    elif low == "requirements.txt" or (low.startswith("requirements") and ext == ".txt"):
        _, req_findings = scan_requirements_txt(text, rel)
        findings.extend(req_findings)
    elif low.endswith((".jinja", ".jinja2", ".tmpl")) or low == "chat_template.jinja":
        templates["chat_template.jinja"] = text
        findings.extend(run_pattern_rules(text, rel, TEMPLATE_RULES))
        j_findings = scan_jinja_template_structural(text, rel)
        seen_ids = {f.rule_id for f in findings if f.location == rel}
        findings.extend(f for f in j_findings if f.rule_id not in seen_ids)
        findings.extend(check_hidden_unicode(text, rel))
    elif ext == ".json":
        if any(hint in low for hint in MCP_JSON_HINTS) or '"mcpServers"' in text or '"inputSchema"' in text:
            _, mcp_findings = scan_mcp_json(text, rel)
            findings.extend(mcp_findings)
        else:
            findings.extend(check_hidden_unicode(text, rel))
    elif ext in SCRIPT_EXTS:
        rules = SCRIPT_RULES
        if ext == ".py" and _parses_as_python(text):
            # The AST pass judges process/network calls precisely; the regex twin would only duplicate it.
            rules = tuple(r for r in SCRIPT_RULES if r.rule_id != "PS-SCR-006")
        findings.extend(run_pattern_rules(text, rel, rules))
        if ext == ".py":
            findings.extend(scan_python_ast(text, rel))
        findings.extend(check_hidden_unicode(text, rel))
    elif ext in DOC_EXTS or low in ("readme", "license", "notice", ".cursorrules", ".windsurfrules"):
        # Skip Jinja SSTI (PS-TPL-001) and generic URL (PS-TPL-009) on Markdown docs where Python snippets & links are normal
        doc_rules = tuple(r for r in TEMPLATE_RULES if r.rule_id not in ("PS-TPL-001", "PS-TPL-009"))
        doc_findings = run_pattern_rules(text, rel, doc_rules)
        if ext in PROSE_EXTS or low in ("readme", "license", "notice"):
            doc_findings = [_soften_doc_finding(f) for f in doc_findings]
        findings.extend(doc_findings)
        findings.extend(run_pattern_rules(text, rel, MCP_TOOL_RULES))
        findings.extend(check_hidden_unicode(text, rel))
    return templates, findings


def _scan_local_file(
    path: Path,
    rel: str,
    *,
    hash_weights: bool = False,
) -> tuple[dict[str, Any], dict[str, str], str | None, list[Finding]]:
    """Scan one local file. Returns (artifact_record, chat_templates, inferred_base_repo, findings)."""
    low = path.name.lower()
    ext = path.suffix.lower()
    size = path.stat().st_size
    rec: dict[str, Any] = {"path": rel, "size_bytes": size}
    templates: dict[str, str] = {}
    inferred_base: str | None = None
    findings: list[Finding] = []

    # Magic-byte sniffing to defeat extension-mismatch disguised pickles (CVE-2025-10155)
    head = b""
    if size > 0:
        try:
            with path.open("rb") as hf:
                head = hf.read(64)
        except Exception:
            head = b""

    exec_kind = next((label for sig, label in EXEC_MAGIC if head.startswith(sig)), None)
    if exec_kind and ext not in BIN_EXTS and ext not in (".safetensors", ".gguf", ".txt", ".md", ".json"):
        rec["format"] = "binary_executable"
        findings.append(
            Finding(
                rule_id="PS-BIN-002",
                category="disguised_executable_binary",
                severity="HIGH",
                confidence="HIGH",
                title=f"{exec_kind} hidden under extension `{ext or '(none)'}`",
                location=rel,
                detail=f"`{rel}` starts with {exec_kind} magic bytes; model packages have no reason to ship programs.",
                evidence=f"head_hex={head[:8].hex()}",
                remediation="Quarantine; do not run or let an agent run files from this package.",
                mitre_atlas="AML.T0010",
                owasp_llm="LLM04:2025 Supply Chain",
            )
        )
        return rec, templates, inferred_base, findings

    if ext not in PICKLE_EXTS and looks_like_pickle_magic(head):
        rec["format"] = "disguised_pickle"
        findings.append(
            Finding(
                rule_id="PS-FMT-001",
                category="extension_mismatch_pickle",
                severity="HIGH",
                confidence="HIGH",
                title="Python Pickle payload disguised under non-pickle extension (CVE-2025-10155 pattern)",
                location=rel,
                detail=f"File `{rel}` begins with Python pickle magic bytes despite extension `{ext or '(none)'}`.",
                evidence=f"head_hex={head[:12].hex()}",
                remediation="Inspect or quarantine; extension mismatches are used to bypass filename-based model scanners.",
                mitre_atlas="AML.T0010",
                owasp_llm="LLM04:2025 Supply Chain",
            )
        )
        with path.open("rb") as pf:
            pmeta, pfindings = scan_pickle_bytes(pf, rel, total_size=size)
        rec["pickle"] = pmeta
        findings.extend(pfindings)
        return rec, templates, inferred_base, findings

    if ext == ".gguf" or head.startswith(b"GGUF"):   # Ollama stores GGUFs as sha256-<hex> blobs
        rec["format"] = "gguf"
        gres, gfindings = scan_local_gguf(path)
        findings.extend(gfindings)
        if gres is not None:
            rec["gguf"] = gres.to_summary()
            templates.update(gres.chat_templates)
            repo_url = str(
                gres.metadata.get("general.base_model.0.repo_url")
                or gres.metadata.get("general.source.url")
                or ""
            )
            inferred_base = _extract_repo_from_url(repo_url)
        if hash_weights or size <= 50 * 1024 * 1024:
            rec["sha256"] = sha256_file(path)
    elif ext == ".safetensors":
        rec["format"] = "safetensors"
        smeta, sfindings = scan_safetensors_file(path)
        rec["safetensors"] = smeta
        findings.extend(sfindings)
        if hash_weights or size <= 50 * 1024 * 1024:
            rec["sha256"] = sha256_file(path)
    elif ext in PICKLE_EXTS:
        pmeta, pfindings = scan_pickle_file(path)
        rec["format"] = "binary_data" if pmeta.get("format") == "binary_data" else "pickle"
        rec["pickle"] = pmeta
        findings.extend(pfindings)
        if hash_weights or size <= 50 * 1024 * 1024:
            rec["sha256"] = sha256_file(path)
    elif ext in KERAS_EXTS:
        rec["format"] = "keras"
        kmeta, kfindings = scan_keras_file(path)
        rec["keras"] = kmeta
        findings.extend(kfindings)
    elif ext == ".onnx":
        rec["format"] = "onnx"
        ometa, ofindings = scan_onnx_file(path)
        rec["onnx"] = ometa
        findings.extend(ofindings)
    elif ext == ".npy":
        rec["format"] = "pickle"
        nmeta, nfindings = scan_npy_file(path)
        rec["npy"] = nmeta
        findings.extend(nfindings)
    elif ext in (".zip", ".npz"):
        rec["format"] = "zip"
        zmeta, zfindings = scan_zip_archive(path)
        rec["zip"] = zmeta
        findings.extend(zfindings)
    elif head.startswith(b"PK\x03\x04") and ext not in DOC_EXTS:
        rec["format"] = "zip"
        zmeta, zfindings = scan_zip_archive(path)
        rec["zip"] = zmeta
        findings.extend(zfindings)
    elif head.startswith(b"\x93NUMPY"):
        rec["format"] = "pickle"
        nmeta, nfindings = scan_npy_file(path)
        rec["npy"] = nmeta
        findings.extend(nfindings)
    elif ext in BIN_EXTS:
        rec["format"] = "binary_executable"
        findings.append(
            Finding(
                rule_id="PS-BIN-001",
                category="unexpected_executable_binary",
                severity="HIGH",
                confidence="HIGH",
                title="Executable binary file present inside model package",
                location=rel,
                detail=f"Model package contains binary executable `{rel}` ({size:,} bytes). Open-weight model packages do not require OS executables.",
                remediation="Verify why an executable is bundled with model weights; quarantine if unexpected.",
                mitre_atlas="AML.T0010",
                owasp_llm="LLM04:2025 Supply Chain",
            )
        )
    elif (
        _is_modelfile(low)
        or low in ("config.json", "tokenizer_config.json", "readme", "license", "notice", ".cursorrules", ".windsurfrules")
        or ext in SCRIPT_EXTS
        or ext in DOC_EXTS
        or ext == ".json"
    ):
        rec["format"] = "text_or_config"
        with path.open("rb") as tf:
            raw = tf.read(MAX_TEXT_READ_BYTES)
        text = raw.decode("utf-8", errors="replace")
        t_found, tfindings = _scan_text_companion(text, rel, path.name)
        templates.update(t_found)
        findings.extend(tfindings)
        if size > MAX_TEXT_READ_BYTES:
            findings.append(_partial_text_finding(rel, size))
        else:
            rec["sha256"] = hashlib.sha256(raw).hexdigest()
    elif low.endswith((".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tbz2", ".tar.xz", ".txz")):
        rec["format"] = "tar_archive"
        tmeta, tfindings = scan_tar_archive(path)
        rec["tar"] = tmeta
        findings.extend(tfindings)
    else:
        compressed = next((label for sig, label in COMPRESSED_MAGIC if head.startswith(sig)), None)
        if compressed or ext in (".tar", ".tgz", ".gz", ".bz2", ".xz", ".zst", ".7z", ".rar"):
            rec["format"] = "compressed_archive"
            findings.append(
                Finding(
                    rule_id="PS-ARC-001",
                    category="uninspected_compressed_archive",
                    severity="LOW",
                    confidence="HIGH",
                    title=f"Compressed archive ({compressed or ext}) was not unpacked or inspected",
                    location=rel,
                    detail="Patriot Shield does not decompress archives; anything inside was not checked.",
                    remediation="Unpack it into an empty folder and scan that folder before use.",
                    owasp_llm="LLM04:2025 Supply Chain",
                )
            )
        else:
            rec["format"] = "other"

    _relocate(findings, path.name, rel)
    return rec, templates, inferred_base, findings


def _partial_text_finding(rel: str, size: int) -> Finding:
    return Finding(
        rule_id="PS-FMT-002",
        category="text_partially_scanned",
        severity="MEDIUM",
        confidence="HIGH",
        title="Large text/script file only partly scanned",
        location=rel,
        detail=f"`{rel}` is {size:,} bytes; only the first {MAX_TEXT_READ_BYTES:,} bytes were checked. Padding is a known way to push a payload past scanners.",
        remediation="Review the rest of the file by hand before trusting it.",
        owasp_llm="LLM04:2025 Supply Chain",
    )


def _relocate(findings: list[Finding], name: str, rel: str) -> None:
    """Parsers label findings with the bare file name; report the path inside the package instead."""
    if name == rel:
        return
    for f in findings:
        if f.location == name:
            f.location = rel
        elif f.location.startswith(name + ":"):
            f.location = rel + f.location[len(name):]


def _check_cross_quant_template_consistency(report: AssessmentReport) -> None:
    """Flag if two GGUF quants of the same architecture in one package disagree on tokenizer.chat_template."""
    by_arch: dict[str, dict[str, list[str]]] = {}
    for art in report.artifacts_scanned:
        if art.get("format") != "gguf":
            continue
        g = art.get("gguf") or {}
        t_hashes = g.get("chat_template_sha256") or {}
        main_hash = t_hashes.get("tokenizer.chat_template")
        if not main_hash:
            continue
        arch = str((g.get("metadata") or {}).get("general.architecture") or "unknown")
        by_arch.setdefault(arch, {}).setdefault(main_hash, []).append(str(art.get("path") or ""))

    for arch, hash_map in by_arch.items():
        if len(hash_map) > 1:
            summary = "; ".join(f"{h[:12]} ({', '.join(paths[:2])})" for h, paths in list(hash_map.items())[:4])
            report.findings.append(
                Finding(
                    rule_id="PS-DIFF-003",
                    category="inconsistent_gguf_chat_templates",
                    severity="MEDIUM",
                    confidence="HIGH",
                    title=f"GGUF files for architecture `{arch}` have different chat_templates in the same package",
                    location=report.subject.target,
                    detail=(
                        f"Found {len(hash_map)} distinct `tokenizer.chat_template` hashes across `{arch}` GGUF files "
                        f"({summary}). Multi-quant repositories normally share an identical chat template."
                    ),
                    evidence=summary[:220],
                    remediation="Diff each GGUF quant's template with `patriot-shield diff-template` before loading.",
                    mitre_atlas="AML.T0051.001",
                    owasp_llm="LLM04:2025 Supply Chain",
                )
            )


def _run_template_diff_if_available(
    report: AssessmentReport,
    primary_template: tuple[str, str] | None,
    base_ref: str | None,
    *,
    allow_network: bool,
    token: str | None,
) -> None:
    if not primary_template:
        report.coverage["upstream_template_diff"] = "skipped (no chat_template present)"
        return
    if not base_ref:
        report.coverage["upstream_template_diff"] = "skipped (no --base specified or inferred)"
        return
    target_label, target_tmpl = primary_template
    try:
        base_tmpl, base_label = load_base_chat_template(base_ref, token=token, allow_network=allow_network)
        if not base_tmpl:
            report.coverage["upstream_template_diff"] = f"unavailable ({base_label})"
            return
        diff_summary, diff_findings = compare_chat_templates(
            target_tmpl,
            base_tmpl,
            target_label=target_label,
            base_label=base_label,
        )
        report.template_diff = diff_summary
        report.findings.extend(diff_findings)
        report.coverage["upstream_template_diff"] = f"executed ({diff_summary['status']})"
    except Exception as exc:
        msg = str(exc)
        if "401" in msg or "403" in msg or "Unauthorized" in msg or "Forbidden" in msg:
            report.coverage["upstream_template_diff"] = f"skipped (base `{base_ref}` is gated; set HF_TOKEN to compare)"
        else:
            report.coverage["upstream_template_diff"] = "error"
            report.errors.append(f"Upstream chat_template diff failed for base `{base_ref}`: {exc}")


def scan_local_target(
    target_path: Path,
    *,
    base_ref: str | None = None,
    auto_base_diff: bool = True,
    allow_network: bool = True,
    hash_weights: bool = False,
    run_external: bool = False,
    token: str | None = None,
) -> AssessmentReport:
    """Scan a local file or directory model package."""
    p = target_path.resolve()
    if not p.exists():
        subj = SubjectInfo(target=str(target_path), identity_layer="model_artifact", artifact_format="missing")
        rep = AssessmentReport(subject=subj, errors=[f"Target path does not exist: {target_path}"])
        return rep

    is_dir = p.is_dir()
    subject = SubjectInfo(
        target=str(p),
        identity_layer="model_package" if is_dir else "model_artifact",
        artifact_format="directory" if is_dir else (p.suffix.lower().lstrip(".") or "file"),
        size_bytes=None if is_dir else p.stat().st_size,
    )
    report = AssessmentReport(
        subject=subject,
        coverage={
            "gguf_binary_and_eof_overlay": "not_applicable",
            "chat_template_agent_takeout": "executed",
            "unicode_trojan_source": "executed",
            "pickle_opcode_vm": "not_applicable",
            "safetensors_bounds": "not_applicable",
            "companion_scripts_and_modelfiles": "executed",
            "upstream_template_diff": "pending",
        },
    )

    files_to_scan: list[tuple[Path, str]] = []
    if is_dir:
        capped = False
        for root, dirs, filenames in os.walk(p, onerror=lambda e: report.errors.append(f"Could not list `{e.filename}`: {e.strerror}")):
            kept = []
            for d in sorted(dirs):
                full_dir = Path(root) / d
                rel_dir = full_dir.relative_to(p).as_posix()
                if d in SKIP_DIRS:
                    report.limitations.append(f"Skipped git object store `{rel_dir}` (compressed history, not package files).")
                elif full_dir.is_symlink():
                    report.errors.append(f"Did not follow symlinked folder `{rel_dir}`; scan its target separately.")
                else:
                    kept.append(d)
            dirs[:] = kept
            for fn in sorted(filenames):
                full = Path(root) / fn
                rel = full.relative_to(p).as_posix()
                if full.is_symlink():
                    try:
                        resolved = full.resolve(strict=False)
                        escapes = not resolved.is_relative_to(p)
                    except Exception:
                        escapes = True
                    if escapes:
                        report.findings.append(
                            Finding(
                                rule_id="PS-FS-001",
                                category="local_symlink_escape",
                                severity="HIGH",
                                confidence="HIGH",
                                title="Symlinked file inside model directory points outside package root",
                                location=rel,
                                detail=f"Symlink `{rel}` targets outside `{p.name}`; refused to follow it.",
                                remediation="Remove escaping symlinks from untrusted model directories.",
                                mitre_atlas="AML.T0010",
                                owasp_llm="LLM04:2025 Supply Chain",
                            )
                        )
                        continue
                if len(files_to_scan) >= MAX_DIR_FILES:
                    capped = True
                    break
                files_to_scan.append((full, rel))
            if capped:
                report.errors.append(f"Directory scan stopped at {MAX_DIR_FILES} files; the rest were not inspected.")
                break
    else:
        files_to_scan.append((p, p.name))

    primary_template: tuple[str, str] | None = None
    inferred_base: str | None = None
    gguf_unknown_types: list[int] = []

    other_files: list[str] = []
    for full, rel in files_to_scan:
        try:
            rec, templates, base_candidate, findings = _scan_local_file(full, rel, hash_weights=hash_weights)
        except Exception as exc:   # one unreadable file must not hide the rest of the package
            report.errors.append(f"Could not inspect `{rel}`: {type(exc).__name__}: {exc}")
            continue
        if rec.get("format") == "other":
            other_files.append(rel)
        report.artifacts_scanned.append(rec)
        report.findings.extend(findings)
        if rec.get("sha256"):
            subject.artifact_hashes[rel] = rec["sha256"]

        fmt = rec.get("format")
        if fmt == "gguf":
            report.coverage["gguf_binary_and_eof_overlay"] = "executed"
            gmeta = rec.get("gguf") or {}
            if gmeta.get("eof_check_status") == "unknown_ggml_type":
                gguf_unknown_types.extend(gmeta["unknown_ggml_types"])
            if not subject.metadata and gmeta.get("metadata"):
                subject.metadata = dict(gmeta["metadata"])
        elif fmt == "safetensors":
            report.coverage["safetensors_bounds"] = "executed"
        elif fmt == "pickle":
            report.coverage["pickle_opcode_vm"] = "executed"

        if "tokenizer.chat_template" in templates and primary_template is None:
            primary_template = (f"{rel}:tokenizer.chat_template", templates["tokenizer.chat_template"])
        elif templates and primary_template is None:
            k0, v0 = next(iter(templates.items()))
            primary_template = (f"{rel}:{k0}", v0)

        if base_candidate and not inferred_base:
            inferred_base = base_candidate

    if other_files:
        report.limitations.append(
            f"{len(other_files)} file(s) of unrecognised type had no content checks beyond magic bytes "
            f"(e.g. {', '.join(other_files[:3])})."
        )
    if gguf_unknown_types:
        report.limitations.append(
            f"One or more GGUF tensors used unknown GGML type ID(s) {sorted(set(gguf_unknown_types))}; "
            "the last tensor's size is unknown, so data appended after it could not be checked."
        )

    _check_cross_quant_template_consistency(report)
    effective_base = base_ref or (inferred_base if auto_base_diff else None)
    _run_template_diff_if_available(
        report,
        primary_template,
        effective_base,
        allow_network=allow_network,
        token=token,
    )

    if run_external:
        ext_cov, ext_findings, ext_errors = run_external_adapters(p)
        report.coverage.update(ext_cov)
        report.findings.extend(ext_findings)
        report.errors.extend(ext_errors)
    else:
        report.coverage["external_scanners"] = "disabled (pass --external to invoke installed third-party tools)"

    return report


def scan_hf_target(
    target: str,
    *,
    base_ref: str | None = None,
    auto_base_diff: bool = True,
    token: str | None = None,
    max_ggufs: int = 8,
) -> AssessmentReport:
    """Inspect a Hugging Face repository or specific GGUF remotely without downloading weights."""
    parsed = parse_hf_target(target)
    if not parsed:
        subj = SubjectInfo(target=target, identity_layer="model_package", artifact_format="invalid_hf_target")
        return AssessmentReport(subject=subj, errors=[f"Could not parse Hugging Face target: {target}"])

    repo_id, requested_rev, specific_file = parsed
    headers = get_hf_headers(token)
    try:
        repo = fetch_hf_repo_metadata(repo_id, revision=requested_rev, token=token)
    except Exception as exc:
        subj = SubjectInfo(
            target=target,
            identity_layer="model_package",
            artifact_format="hf_repo",
            repository=repo_id,
            revision=requested_rev,
        )
        return AssessmentReport(subject=subj, errors=[f"Failed to query Hugging Face API for `{repo_id}`: {exc}"])

    pin_cmd = (
        f"hf download {repo.repo_id} {specific_file} --revision {repo.revision}"
        if specific_file
        else f"hf download {repo.repo_id} --revision {repo.revision}"
    )
    subject = SubjectInfo(
        target=f"hf://{repo.repo_id}@{repo.revision}",
        identity_layer="model_artifact" if specific_file else "model_package",
        artifact_format="gguf" if (specific_file and specific_file.lower().endswith(".gguf")) else "hf_repo",
        repository=repo.repo_id,
        revision=repo.revision,
        metadata={
            "private": repo.private,
            "gated": repo.gated,
            "base_models": repo.base_models,
            "file_count": len(repo.files),
            "pinned_download_cmd": pin_cmd,
        },
    )
    report = AssessmentReport(
        subject=subject,
        coverage={
            "hf_repo_inventory_and_lfs_oids": "executed",
            "gguf_remote_http_range_header_and_eof": "not_applicable",
            "chat_template_agent_takeout": "executed",
            "unicode_trojan_source": "executed",
            "companion_scripts_and_modelfiles": "executed",
            "pickle_serialization_surface": "not_applicable",
            "safetensors_bounds": "not_applicable",
            "upstream_template_diff": "pending",
        },
    )

    files_to_check = [f for f in repo.files if (not specific_file or f.path == specific_file)]
    if specific_file and not files_to_check:
        report.errors.append(f"Requested file `{specific_file}` not found in `{repo.repo_id}@{repo.revision[:10]}`.")
        return report

    primary_template: tuple[str, str] | None = None
    inferred_base: str | None = repo.base_models[0] if repo.base_models else None
    total_ggufs_in_repo = sum(1 for f in files_to_check if f.path.lower().endswith(".gguf"))
    ggufs_scanned = 0
    ggufs_skipped = 0
    total_remote_bytes = 0
    not_remote: list[str] = []
    sniffed: list[str] = []
    unsniffed: list[str] = []

    for rf in files_to_check:
        try:
            if rf.lfs_sha256:
                subject.artifact_hashes[rf.path] = rf.lfs_sha256
            low = rf.path.lower()
            ext = Path(low).suffix

            # 1. Remote HTTP-Range GGUF header + EOF inspection (no full download!)
            if ext == ".gguf":
                if max_ggufs > 0 and ggufs_scanned >= max_ggufs:
                    ggufs_skipped += 1
                    continue
                ggufs_scanned += 1
                report.coverage["gguf_remote_http_range_header_and_eof"] = "executed"
                url = hf_resolve_url(repo.repo_id, repo.revision, rf.path)
                gres, gfindings = scan_remote_gguf(url, rf.path, expected_size=rf.size, headers=headers)
                report.findings.extend(gfindings)
                rec: dict[str, Any] = {
                    "path": rf.path,
                    "format": "gguf",
                    "size_bytes": rf.size,
                    "lfs_sha256": rf.lfs_sha256,
                }
                if isinstance(gres, GGUFInspectResult):
                    rec["gguf"] = gres.to_summary()
                    if gres.bytes_fetched:
                        total_remote_bytes += gres.bytes_fetched
                    if "tokenizer.chat_template" in gres.chat_templates and primary_template is None:
                        primary_template = (f"{rf.path}:tokenizer.chat_template", gres.chat_templates["tokenizer.chat_template"])
                    if not inferred_base:
                        inferred_base = _extract_repo_from_url(
                            str(gres.metadata.get("general.base_model.0.repo_url") or gres.metadata.get("general.source.url") or "")
                        )
                report.artifacts_scanned.append(rec)

            # 2. Unexpected executables in HF repo
            elif ext in BIN_EXTS:
                report.artifacts_scanned.append({"path": rf.path, "format": "binary_executable", "size_bytes": rf.size})
                report.findings.append(
                    Finding(
                        rule_id="PS-BIN-001",
                        category="unexpected_executable_binary",
                        severity="HIGH",
                        confidence="HIGH",
                        title="Executable binary hosted inside Hugging Face model repository",
                        location=rf.path,
                        detail=f"Repository contains OS binary `{rf.path}` ({rf.size or 0:,} bytes).",
                        remediation="Model repositories should not distribute executables; do not download or execute.",
                        mitre_atlas="AML.T0010",
                        owasp_llm="LLM04:2025 Supply Chain",
                    )
                )

            # 3a. SafeTensors: header, offsets, gaps and tail over HTTP Range
            elif ext == ".safetensors" and rf.size:
                rec = {"path": rf.path, "format": "safetensors", "size_bytes": rf.size, "lfs_sha256": rf.lfs_sha256}
                report.artifacts_scanned.append(rec)
                rfile = RemoteRangeFile(hf_resolve_url(repo.repo_id, repo.revision, rf.path), rf.size, headers=headers)
                try:
                    smeta, sfindings = scan_safetensors_file(Path(rf.path), fileobj=rfile, size=rf.size, name=rf.path)
                    rec["safetensors"] = smeta
                    report.findings.extend(sfindings)
                    report.coverage["safetensors_bounds"] = "executed (header, offsets and tail over HTTP Range)"
                except Exception as exc:
                    report.errors.append(f"Could not inspect `{rf.path}` over HTTP Range: {exc}")
                total_remote_bytes += rfile.bytes_fetched

            # 3. Pickle-based files (PyTorch, joblib, NumPy): read only the bytes needed over HTTP Range
            elif ext in PICKLE_EXTS or ext in NUMPY_EXTS:
                rec = {"path": rf.path, "format": "pickle", "size_bytes": rf.size, "lfs_sha256": rf.lfs_sha256}
                report.artifacts_scanned.append(rec)
                if not rf.size:
                    report.errors.append(f"Could not inspect `{rf.path}`: the Hub did not report its size.")
                    continue
                rfile = RemoteRangeFile(hf_resolve_url(repo.repo_id, repo.revision, rf.path), rf.size, headers=headers)
                try:
                    if ext == ".npy":
                        pfindings = _scan_npy_stream(rfile, rf.path, rf.size)
                    elif ext == ".npz":
                        _, pfindings = scan_zip_archive(rf.path, fileobj=rfile, size=rf.size)
                    else:
                        pmeta, pfindings = scan_pickle_file(Path(rf.path), fileobj=rfile, size=rf.size, name=rf.path)
                        if pmeta.get("format") == "binary_data":
                            rec["format"] = "binary_data"
                    report.findings.extend(pfindings)
                    if rec["format"] == "pickle":
                        report.coverage["pickle_serialization_surface"] = "executed (opcode trace over HTTP Range)"
                except Exception as exc:
                    report.errors.append(f"Could not inspect pickle file `{rf.path}` over HTTP Range: {exc}")
                total_remote_bytes += rfile.bytes_fetched

            # 3c. Archives (Keras .keras, zip): central directory, Lambda layers and pickled members over HTTP Range
            elif ext == ".keras" and rf.size:
                report.artifacts_scanned.append({"path": rf.path, "format": "keras", "size_bytes": rf.size})
                rfile = RemoteRangeFile(hf_resolve_url(repo.repo_id, repo.revision, rf.path), rf.size, headers=headers)
                try:
                    _, kfindings = scan_keras_file(Path(rf.path), fileobj=rfile, size=rf.size, name=rf.path)
                    report.findings.extend(kfindings)
                except Exception as exc:
                    report.errors.append(f"Could not inspect Keras archive `{rf.path}` over HTTP Range: {exc}")
                total_remote_bytes += rfile.bytes_fetched
            elif ext == ".zip" and rf.size:
                report.artifacts_scanned.append({"path": rf.path, "format": "zip", "size_bytes": rf.size})
                rfile = RemoteRangeFile(hf_resolve_url(repo.repo_id, repo.revision, rf.path), rf.size, headers=headers)
                try:
                    _, zfindings = scan_zip_archive(rf.path, fileobj=rfile, size=rf.size)
                    report.findings.extend(zfindings)
                except Exception as exc:
                    report.errors.append(f"Could not inspect archive `{rf.path}` over HTTP Range: {exc}")
                total_remote_bytes += rfile.bytes_fetched
            elif ext in (".h5", ".hdf5") and rf.size:
                report.artifacts_scanned.append({"path": rf.path, "format": ext.lstrip("."), "size_bytes": rf.size})
                rfile = RemoteRangeFile(
                    hf_resolve_url(repo.repo_id, repo.revision, rf.path),
                    rf.size,
                    headers=headers,
                    max_bytes=6 * 1024 * 1024,
                )
                try:
                    _, kfindings = scan_keras_file(Path(rf.path), fileobj=rfile, size=rf.size, name=rf.path)
                    report.findings.extend(kfindings)
                    report.coverage["keras_hdf5_prefix"] = "executed (leading 4 MiB over HTTP Range)"
                    if rf.size > 4 * 1024 * 1024:
                        not_remote.append(f"{rf.path} (prefix only)")
                except Exception as exc:
                    report.errors.append(f"Could not inspect HDF5 file `{rf.path}` over HTTP Range: {exc}")
                total_remote_bytes += rfile.bytes_fetched
            elif ext == ".onnx" and rf.size:
                report.artifacts_scanned.append({"path": rf.path, "format": "onnx", "size_bytes": rf.size})
                rfile = RemoteRangeFile(
                    hf_resolve_url(repo.repo_id, repo.revision, rf.path),
                    rf.size,
                    headers=headers,
                    max_bytes=10 * 1024 * 1024,
                )
                try:
                    _, ofindings = scan_onnx_file(Path(rf.path), fileobj=rfile, size=rf.size, name=rf.path)
                    report.findings.extend(ofindings)
                    report.coverage["onnx_external_data_prefix"] = "executed (leading 8 MiB over HTTP Range)"
                    if rf.size > 8 * 1024 * 1024:
                        not_remote.append(f"{rf.path} (prefix only)")
                except Exception as exc:
                    report.errors.append(f"Could not inspect ONNX file `{rf.path}` over HTTP Range: {exc}")
                total_remote_bytes += rfile.bytes_fetched
            elif ext in (".h5", ".hdf5", ".onnx"):
                report.artifacts_scanned.append({"path": rf.path, "format": ext.lstrip("."), "size_bytes": rf.size})
                not_remote.append(rf.path)
            elif (
                low.endswith((".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tbz2", ".tar.xz", ".txz"))
                or ext in (".gz", ".bz2", ".xz", ".zst", ".7z", ".rar")
            ):
                report.artifacts_scanned.append({"path": rf.path, "format": "compressed_archive", "size_bytes": rf.size})
                not_remote.append(rf.path)
                is_unusual = ext in (".7z", ".rar")
                report.findings.append(
                    Finding(
                        rule_id="PS-ARC-001",
                        category="uninspected_compressed_archive",
                        severity="MEDIUM" if is_unusual else "LOW",
                        confidence="HIGH",
                        title=f"Compressed archive ({ext or 'tar'}) was not unpacked or inspected remotely",
                        location=rf.path,
                        detail=(
                            "Remote scans do not decompress archive files; anything inside was not inspected."
                            + (" 7-Zip/RAR containers are uncommon in legitimate Hugging Face model repos." if is_unusual else "")
                        ),
                        remediation="Download into an isolated directory, unpack safely, and scan locally.",
                        owasp_llm="LLM04:2025 Supply Chain",
                    )
                )

            # 4. Small text, Modelfiles, configs, chat templates, companion scripts, other JSON
            elif (
                _is_modelfile(low)
                or Path(low).name in ("config.json", "tokenizer_config.json", "readme.md", "chat_template.jinja", "chat_template.json", "requirements.txt")
                or ext in SCRIPT_EXTS
                or ext in (".jinja", ".jinja2", ".tmpl")
                or ext == ".json" and Path(low).name not in REMOTE_JSON_DATA_FILES and (rf.size or 0) <= 2 * 1024 * 1024
            ):
                try:
                    text = fetch_hf_text_file(repo.repo_id, repo.revision, rf.path, token=token, max_bytes=MAX_TEXT_READ_BYTES)
                except Exception as exc:
                    report.errors.append(f"Could not fetch `{rf.path}`: {exc}")
                    continue
                if text is None:
                    report.errors.append(f"Could not fetch `{rf.path}` (not found at this revision).")
                    continue
                total_remote_bytes += len(text.encode("utf-8"))
                templates, tfindings = _scan_text_companion(text, rf.path, Path(rf.path).name)
                report.findings.extend(tfindings)
                if rf.size is not None and rf.size > MAX_TEXT_READ_BYTES:
                    report.findings.append(_partial_text_finding(rf.path, rf.size))
                report.artifacts_scanned.append({"path": rf.path, "format": "text_or_config", "size_bytes": rf.size})
                if "tokenizer.chat_template" in templates and primary_template is None:
                    primary_template = (f"{rf.path}:tokenizer.chat_template", templates["tokenizer.chat_template"])
                elif templates and primary_template is None:
                    k0, v0 = next(iter(templates.items()))
                    primary_template = (f"{rf.path}:{k0}", v0)

            # 5. Anything else: read the first bytes to catch programs hiding behind innocent names
            elif ext not in REMOTE_KNOWN_DATA_EXTS and Path(low).name not in REMOTE_JSON_DATA_FILES:
                if len(sniffed) >= MAX_REMOTE_SNIFFS or not rf.size:
                    unsniffed.append(rf.path)
                    continue
                sniffed.append(rf.path)
                rfile = RemoteRangeFile(hf_resolve_url(repo.repo_id, repo.revision, rf.path), rf.size, headers=headers, block=64)
                try:
                    head = rfile.read(16)
                except Exception as exc:
                    report.errors.append(f"Could not read the start of `{rf.path}`: {exc}")
                    continue
                total_remote_bytes += rfile.bytes_fetched
                kind = next((label for sig, label in EXEC_MAGIC if head.startswith(sig)), None)
                if head.startswith(b"GGUF"):
                    gres, gfindings = scan_remote_gguf(
                        hf_resolve_url(repo.repo_id, repo.revision, rf.path), rf.path, expected_size=rf.size, headers=headers
                    )
                    report.findings.extend(gfindings)
                    report.artifacts_scanned.append({"path": rf.path, "format": "gguf", "size_bytes": rf.size,
                                                     "gguf": gres.to_summary() if gres else None})
                    if gres and gres.bytes_fetched:
                        total_remote_bytes += gres.bytes_fetched
                elif kind:
                    report.artifacts_scanned.append({"path": rf.path, "format": "disguised", "size_bytes": rf.size})
                    report.findings.append(
                        Finding(
                            rule_id="PS-BIN-002",
                            category="disguised_executable_binary",
                            severity="HIGH",
                            confidence="HIGH",
                            title=f"{kind} hidden under extension `{ext or '(none)'}`",
                            location=rf.path,
                            detail=f"`{rf.path}` starts with {kind} magic bytes despite its name.",
                            evidence=f"head_hex={head[:8].hex()}",
                            remediation="Do not download or run it; quarantine the repository.",
                            mitre_atlas="AML.T0010",
                            owasp_llm="LLM04:2025 Supply Chain",
                        )
                    )
                elif looks_like_pickle_magic(head):
                    pfile = RemoteRangeFile(hf_resolve_url(repo.repo_id, repo.revision, rf.path), rf.size, headers=headers)
                    pmeta, pfindings = scan_pickle_bytes(pfile, rf.path, total_size=rf.size)
                    total_remote_bytes += pfile.bytes_fetched
                    report.artifacts_scanned.append({"path": rf.path, "format": "disguised_pickle", "size_bytes": rf.size, "pickle": pmeta})
                    pure_data = not pfindings and not pmeta.get("imports") and not pmeta.get("broken_stream")
                    report.findings.append(
                        Finding(
                            rule_id="PS-FMT-001",
                            category="extension_mismatch_pickle",
                            severity="LOW" if pure_data else "HIGH",
                            confidence="HIGH",
                            title=(
                                f"Unlabeled Python pickle (pure data only, zero imports) under `{ext or '(none)'}`"
                                if pure_data
                                else f"Python pickle hidden under extension `{ext or '(none)'}`"
                            ),
                            location=rf.path,
                            detail=(
                                f"`{rf.path}` is a Python pickle (e.g. ModelScope `.msc` cache) containing only plain data and zero callable imports."
                                if pure_data
                                else f"`{rf.path}` starts with pickle magic bytes despite its name."
                            ),
                            evidence=f"head_hex={head[:8].hex()}",
                            remediation="Informational if expected metadata; never unpickle untrusted files." if pure_data else "Do not download or unpickle it; quarantine the repository.",
                            mitre_atlas="AML.T0010",
                            owasp_llm="LLM04:2025 Supply Chain",
                        )
                    )
                    report.findings.extend(pfindings)
                else:
                    comp_kind = next((label for sig, label in COMPRESSED_MAGIC if head.startswith(sig)), None)
                    if comp_kind:
                        report.artifacts_scanned.append({"path": rf.path, "format": "compressed_archive", "size_bytes": rf.size})
                        not_remote.append(rf.path)
                        report.findings.append(
                            Finding(
                                rule_id="PS-ARC-001",
                                category="uninspected_compressed_archive",
                                severity="MEDIUM" if comp_kind in ("7-Zip", "RAR") else "LOW",
                                confidence="HIGH",
                                title=f"Compressed archive ({comp_kind}) under `{ext or '(none)'}` was not inspected remotely",
                                location=rf.path,
                                detail=f"`{rf.path}` starts with {comp_kind} compression magic bytes; its contents were not unpacked or checked remotely.",
                                evidence=f"head_hex={head[:8].hex()}",
                                remediation="Download into an isolated directory, unpack safely, and scan locally.",
                                owasp_llm="LLM04:2025 Supply Chain",
                            )
                        )
        except Exception as exc:  # one unreadable or malformed file must not end the whole remote scan
            report.errors.append(f"Could not inspect `{rf.path}`: {type(exc).__name__}: {exc}")

    subject.metadata["remote_bytes_fetched"] = total_remote_bytes
    for warn in repo.warnings:
        report.limitations.insert(0, warn)
    if not_remote:
        report.limitations.insert(
            0,
            f"Some files were not fully inspected remotely (prefix-only or unpacking required: {', '.join(not_remote[:3])}); "
            "download and scan locally.",
        )
    if unsniffed:
        report.limitations.insert(
            0,
            f"{len(unsniffed)} other file(s) were not opened remotely (e.g. {', '.join(unsniffed[:3])}).",
        )
    if ggufs_skipped > 0:
        report.coverage["gguf_remote_http_range_header_and_eof"] = (
            f"executed ({ggufs_scanned}/{total_ggufs_in_repo} GGUFs; pass --all-ggufs or target one file)"
        )
        subject.metadata["ggufs_scanned"] = ggufs_scanned
        subject.metadata["ggufs_total"] = total_ggufs_in_repo
        report.limitations.insert(
            0,
            f"Only {ggufs_scanned} of {total_ggufs_in_repo} GGUF files were inspected ({ggufs_skipped} skipped); "
            f"the verdict covers those files only. Scan the exact file you will download "
            f"(hf://{repo.repo_id}/<file>.gguf) or pass --all-ggufs (or --max-ggufs {total_ggufs_in_repo}).",
        )
        report.coverage["gguf_files_inspected"] = f"{ggufs_scanned} of {total_ggufs_in_repo}"
    if not specific_file and (ggufs_skipped > 0 or not_remote or unsniffed):
        subject.metadata.pop("pinned_download_cmd", None)
        subject.metadata["partial_remote_scope"] = True

    _check_cross_quant_template_consistency(report)
    effective_base = base_ref or (inferred_base if auto_base_diff else None)
    # Avoid self-diff when scanning an original base repo directly
    if effective_base and effective_base.lower() == repo.repo_id.lower() and not base_ref:
        effective_base = None
    _run_template_diff_if_available(
        report,
        primary_template,
        effective_base,
        allow_network=True,
        token=token,
    )
    return report


def scan_target(
    target: str,
    *,
    base_ref: str | None = None,
    auto_base_diff: bool = True,
    allow_network: bool = True,
    hash_weights: bool = False,
    run_external: bool = False,
    token: str | None = None,
    max_ggufs: int = 8,
) -> AssessmentReport:
    """Auto-detect local path vs Hugging Face target and run full static security assessment."""
    local_candidate = Path(target)
    if local_candidate.exists():
        return scan_local_target(
            local_candidate,
            base_ref=base_ref,
            auto_base_diff=auto_base_diff,
            allow_network=allow_network,
            hash_weights=hash_weights,
            run_external=run_external,
            token=token,
        )

    if parse_hf_target(target):
        if not allow_network:
            subj = SubjectInfo(target=target, identity_layer="model_package", artifact_format="hf_repo")
            return AssessmentReport(
                subject=subj,
                errors=["Remote Hugging Face scan requested, but --no-network was set."],
            )
        report = scan_hf_target(
            target,
            base_ref=base_ref,
            auto_base_diff=auto_base_diff,
            token=token,
            max_ggufs=max_ggufs,
        )
        if not target.lower().startswith(("hf://", "https://", "http://")):
            report.limitations.insert(
                0,
                f"`{target}` is not a local path, so it was scanned as the Hugging Face repo hf://{target}. "
                "If you meant a local folder, check the path.",
            )
        return report

    return scan_local_target(
        local_candidate,
        base_ref=base_ref,
        auto_base_diff=auto_base_diff,
        allow_network=allow_network,
        hash_weights=hash_weights,
        run_external=run_external,
        token=token,
    )
