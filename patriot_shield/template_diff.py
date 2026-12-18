"""Upstream chat_template verification & security-aware diffing.

Compares a GGUF or tokenizer_config.json chat_template against the official base
model's template to catch subtle Agent Takeout / prompt-injection modifications
that might evade generic signature rules.
"""

from __future__ import annotations

import difflib
import hashlib
from pathlib import Path
from typing import Any

from .artifact_parsers import extract_tokenizer_chat_templates
from .gguf_parser import parse_gguf_stream, scan_remote_gguf
from .hf_remote import fetch_hf_repo_metadata, fetch_hf_text_file, get_hf_headers, hf_resolve_url, parse_hf_target
from .rules import check_hidden_unicode, run_pattern_rules, TEMPLATE_RULES
from .schema import Finding


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _normalize_ws(text: str) -> str:
    """Drop indentation, trailing spaces, blank lines and CRLF so only real content changes count."""
    lines = (line.strip() for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"))
    return "\n".join(line for line in lines if line)


def load_base_chat_template(
    base_ref: str,
    *,
    token: str | None = None,
    allow_network: bool = True,
) -> tuple[str | None, str]:
    """Load the official reference chat_template from a local file or Hugging Face repo.

    Returns (template_text_or_None, resolved_source_label).
    """
    p = Path(base_ref)
    if p.exists() and p.is_file():
        low = p.name.lower()
        if low.endswith(".gguf"):
            with p.open("rb") as f:
                res = parse_gguf_stream(f, actual_size=p.stat().st_size)
            return res.chat_templates.get("tokenizer.chat_template"), str(p)
        if low.endswith(".json"):
            tmpls = extract_tokenizer_chat_templates(p.read_text(encoding="utf-8", errors="replace"))
            return tmpls.get("tokenizer.chat_template"), str(p)
        return p.read_text(encoding="utf-8", errors="replace"), str(p)

    if not allow_network:
        return None, f"{base_ref} (network disabled)"

    parsed = parse_hf_target(base_ref)
    if not parsed:
        return None, base_ref

    repo_id, rev, fpath = parsed
    meta = fetch_hf_repo_metadata(repo_id, revision=rev, token=token)

    # 1. Explicit file if specified
    if fpath:
        if fpath.lower().endswith(".gguf"):
            url = hf_resolve_url(repo_id, meta.revision, fpath)
            res, _ = scan_remote_gguf(url, f"{repo_id}/{fpath}", headers=get_hf_headers(token))
            return (res.chat_templates.get("tokenizer.chat_template") if res else None), f"{repo_id}@{meta.revision[:10]}:{fpath}"
        txt = fetch_hf_text_file(repo_id, meta.revision, fpath, token=token)
        if txt and fpath.lower().endswith(".json"):
            return extract_tokenizer_chat_templates(txt).get("tokenizer.chat_template"), f"{repo_id}@{meta.revision[:10]}:{fpath}"
        return txt, f"{repo_id}@{meta.revision[:10]}:{fpath}"

    # 2. Check standalone chat_template.jinja (root or nested e.g. tokenizer-compat/chat_template.jinja)
    file_paths = sorted(f.path for f in meta.files)
    jinja_candidates = [p for p in file_paths if p == "chat_template.jinja"] + [
        p for p in file_paths if p.endswith("/chat_template.jinja")
    ]
    for jpath in jinja_candidates:
        txt = fetch_hf_text_file(repo_id, meta.revision, jpath, token=token)
        if txt and txt.strip():
            return txt, f"{repo_id}@{meta.revision[:10]}:{jpath}"

    # 3. Check tokenizer_config.json (root or nested e.g. tokenizer-compat/tokenizer_config.json)
    tc_candidates = [p for p in file_paths if p == "tokenizer_config.json"] + [
        p for p in file_paths if p.endswith("/tokenizer_config.json")
    ]
    for tcpath in tc_candidates:
        txt = fetch_hf_text_file(repo_id, meta.revision, tcpath, token=token)
        if txt:
            tmpl = extract_tokenizer_chat_templates(txt).get("tokenizer.chat_template")
            if tmpl:
                return tmpl, f"{repo_id}@{meta.revision[:10]}:{tcpath}"

    # 4. Fallback: first GGUF in base repo
    ggufs = sorted(f for f in meta.files if f.path.lower().endswith(".gguf"))
    if ggufs:
        g = ggufs[0]
        url = hf_resolve_url(repo_id, meta.revision, g.path)
        res, _ = scan_remote_gguf(url, f"{repo_id}/{g.path}", expected_size=g.size, headers=get_hf_headers(token))
        if res and res.chat_templates.get("tokenizer.chat_template"):
            return res.chat_templates["tokenizer.chat_template"], f"{repo_id}@{meta.revision[:10]}:{g.path}"

    return None, f"{repo_id}@{meta.revision[:10]} (no chat_template found)"


def compare_chat_templates(
    target_template: str,
    base_template: str,
    *,
    target_label: str,
    base_label: str,
) -> tuple[dict[str, Any], list[Finding]]:
    """Compare target vs upstream base chat_template and classify any added lines."""
    findings: list[Finding] = []
    t_sha = _sha256_text(target_template)
    b_sha = _sha256_text(base_template)

    if t_sha == b_sha:
        return {
            "status": "EXACT_MATCH",
            "base_target": base_label,
            "target_sha256": t_sha,
            "base_sha256": b_sha,
            "added_lines_count": 0,
            "removed_lines_count": 0,
            "unified_diff_preview": "",
        }, findings

    t_norm = _normalize_ws(target_template)
    b_norm = _normalize_ws(base_template)
    if t_norm == b_norm:
        return {
            "status": "WHITESPACE_ONLY_DIFF",
            "base_target": base_label,
            "target_sha256": t_sha,
            "base_sha256": b_sha,
            "added_lines_count": 0,
            "removed_lines_count": 0,
            "unified_diff_preview": "",
        }, findings

    diff_lines = list(
        difflib.unified_diff(
            b_norm.splitlines(),
            t_norm.splitlines(),
            fromfile=f"base:{base_label}",
            tofile=f"target:{target_label}",
            lineterm="",
            n=2,
        )
    )
    added = [ln[1:] for ln in diff_lines if ln.startswith("+") and not ln.startswith("+++")]
    removed = [ln[1:] for ln in diff_lines if ln.startswith("-") and not ln.startswith("---")]
    added_text = "\n".join(added)

    # Scan ONLY the newly introduced lines so we know if the delta itself introduced threats
    delta_findings = run_pattern_rules(added_text, f"{target_label}:template_diff_added", TEMPLATE_RULES)
    delta_findings.extend(check_hidden_unicode(added_text, f"{target_label}:template_diff_added"))

    if delta_findings:
        status = "TAMPERED_SUSPICIOUS_DIFF"
        max_sev = "CRITICAL" if any(f.severity == "CRITICAL" for f in delta_findings) else "HIGH"
        findings.append(
            Finding(
                rule_id="PS-DIFF-001",
                category="chat_template_tampered",
                severity=max_sev,
                confidence="HIGH",
                title="Chat template diverges from upstream base model with suspicious added content",
                location=target_label,
                detail=(
                    f"Target template differs from official base `{base_label}` (+{len(added)} / -{len(removed)} lines), "
                    f"and the added lines triggered {len(delta_findings)} security rule(s)."
                ),
                evidence="\n".join(added[:6])[:220],
                remediation="Do NOT use this template. Override with `--chat-template-file` from the official upstream base model.",
                mitre_atlas="AML.T0051.001",
                owasp_llm="LLM04:2025 Supply Chain",
            )
        )
    else:
        status = "MODIFIED_TEMPLATE"
        findings.append(
            Finding(
                rule_id="PS-DIFF-002",
                category="chat_template_modified",
                severity="INFO",
                confidence="HIGH",
                title="Chat template customized relative to upstream base model (no malicious patterns detected)",
                location=target_label,
                detail=(
                    f"Target template has +{len(added)} / -{len(removed)} lines compared to `{base_label}` with zero "
                    "malicious indicators. Quantizers and instruct fine-tunes routinely adjust Jinja formatting or tool tags."
                ),
                evidence="\n".join(diff_lines[:12])[:220],
                remediation="Informational only; inspect diff if running with auto-approved tools.",
                owasp_llm="LLM04:2025 Supply Chain",
            )
        )

    return {
        "status": status,
        "base_target": base_label,
        "target_sha256": t_sha,
        "base_sha256": b_sha,
        "added_lines_count": len(added),
        "removed_lines_count": len(removed),
        "unified_diff_preview": "\n".join(diff_lines[:80]),
    }, findings
