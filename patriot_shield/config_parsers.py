"""Static inspectors for Modelfiles, Hugging Face JSON configs, MCP tool schemas, and packaging manifests."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

from .jinja_analyzer import scan_jinja_template_structural
from .rules import check_hidden_unicode, MCP_TOOL_RULES, run_pattern_rules, TEMPLATE_RULES
from .schema import Finding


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


def scan_mcp_json(text: str, location: str) -> tuple[dict[str, Any], list[Finding]]:
    """Inspect MCP server config / tool schema / agent plugin JSON for MCPTox poisoning & unsafe launchers."""
    findings: list[Finding] = []
    meta: dict[str, Any] = {"format": "mcp_or_tool_json"}
    findings.extend(run_pattern_rules(text, location, MCP_TOOL_RULES))
    findings.extend(run_pattern_rules(text, location, TEMPLATE_RULES))
    findings.extend(check_hidden_unicode(text, location))
    return meta, findings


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
