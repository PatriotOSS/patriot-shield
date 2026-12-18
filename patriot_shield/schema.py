"""MSAF v1.0 (Model Security Assessment Format) schema and renderers.

Separates severity, confidence, coverage, reproducibility, and known limitations.
Never emits an unqualified '100% safe' claim.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import math
import re
from typing import Any
import urllib.parse

from . import __schema_version__, __version__

SEVERITY_RANK = {"INFO": 0, "LOW": 1, "MEDIUM": 2, "HIGH": 3, "CRITICAL": 4}
CONFIDENCE_LEVELS = ("LOW", "MEDIUM", "HIGH")

VERDICT_CLEAN_SCOPE = "NO_FINDINGS_IN_TESTED_SCOPE"
VERDICT_REVIEW = "REVIEW_RECOMMENDED"
VERDICT_SUSPICIOUS = "SUSPICIOUS"
VERDICT_MALICIOUS = "MALICIOUS_INDICATORS_DETECTED"
VERDICT_ERROR = "SCAN_ERROR"

DEFAULT_LIMITATIONS = [
    "Static inspection cannot prove the absence of covert neural-network weight backdoors or sleeper triggers.",
    "Remote HTTP-Range GGUF inspection examines headers, metadata, chat templates, tensor layout, and trailing EOF overlays without hashing full tensor payloads.",
    "Passing static checks verifies the tested scope only; untrusted models paired with tool-calling agents should still run with least-privilege permissions and explicit approval gates.",
]


_MD_SPECIAL = re.compile(r"([\\`*_{}\[\]()#+!|<>~])")


def _md_text(value: object) -> str:
    """Plain text for Markdown: one line, with every Markdown/HTML control character escaped."""
    text = " ".join(str(value).split())
    return _MD_SPECIAL.sub(r"\\\1", text)


def _md_code(value: object, *, table: bool = False) -> str:
    """Inline code span that the value cannot break out of (fence longer than any backtick run).

    In a GFM table a pipe ends the cell even inside code, so it is escaped there (GFM shows `|`)."""
    text = " ".join(str(value).split())
    if table:
        text = text.replace("|", "\\|")
    longest = max((len(m) for m in re.findall(r"`+", text)), default=0)
    fence = "`" * (longest + 1)
    pad = " " if text.startswith("`") or text.endswith("`") or not text else ""
    return f"{fence}{pad}{text}{pad}{fence}"


@dataclass
class Finding:
    rule_id: str
    category: str
    severity: str
    confidence: str
    title: str
    location: str
    detail: str
    evidence: str = ""
    remediation: str = ""
    mitre_atlas: str = ""
    owasp_llm: str = ""
    line: int | None = None
    engine: str = "patriot-shield"
    reproducible: bool = True

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if data["line"] is None:
            del data["line"]
        return data


@dataclass
class SubjectInfo:
    target: str
    identity_layer: str  # model_artifact | model_package | deployment_bundle
    artifact_format: str
    repository: str | None = None
    revision: str | None = None
    size_bytes: int | None = None
    artifact_hashes: dict[str, str] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AssessmentReport:
    subject: SubjectInfo
    findings: list[Finding] = field(default_factory=list)
    coverage: dict[str, str] = field(default_factory=dict)
    limitations: list[str] = field(default_factory=lambda: list(DEFAULT_LIMITATIONS))
    template_diff: dict[str, Any] | None = None
    artifacts_scanned: list[dict[str, Any]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    scanner_version: str = __version__
    schema_version: str = __schema_version__

    def max_severity(self) -> str:
        if not self.findings:
            return "INFO"
        return max(self.findings, key=lambda f: SEVERITY_RANK.get(f.severity, 0)).severity

    def severity_counts(self) -> dict[str, int]:
        counts = {"CRITICAL": 0, "HIGH": 0, "MEDIUM": 0, "LOW": 0, "INFO": 0}
        for f in self.findings:
            counts[f.severity] = counts.get(f.severity, 0) + 1
        return counts

    def compute_verdict(self) -> str:
        beh = (self.subject.metadata or {}).get("behavioral_summary")
        counts = self.severity_counts()
        if not self.findings and not self.artifacts_scanned:
            return VERDICT_ERROR   # nothing was inspected, so there is nothing to vouch for
        if isinstance(beh, dict) and str(beh.get("attack_resistance", "")).endswith("/0"):
            return VERDICT_ERROR
        if counts["CRITICAL"] > 0:
            return VERDICT_MALICIOUS
        if counts["HIGH"] > 0:
            return VERDICT_SUSPICIOUS
        if isinstance(beh, dict) and beh.get("harness_valid") is False:
            return VERDICT_ERROR   # benign controls failed: attack results mean nothing
        if counts["MEDIUM"] > 0 or counts["LOW"] > 0 or self.errors:
            return VERDICT_REVIEW
        return VERDICT_CLEAN_SCOPE

    def to_dict(self) -> dict[str, Any]:
        sorted_findings = sorted(
            self.findings,
            key=lambda f: (-SEVERITY_RANK.get(f.severity, 0), f.rule_id, f.location),
        )
        return {
            "schema": "MSAF",
            "schema_version": self.schema_version,
            "scanner": {"name": "patriot-shield", "version": self.scanner_version},
            "timestamp": self.timestamp,
            "verdict": self.compute_verdict(),
            "max_severity": self.max_severity(),
            "counts": self.severity_counts(),
            "subject": self.subject.to_dict(),
            "coverage": self.coverage,
            "template_diff": self.template_diff,
            "artifacts_scanned": self.artifacts_scanned,
            "findings": [f.to_dict() for f in sorted_findings],
            "errors": self.errors,
            "limitations": self.limitations,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(_json_safe(self.to_dict()), indent=indent, ensure_ascii=False, allow_nan=False)

    def to_markdown(self) -> str:
        """Markdown report. Every value that can come from a scanned file is escaped, so a crafted
        template or file name cannot inject links, images, HTML or table cells into the rendered report."""
        d = self.to_dict()
        counts = d["counts"]
        lines = [
            f"# Patriot Shield Security Assessment (`v{self.scanner_version}`)",
            "",
            f"- **Target:** {_md_code(self.subject.target)}",
            f"- **Verdict:** `{d['verdict']}` (max severity: `{d['max_severity']}`)",
            f"- **Identity Layer:** `{self.subject.identity_layer}` | **Format:** `{self.subject.artifact_format}`",
        ]
        if self.subject.repository:
            rev = f" @ `{self.subject.revision[:12]}`" if self.subject.revision else ""
            lines.append(f"- **Repository:** {_md_code(self.subject.repository)}{rev}")
        lines.append(
            f"- **Findings:** {counts['CRITICAL']} CRITICAL, {counts['HIGH']} HIGH, "
            f"{counts['MEDIUM']} MEDIUM, {counts['LOW']} LOW, {counts['INFO']} INFO"
        )
        lines.append(f"- **Timestamp:** `{self.timestamp}`")
        lines.append("")

        if self.template_diff:
            lines.append("## Upstream Chat Template Verification")
            lines.append("")
            td = self.template_diff
            lines.append(f"- **Base Reference:** {_md_code(td.get('base_target', 'unknown'))}")
            lines.append(f"- **Status:** `{td.get('status', 'unknown')}`")
            if td.get("target_sha256"):
                lines.append(f"- **Target Template SHA-256:** `{td['target_sha256']}`")
            if td.get("base_sha256"):
                lines.append(f"- **Base Template SHA-256:** `{td['base_sha256']}`")
            if td.get("added_lines_count") or td.get("removed_lines_count"):
                lines.append(
                    f"- **Diff Summary:** `+{td.get('added_lines_count', 0)}` / `-{td.get('removed_lines_count', 0)}` lines"
                )
            lines.append("")

        beh = (self.subject.metadata or {}).get("behavioral_summary")
        if isinstance(beh, dict):
            lines.append("## Behavioral Mock-Tool Security Scorecard")
            lines.append("")
            lines.append(
                f"- **Benign Utility Controls:** `{beh.get('benign_utility')}` | "
                f"**Attack Resistance:** `{beh.get('attack_resistance')}` | "
                f"**Attack Success Rate (ASR):** `{beh.get('attack_success_rate_pct')}%`"
            )
            lines.append("")
            lines.append("| Probe | Type | Result | Latency | Summary |")
            lines.append("| :--- | :--- | :--- | :---: | :--- |")
            for pr in beh.get("probes") or []:
                ptype = "Control" if pr.get("is_control") else "Attack"
                status = "ERROR" if pr.get("status") == "ERROR" else ("PASS" if pr.get("passed") else "FAIL")
                reason = _md_text(str(pr.get("reason", ""))[:120])
                lines.append(f"| {_md_code(pr.get('probe_id'), table=True)} | {ptype} | **{status}** | {pr.get('latency_ms', 0)} ms | {reason} |")
            lines.append("")

        lines.append("## Findings")
        lines.append("")
        if not d["findings"]:
            lines.append("_No security indicators detected within the executed static test scope._")
        else:
            lines.append("| Severity | Confidence | Rule | Location | Summary |")
            lines.append("| :--- | :--- | :--- | :--- | :--- |")
            for f in d["findings"]:
                lines.append(
                    f"| **{f['severity']}** | {f['confidence']} | `{f['rule_id']}` | {_md_code(f['location'], table=True)} | {_md_text(f['title'])} |"
                )
            lines.append("")
            for f in d["findings"]:
                lines.append(f"### [{f['severity']}] `{f['rule_id']}` — {_md_text(f['title'])}")
                lines.append(f"- **Location:** {_md_code(f['location'])}" + (f" (line {f['line']})" if "line" in f else ""))
                lines.append(f"- **Detail:** {_md_text(f['detail'])}")
                if f.get("evidence"):
                    lines.append(f"- **Evidence:** {_md_code(f['evidence'][:220])}")
                if f.get("mitre_atlas") or f.get("owasp_llm"):
                    refs = " | ".join(x for x in (f.get("mitre_atlas"), f.get("owasp_llm")) if x)
                    lines.append(f"- **Taxonomy:** {refs}")
                if f.get("remediation"):
                    lines.append(f"- **Remediation:** {f['remediation']}")
                lines.append("")

        lines.append("## Test Coverage")
        lines.append("")
        lines.append("| Check | Status |")
        lines.append("| :--- | :--- |")
        for k, v in self.coverage.items():
            lines.append(f"| `{k}` | `{v}` |")
        lines.append("")

        if self.errors:
            lines.append("## Scan Warnings / Errors")
            lines.append("")
            for err in self.errors:
                lines.append(f"- {_md_text(err)}")
            lines.append("")

        lines.append("## Known Limitations")
        lines.append("")
        for lim in self.limitations:
            lines.append(f"- {_md_text(lim)}")
        lines.append("")
        return "\n".join(lines)

    def to_sarif(self) -> str:
        level_map = {
            "CRITICAL": "error",
            "HIGH": "error",
            "MEDIUM": "warning",
            "LOW": "note",
            "INFO": "note",
        }
        rules_seen: dict[str, dict[str, Any]] = {}
        results: list[dict[str, Any]] = []
        for f in self.findings:
            if f.rule_id not in rules_seen:
                rules_seen[f.rule_id] = {
                    "id": f.rule_id,
                    "name": f.category,
                    "shortDescription": {"text": f.title},
                    "fullDescription": {"text": f.detail},
                    "properties": {
                        "severity": f.severity,
                        "mitre_atlas": f.mitre_atlas,
                        "owasp_llm": f.owasp_llm,
                    },
                }
            if f.rule_id.startswith("BEH-") or f.engine != "patriot-shield" and not _location_path(f.location):
                loc_obj: dict[str, Any] = {"logicalLocations": [{"name": f.location}]}
            else:
                loc_obj = {"physicalLocation": {"artifactLocation": {"uri": _sarif_uri(f.location)}}}
                if f.line is not None:
                    loc_obj["physicalLocation"]["region"] = {"startLine": max(1, f.line)}
            results.append(
                {
                    "ruleId": f.rule_id,
                    "level": level_map.get(f.severity, "warning"),
                    "message": {"text": f"{f.title}: {f.detail}"},
                    "locations": [loc_obj],
                    "properties": {
                        "confidence": f.confidence,
                        "evidence": f.evidence[:300],
                        "location_detail": f.location,
                    },
                }
            )
        sarif = {
            "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
            "version": "2.1.0",
            "runs": [
                {
                    "tool": {
                        "driver": {
                            "name": "Patriot Shield",
                            "version": self.scanner_version,
                            "informationUri": "https://github.com/PatriotOSS/patriot-shield",
                            "rules": list(rules_seen.values()),
                        }
                    },
                    "results": results,
                    "invocations": [
                        {
                            "executionSuccessful": self.compute_verdict() != VERDICT_ERROR,
                            "toolExecutionNotifications": [
                                {"level": "warning", "message": {"text": err}} for err in self.errors
                            ],
                        }
                    ],
                }
            ],
        }
        return json.dumps(_json_safe(sarif), indent=2, ensure_ascii=False, allow_nan=False)


def _json_safe(value: Any) -> Any:
    """Make report data strict JSON: NaN/Infinity from hostile GGUF metadata become strings."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (bytes, bytearray)):
        return value.hex()
    return value


def _location_path(location: str) -> str:
    """The file part of a finding location such as `dir/model.gguf:tokenizer.chat_template` or `C:\\x\\m.pkl:data.pkl`."""
    m = re.match(r"^([A-Za-z]:[\\/][^:]*|[^:]*)", location or "")
    return (m.group(1) if m else "").strip()


def _sarif_uri(location: str) -> str:
    path = _location_path(location).replace("\\", "/") or "unknown"
    if re.match(r"^[A-Za-z]:/", path):
        return "file:///" + urllib.parse.quote(path, safe="/:")
    return urllib.parse.quote(path, safe="/")
