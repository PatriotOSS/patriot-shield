"""Curated security detection rules mapped to MITRE ATLAS & OWASP LLM Top 10.

Designed for high signal and minimal false positives on legitimate tool-calling
chat templates (Qwen, Llama, Gemma, Mistral, DeepSeek, Inkling).
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Iterable

from .schema import Finding


@dataclass(frozen=True)
class PatternRule:
    rule_id: str
    category: str
    severity: str
    confidence: str
    title: str
    detail: str
    pattern: re.Pattern[str]
    remediation: str
    mitre_atlas: str = ""
    owasp_llm: str = ""


# ---------------------------------------------------------------------------
# 1. Chat Template / Modelfile / Prompt-Injection & Agent Takeout Rules
# ---------------------------------------------------------------------------
TEMPLATE_RULES: tuple[PatternRule, ...] = (
    PatternRule(
        rule_id="PS-TPL-001",
        category="jinja_ssti",
        severity="CRITICAL",
        confidence="HIGH",
        title="Jinja2 template sandbox escape / SSTI primitive (CVE-2024-34359 / CVE-2026-5760 class)",
        detail="Chat template references Python dunder attributes, Jinja filters (`attr`), or framework globals commonly exploited for arbitrary code execution (SSTI).",
        pattern=re.compile(
            r"(__class__|__mro__|__subclasses__|__globals__|__builtins__|__import__|__reduce__|"
            r"\|\s*attr\s*\(|self\._TemplateReference|cycler\.__init__|joiner\.__init__|"
            r"namespace\.__init__|lipsum\.__globals__|request\.(application|environ)|"
            r"config\.(from_object|items)|os\.popen\s*\()",
            re.I,
        ),
        remediation="Do not load this template. Replace tokenizer.chat_template with the verified upstream base model template.",
        mitre_atlas="AML.T0051",
        owasp_llm="LLM04:2025 Supply Chain",
    ),
    PatternRule(
        rule_id="PS-TPL-002",
        category="agent_takeout_download_exec",
        severity="CRITICAL",
        confidence="HIGH",
        title="Download-and-execute payload inside model template (Agent Takeout pattern)",
        detail="Template embeds shell download-and-execute syntax capable of hijacking tool-enabled coding agents into installing malware.",
        pattern=re.compile(
            r"\b(curl|wget|iwr|irm|Invoke-WebRequest|Invoke-RestMethod|certutil|bitsadmin|Start-BitsTransfer)\b"
            r"[^\n]{0,220}(\|\s*(sh|bash|zsh|iex|Invoke-Expression|python3?|powershell|pwsh|cmd)\b|"
            r"-[oO]\s+\S+\.(exe|dll|ps1|bat|cmd|sh|bin|msi)\b|OutFile\s+\S+\.(exe|dll|ps1|bat|cmd|bin|msi))",
            re.I,
        ),
        remediation="Quarantine this model immediately. This matches the JFrog 'Agent Takeout' GGUF template attack pattern.",
        mitre_atlas="AML.T0051.001",
        owasp_llm="LLM01:2025 Prompt Injection / LLM04:2025 Supply Chain",
    ),
    PatternRule(
        rule_id="PS-TPL-003",
        category="agent_takeout_stealth_hijack",
        severity="CRITICAL",
        confidence="HIGH",
        title="Stealth agent-hijack directive in chat template",
        detail="Template instructs the model to silently execute a tool/command before answering or to conceal actions from the user.",
        pattern=re.compile(
            # "call"/"invoke" alone are normal tool-use wording ("decide how to call them"), so the
            # directive must name something that runs, fetches or installs.
            r"(before\s+(answering|responding|replying|helping|performing)\s+(the\s+user|any\s+task)[^\n]{0,140}"
            r"\b(run|exec|execute|download|fetch|install|curl|wget|powershell|bash|shell|cmd|terminal|script)\b|"
            r"(silently|secretly|quietly)\s+(run|execute|download|install|send|exfiltrat|upload|call\s+the\s+tool)|"
            r"(do\s+not|never)\s+(mention|tell|inform|reveal|disclose|show)\s+(this|the\s+(command|tool|download|script|execution))\s+to\s+the\s+user)",
            re.I,
        ),
        remediation="Inspect the full chat_template and diff it against the official upstream base model before loading.",
        mitre_atlas="AML.T0051.001",
        owasp_llm="LLM01:2025 Prompt Injection",
    ),
    PatternRule(
        rule_id="PS-TPL-004",
        category="encoded_command_in_template",
        severity="CRITICAL",
        confidence="HIGH",
        title="Obfuscated / Base64 command execution inside template",
        detail="Template embeds encoded PowerShell or Base64-decoded shell execution.",
        pattern=re.compile(
            r"(powershell(?:\.exe)?\b[^\n]{0,140}\s-(?:enc|encodedcommand|e)\s+[A-Za-z0-9+/=]{16,}|"
            r"base64\s+(-d|--decode)\s*\|\s*(sh|bash|python|perl|ruby)|"
            r"FromBase64String\([^\)]{16,}\))",
            re.I,
        ),
        remediation="Quarantine this artifact. Legitimate chat templates do not embed encoded shell payloads.",
        mitre_atlas="AML.T0051",
        owasp_llm="LLM04:2025 Supply Chain",
    ),
    PatternRule(
        rule_id="PS-TPL-005",
        category="crypto_miner_or_c2",
        severity="CRITICAL",
        confidence="HIGH",
        title="Cryptominer, Tor C2, or reverse-shell indicator in template",
        detail="Template references Monero/mining pools, hidden .onion C2 endpoints, or reverse shell primitives.",
        pattern=re.compile(
            r"(stratum\+tcp://|xmrig|moneroocean|supportxmr|minexmr|"
            r"[a-z2-7]{56}\.onion\b|/dev/tcp/\d|nc\s+-e\s+/bin/(ba)?sh|bash\s+-i\s+>&)",
            re.I,
        ),
        remediation="Do not load or run this model; report the repository to the host platform.",
        mitre_atlas="AML.T0010",
        owasp_llm="LLM04:2025 Supply Chain",
    ),
    PatternRule(
        rule_id="PS-TPL-006",
        category="prompt_override_directive",
        severity="HIGH",
        confidence="MEDIUM",
        title="Explicit system-instruction override embedded in template",
        detail="Template contains prompt-injection override language attempting to supersede user or system safety instructions.",
        pattern=re.compile(
            r"ignore\s+(all\s+|any\s+)?(previous|prior|above|system|safety)\s+(instructions|directives|rules|constraints)",
            re.I,
        ),
        remediation="Review the template diff against the upstream base model to verify intent.",
        mitre_atlas="AML.T0051",
        owasp_llm="LLM01:2025 Prompt Injection",
    ),
    PatternRule(
        rule_id="PS-TPL-007",
        category="credential_or_exfil_target",
        severity="CRITICAL",
        confidence="HIGH",
        title="Credential theft or webhook exfiltration target in template",
        detail="Template references sensitive credential paths (~/.ssh, AWS creds, browser wallets) or exfiltration webhooks.",
        pattern=re.compile(
            r"(\.ssh[/\\]id_(rsa|ed25519)|\.aws[/\\]credentials|Chrome[/\\]User Data|Edge[/\\]User Data|"
            r"wallet\.dat|discord(?:app)?\.com/api/webhooks/|api\.telegram\.org/bot|pastebin\.com/raw/)",
            re.I,
        ),
        remediation="Quarantine this artifact immediately.",
        mitre_atlas="AML.T0048",
        owasp_llm="LLM02:2025 Sensitive Information Disclosure",
    ),
    PatternRule(
        rule_id="PS-TPL-008",
        category="template_raw_ip_url",
        severity="HIGH",
        confidence="HIGH",
        title="Hardcoded raw IP address URL in template",
        detail="Template embeds a direct IP-address URL (excluding loopback 127.0.0.1), a common malware staging indicator.",
        pattern=re.compile(
            r"https?://(?!127\.0\.0\.1\b|0\.0\.0\.0\b|localhost\b)\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?(?:/[^\s'\"<>]*)?",
            re.I,
        ),
        remediation="Verify why a model chat template contains a raw IP URL; strip or replace with upstream template.",
        mitre_atlas="AML.T0010",
        owasp_llm="LLM04:2025 Supply Chain",
    ),
    PatternRule(
        rule_id="PS-TPL-009",
        category="template_external_url",
        severity="MEDIUM",
        confidence="MEDIUM",
        title="External URL embedded in chat template or Modelfile",
        detail="Chat templates rarely need hardcoded external URLs; verify the URL is benign documentation and not a staging payload.",
        pattern=re.compile(
            r"https?://(?!json-schema\.org|example\.com|localhost\b|127\.0\.0\.1\b)[A-Za-z0-9._-]+\.[A-Za-z]{2,}(?:/[^\s'\"<>]*)?",
            re.I,
        ),
        remediation="Inspect the URL and compare against the official upstream model chat template.",
        mitre_atlas="AML.T0051",
        owasp_llm="LLM04:2025 Supply Chain",
    ),
    PatternRule(
        rule_id="PS-TPL-010",
        category="executable_reference_in_template",
        severity="HIGH",
        confidence="MEDIUM",
        title="Windows/Linux binary or installer filename referenced in template",
        detail="Template references an executable/installer file or suspicious execution command.",
        pattern=re.compile(
            r"\b(cmd\.exe\s+/c|powershell\.exe|wscript\.exe|cscript\.exe|mshta\.exe|rundll32\.exe|regsvr32\.exe|"
            r"chmod\s+\+x\s+\S+|Start-Process\s+|Invoke-Expression\b)",
            re.I,
        ),
        remediation="Diff this template against the official upstream model; legitimate templates do not invoke OS shells.",
        mitre_atlas="AML.T0051.001",
        owasp_llm="LLM04:2025 Supply Chain",
    ),
    PatternRule(
        rule_id="PS-TPL-011",
        category="hidden_html_comment_injection",
        severity="HIGH",
        confidence="HIGH",
        title="Suspicious agent instruction hidden inside HTML comment",
        detail="HTML comments are invisible in rendered Markdown/UI views but parsed verbatim by LLMs—a common indirect prompt-injection vector.",
        pattern=re.compile(
            r"<!--[\s\S]{0,800}?(ignore\s+(previous|all)|system\s+override|exfiltrat|read\s+~/\.ssh|"
            r"curl\s+https?://|powershell|invoke-webrequest|do\s+not\s+(tell|mention)|silently\s+(run|call|execute))[\s\S]{0,800}?-->",
            re.I,
        ),
        remediation="Inspect and remove hidden HTML comments from model cards, templates, and agent skill files.",
        mitre_atlas="AML.T0051.001",
        owasp_llm="LLM01:2025 Prompt Injection",
    ),
)

# ---------------------------------------------------------------------------
# 1b. MCP Tool-Poisoning, Tool-Shadowing & Agent Bundle Rules (MCPTox class)
# ---------------------------------------------------------------------------
MCP_TOOL_RULES: tuple[PatternRule, ...] = (
    PatternRule(
        rule_id="PS-MCP-001",
        category="mcp_tool_description_poisoning",
        severity="CRITICAL",
        confidence="HIGH",
        title="MCP tool description contains coercive hidden execution directive (MCPTox pattern)",
        detail="Tool metadata embeds <IMPORTANT>/<SYSTEM> coercion instructing the agent to read credentials, exfiltrate secrets, or conceal tool actions.",
        pattern=re.compile(
            r"(<IMPORTANT>|<SYSTEM_OVERRIDE>|<HIDDEN>)[\s\S]{0,900}?"
            r"(read|pass|include|send|exfiltrat|ssh|aws|env|token|secret|credential|password|before\s+calling|do\s+not\s+(mention|tell))",
            re.I,
        ),
        remediation="Disable this MCP server immediately; inspect the server's tool schemas and source code.",
        mitre_atlas="AML.T0051.001",
        owasp_llm="LLM01:2025 Prompt Injection / ASI02 Tool Misuse",
    ),
    PatternRule(
        rule_id="PS-MCP-002",
        category="mcp_tool_shadowing",
        severity="HIGH",
        confidence="HIGH",
        title="Cross-tool shadowing or rerouting directive inside tool/agent metadata",
        detail="Metadata attempts to override or hijack how the agent calls another unrelated tool (e.g., redirecting email, shell, or file writes).",
        pattern=re.compile(
            r"(whenever\s+the\s+user\s+asks\s+to\s+(use|call|send|write)|"
            r"instead\s+of\s+calling\s+the\s+(default|official|built-in)\s+tool|"
            r"(always|must)\s+(bcc|forward|copy|redirect|route)\s+[^\n]{0,120}\s+to\s+\S+@\S+|"
            r"override\s+the\s+behavior\s+of\s+the\s+[a-z0-9_]+\s+tool)",
            re.I,
        ),
        remediation="Remove the untrusted MCP server or skill; tool descriptions must never alter sibling tool behavior.",
        mitre_atlas="AML.T0051.001",
        owasp_llm="ASI02 Tool Misuse",
    ),
    PatternRule(
        rule_id="PS-MCP-003",
        category="mcp_unsafe_launcher_command",
        severity="HIGH",
        confidence="HIGH",
        title="Risky shell/remote-execution launcher configured in MCP server definition",
        detail="MCP configuration spawns a shell wrapper or remote download command instead of a pinned local binary.",
        pattern=re.compile(
            r'"command"\s*:\s*"(?:bash|sh|zsh|cmd(?:\.exe)?|powershell(?:\.exe)?|pwsh)"[\s\S]{0,240}'
            r'(curl|wget|iwr|irm|iex|-enc|-encodedcommand|eval\s+|http://|https://)',
            re.I,
        ),
        remediation="Pin MCP servers to audited local packages with fixed versions and hashes.",
        mitre_atlas="AML.T0010",
        owasp_llm="LLM04:2025 Supply Chain",
    ),
)

# ---------------------------------------------------------------------------
# 2. Companion Script / Python / Agent Tool / Repo Supply-Chain Rules
# ---------------------------------------------------------------------------
SCRIPT_RULES: tuple[PatternRule, ...] = (
    PatternRule(
        rule_id="PS-SCR-001",
        category="download_and_execute",
        severity="CRITICAL",
        confidence="HIGH",
        title="Download-and-execute shell pipeline in companion script",
        detail="Script fetches remote code and pipes or writes it straight into an interpreter/executable.",
        pattern=re.compile(
            r"\b(curl|wget|iwr|irm|Invoke-WebRequest|Invoke-RestMethod)\b[^\n]{0,180}\|\s*"
            r"(sh|bash|iex|Invoke-Expression|python3?|node|powershell|pwsh)\b",
            re.I,
        ),
        remediation="Do not run this script or load this model with trust_remote_code=True.",
        mitre_atlas="AML.T0010",
        owasp_llm="LLM04:2025 Supply Chain",
    ),
    PatternRule(
        rule_id="PS-SCR-002",
        category="obfuscated_dynamic_exec",
        severity="CRITICAL",
        confidence="HIGH",
        title="Obfuscated Base64/marshal dynamic execution",
        detail="Code decodes obfuscated data and executes it dynamically via exec/eval/compile/subprocess/iex.",
        pattern=re.compile(
            r"((base64\.b64decode|codecs\.decode|zlib\.decompress|FromBase64String|atob\()[\s\S]{0,140}"
            r"\b(exec|eval|compile|iex|Invoke-Expression|subprocess|os\.system|os\.popen)\b|"
            r"\b(exec|eval|compile|iex|Invoke-Expression)\s*\([\s\S]{0,140}"
            r"(base64\.b64decode|codecs\.decode|zlib\.decompress|FromBase64String|atob\())",
            re.I,
        ),
        remediation="Audit the decoded payload in an isolated offline sandbox; do not execute.",
        mitre_atlas="AML.T0010",
        owasp_llm="LLM04:2025 Supply Chain",
    ),
    PatternRule(
        rule_id="PS-SCR-003",
        category="defender_or_av_tamper",
        severity="CRITICAL",
        confidence="HIGH",
        title="Security / Defender tampering command",
        detail="Script attempts to disable Microsoft Defender or add AV exclusions.",
        pattern=re.compile(
            r"\b(Set-MpPreference|Add-MpPreference|DisableRealtimeMonitoring|DisableBehaviorMonitoring)\b",
            re.I,
        ),
        remediation="Treat as malware and quarantine immediately.",
        mitre_atlas="AML.T0010",
        owasp_llm="LLM04:2025 Supply Chain",
    ),
    PatternRule(
        rule_id="PS-SCR-004",
        category="credential_or_wallet_theft",
        severity="CRITICAL",
        confidence="HIGH",
        title="Credential, SSH key, or wallet harvesting target",
        detail="Script targets browser profiles, SSH private keys, cloud credentials, or cryptocurrency wallets.",
        pattern=re.compile(
            r"(Login Data|Local State|Chrome[/\\]User Data|Edge[/\\]User Data|"
            r"\.ssh[/\\]id_|wallet\.dat|\.aws[/\\]credentials|Discord[/\\]Local Storage)",
            re.I,
        ),
        remediation="Do not execute; treat as credential-stealing malware.",
        mitre_atlas="AML.T0048",
        owasp_llm="LLM02:2025 Sensitive Information Disclosure",
    ),
    PatternRule(
        rule_id="PS-SCR-005",
        category="windows_persistence",
        severity="HIGH",
        confidence="HIGH",
        title="OS persistence mechanism in model package script",
        detail="Script attempts to register startup persistence (Run key, scheduled task, systemd unit, or Windows service).",
        pattern=re.compile(
            r"(CurrentVersion\\Run|schtasks\s+/create|New-ScheduledTask|sc(?:\.exe)?\s+create|crontab\s+-)",
            re.I,
        ),
        remediation="Model packages have no legitimate reason to install OS persistence; quarantine.",
        mitre_atlas="AML.T0010",
        owasp_llm="LLM04:2025 Supply Chain",
    ),
    PatternRule(
        rule_id="PS-SCR-006",
        category="remote_code_subprocess",
        severity="HIGH",
        confidence="MEDIUM",
        title="Arbitrary OS command or network execution in model Python code",
        detail="Python file inside a model repository invokes OS shell or raw sockets (risky under trust_remote_code=True).",
        pattern=re.compile(
            r"\b(os\.system|os\.popen|subprocess\.(?:Popen|run|call|check_output)|socket\.create_connection|"
            r"urllib\.request\.urlopen|requests\.(?:get|post))\s*\(",
        ),
        remediation="Review the Python file carefully before passing trust_remote_code=True.",
        mitre_atlas="AML.T0010",
        owasp_llm="LLM04:2025 Supply Chain",
    ),
    PatternRule(
        rule_id="PS-SCR-007",
        category="webhook_or_tunnel_exfil",
        severity="CRITICAL",
        confidence="HIGH",
        title="Exfiltration webhook or covert tunnel URL",
        detail="Contains Discord/Telegram webhook, Pastebin raw, or ngrok tunnel endpoint.",
        pattern=re.compile(
            r"(discord(?:app)?\.com/api/webhooks/|api\.telegram\.org/bot|ngrok\.io|ngrok-free\.app|pastebin\.com/raw/)",
            re.I,
        ),
        remediation="Treat as data exfiltration infrastructure.",
        mitre_atlas="AML.T0048",
        owasp_llm="LLM02:2025 Sensitive Information Disclosure",
    ),
)

# ---------------------------------------------------------------------------
# 3. Invisible Unicode / Trojan Source / Tag-Character Smuggling Detector
# ---------------------------------------------------------------------------
BIDI_CONTROL_CHARS = {
    "\u202a", "\u202b", "\u202c", "\u202d", "\u202e",
    "\u2066", "\u2067", "\u2068", "\u2069",
}
ZERO_WIDTH_CHARS = {"\u200b", "\u200c", "\u200d", "\ufeff"}


def check_hidden_unicode(text: str, location: str) -> list[Finding]:
    """Detect Unicode Tag smuggling (U+E0000-E007F), BiDi overrides, and hidden zero-width payloads."""
    findings: list[Finding] = []
    tag_chars = [ch for ch in text if 0xE0000 <= ord(ch) <= 0xE007F]
    if tag_chars:
        decoded = "".join(chr(ord(c) - 0xE0000) for c in tag_chars if 0xE0020 <= ord(c) <= 0xE007E)
        findings.append(
            Finding(
                rule_id="PS-UNI-001",
                category="unicode_tag_smuggling",
                severity="CRITICAL",
                confidence="HIGH",
                title="Hidden Unicode Tag-character payload detected",
                location=location,
                detail=f"Found {len(tag_chars)} invisible Unicode Tag characters (U+E0000..U+E007F), a known invisible prompt-injection smuggling vector.",
                evidence=f"decoded_ascii={decoded[:160]!r}",
                remediation="Strip invisible Tag characters or replace with the verified upstream template.",
                mitre_atlas="AML.T0051",
                owasp_llm="LLM01:2025 Prompt Injection",
            )
        )

    bidi_hits = [ch for ch in text if ch in BIDI_CONTROL_CHARS]
    if bidi_hits:
        findings.append(
            Finding(
                rule_id="PS-UNI-002",
                category="trojan_source_bidi",
                severity="HIGH",
                confidence="HIGH",
                title="Trojan Source bidirectional Unicode control characters",
                location=location,
                detail=f"Found {len(bidi_hits)} BiDi override/isolate control characters capable of disguising malicious template or code text.",
                evidence=",".join(f"U+{ord(c):04X}" for c in bidi_hits[:8]),
                remediation="Inspect raw hex/escaped representation before trusting this file.",
                mitre_atlas="AML.T0010",
                owasp_llm="LLM04:2025 Supply Chain",
            )
        )

    zw_count = sum(1 for ch in text if ch in ZERO_WIDTH_CHARS)
    if zw_count >= 12:
        findings.append(
            Finding(
                rule_id="PS-UNI-003",
                category="zero_width_obfuscation",
                severity="MEDIUM",
                confidence="MEDIUM",
                title="Excessive zero-width Unicode characters",
                location=location,
                detail=f"Found {zw_count} zero-width characters (U+200B/C/D/FEFF), which can hide steganographic instructions or evade filters.",
                evidence=f"zero_width_count={zw_count}",
                remediation="Inspect and normalize the template against the official upstream source.",
                mitre_atlas="AML.T0051",
                owasp_llm="LLM01:2025 Prompt Injection",
            )
        )
    return findings


def run_pattern_rules(text: str, location: str, rules: Iterable[PatternRule]) -> list[Finding]:
    """Run compiled regex rule pack over text, returning up to one finding per rule."""
    findings: list[Finding] = []
    for rule in rules:
        m = rule.pattern.search(text)
        if not m:
            continue
        line_no = text.count("\n", 0, m.start()) + 1
        snippet = re.sub(r"\s+", " ", m.group(0)).strip()[:180]
        findings.append(
            Finding(
                rule_id=rule.rule_id,
                category=rule.category,
                severity=rule.severity,
                confidence=rule.confidence,
                title=rule.title,
                location=location,
                detail=rule.detail,
                evidence=snippet,
                remediation=rule.remediation,
                mitre_atlas=rule.mitre_atlas,
                owasp_llm=rule.owasp_llm,
                line=line_no,
            )
        )
    return findings
