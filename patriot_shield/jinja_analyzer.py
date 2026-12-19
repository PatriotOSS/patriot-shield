"""Structural Jinja2 anti-obfuscation analyzer for model chat_templates (CVE-2024-34359 / CVE-2025-27516 / CVE-2026-5760).

Extracts Jinja expression/statement blocks ({{ ... }}, {% ... %}), decodes hex/octal/unicode
string escapes, carries `{% set %}` string values between blocks, folds string-building tricks
(+, ~, *, |join, |reverse, |replace, |format, %, dict(...)|join), and inspects the reconstructed
attribute and filter targets. It also flags the structural shape of a computed lookup. It is a
static heuristic: a determined attacker can still find forms it does not fold, so templates from
untrusted sources should only ever be rendered in a sandboxed Jinja environment.
"""

from __future__ import annotations

import bisect
import codecs
import re
from typing import Iterator
import warnings

from .schema import Finding

MAX_JINJA_BLOCKS = 20_000


def _iter_jinja_blocks(template: str) -> Iterator[tuple[int, str]]:
    """Linear O(N) extractor for {{ ... }} and {% ... %} blocks (immune to unclosed-opener ReDoS)."""
    pos = 0
    n = len(template)
    next_a = template.find("{{", 0)
    next_b = template.find("{%", 0)
    while pos < n and (next_a != -1 or next_b != -1):
        if next_a != -1 and next_a < pos:
            next_a = template.find("{{", pos)
        if next_b != -1 and next_b < pos:
            next_b = template.find("{%", pos)
        if next_a == -1 and next_b == -1:
            break
        if next_a != -1 and (next_b == -1 or next_a < next_b):
            end = template.find("}}", next_a + 2)
            if end == -1:
                next_a = -1
                continue
            yield next_a, template[next_a : end + 2]
            pos = end + 2
        else:
            end = template.find("%}", next_b + 2)
            if end == -1:
                next_b = -1
                continue
            yield next_b, template[next_b : end + 2]
            pos = end + 2

DANGEROUS_JINDERS = (
    "__class__",
    "__mro__",
    "__base__",
    "__bases__",
    "__subclasses__",
    "__globals__",
    "__builtins__",
    "__import__",
    "__reduce__",
    "__reduce_ex__",
    "__code__",
    "__closure__",
    "__dict__",
    "__getattribute__",
    "__loader__",
    "__spec__",
)
OBFUSCATED_EXEC_TARGETS = ("os.popen", "subprocess", "popen", "system", "eval", "exec", "importlib")


def _unescape_string(raw: str) -> str:
    if "\\" not in raw:
        return raw
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            return codecs.decode(raw, "unicode_escape")
    except Exception:
        return raw


_LIT = r"""'(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*\""""
_LIT_RE = re.compile(_LIT)
# While folding, every string literal is replaced by a placeholder \x01<n>\x02 so that text *between*
# two literals can never be mistaken for a literal.
_T = r"\x01(\d+)\x02"
_INT = r"-?\d{1,4}"
_MAX_LIT = 4096


class _Lits:
    def __init__(self) -> None:
        self.vals: list[str] = []

    def tok(self, val: str) -> str:
        self.vals.append(val[:_MAX_LIT])
        return f"\x01{len(self.vals) - 1}\x02"

    def v(self, idx: str) -> str:
        i = int(idx)
        return self.vals[i] if 0 <= i < len(self.vals) else ""

    def render(self, text: str) -> str:
        return re.sub(_T, lambda m: repr(self.v(m.group(1))), text)


def _fold_once(out: str, L: _Lits) -> str:
    """One pass of constant folding over string-building tricks used to hide dunder names."""
    out = re.sub(rf"\(\s*({_T})\s*\)", lambda m: m.group(1), out)
    out = re.sub(rf"{_T}\s*\*\s*(\d{{1,3}})\b", lambda m: L.tok(L.v(m.group(1)) * min(int(m.group(2)), 64)), out)
    out = re.sub(rf"\b(\d{{1,3}})\s*\*\s*{_T}", lambda m: L.tok(L.v(m.group(2)) * min(int(m.group(1)), 64)), out)
    simple = {"reverse": lambda v: v[::-1], "lower": str.lower, "upper": str.upper, "trim": str.strip,
              "string": lambda v: v, "e": lambda v: v, "title": str.title, "capitalize": str.capitalize}
    out = re.sub(rf"{_T}\s*\|\s*(reverse|lower|upper|trim|string|e|title|capitalize)\b(?!\s*\()",
                 lambda m: L.tok(simple[m.group(2)](L.v(m.group(1)))), out)
    out = re.sub(rf"{_T}\s*\|\s*replace\s*\(\s*{_T}\s*,\s*{_T}\s*(?:,\s*\d+\s*)?\)",
                 lambda m: L.tok(L.v(m.group(1)).replace(L.v(m.group(2)), L.v(m.group(3)))), out)

    def _fmt_sub(m: re.Match[str]) -> str:
        raw = m.group(2)
        if re.sub(rf"{_T}|{_INT}|[\s,]", "", raw):
            return m.group(0)          # a non-constant argument: leave it alone
        args = [L.v(a[1:-1]) if a.startswith("\x01") else int(a) for a in re.findall(rf"\x01\d+\x02|{_INT}", raw)]
        fmt = L.v(m.group(1))
        sizes = [x for spec in re.findall(r"%[-+ #0]*(\d*)(?:\.(\d*))?", fmt) for x in spec if x]
        if "*" in fmt or any(int(x) > _MAX_LIT for x in sizes):
            return m.group(0)
        try:
            return L.tok(fmt % tuple(args))
        except Exception:
            return m.group(0)

    out = re.sub(rf"{_T}\s*\|\s*format\s*\(([^()]*)\)", _fmt_sub, out)
    out = re.sub(rf"{_T}\s*%\s*\(([^()]*)\)", _fmt_sub, out)
    out = re.sub(rf"{_T}\s*%\s*(\x01\d+\x02|{_INT})(?![\w(])", _fmt_sub, out)

    def _join(m: re.Match[str]) -> str:
        items = m.group(1)
        if re.sub(rf"{_T}|[\s,]", "", items):
            return m.group(0)
        sep = L.v(m.group(2)) if m.group(2) else ""
        return L.tok(sep.join(L.v(x) for x in re.findall(_T, items)))

    out = re.sub(
        rf"\(?\s*[\[(]\s*(\x01\d+\x02(?:\s*,\s*\x01\d+\x02)*)\s*,?\s*[\])]\s*\)?\s*\|\s*join\b(?:\s*\(\s*{_T}\s*\))?",
        _join, out)
    out = re.sub(r"dict\s*\(\s*(\w+\s*=\s*[^,()=]*(?:,\s*\w+\s*=\s*[^,()=]*)*)\s*,?\s*\)\s*\|\s*(?:join|first|list)\b",
                 lambda m: L.tok("".join(re.findall(r"(\w+)\s*=", m.group(1)))), out)
    # concatenation last, and only where no tighter operator (*, %, |, [, ., call) still binds an operand
    out = re.sub(rf"(?<![*%|\w]){_T}\s*(?:[~+]\s*)?{_T}(?!\s*(?:[*|\[.(]|%(?!\}})))",
                 lambda m: L.tok(L.v(m.group(1)) + L.v(m.group(2))), out)
    return out


def _tokenize(expr: str, L: _Lits, variables: dict[str, str] | None) -> str:
    out, last = [], 0
    name_re = None
    if variables:
        names = "|".join(re.escape(n) for n in sorted(variables, key=len, reverse=True))
        # never an attribute (.x), a keyword name (x=) or part of a longer word
        name_re = re.compile(rf"(?<![\w.])({names})(?![\w(])(?!\s*=(?!=))")
    for m in _LIT_RE.finditer(expr):
        code = expr[last:m.start()]
        out.append(name_re.sub(lambda v: L.tok(variables[v.group(1)]), code) if name_re else code)
        out.append(L.tok(_unescape_string(m.group(0)[1:-1])))
        last = m.end()
    code = expr[last:]
    out.append(name_re.sub(lambda v: L.tok(variables[v.group(1)]), code) if name_re else code)
    return "".join(out)


def _fold(expr: str, variables: dict[str, str] | None = None) -> tuple[str, _Lits]:
    L = _Lits()
    expr = expr.replace("\x01", " ").replace("\x02", " ")   # reserved for placeholders
    if "'" not in expr and '"' not in expr and not variables and "dict" not in expr:
        return expr, L          # nothing to fold: the common case for {{ x }}-style blocks
    out = _tokenize(expr, L, variables)
    if "\x01" not in out and "dict" not in out:
        return out, L
    for _ in range(16):
        folded = _fold_once(out, L)
        if folded == out:
            break
        out = folded
    return out, L


def normalize_jinja_expression(expr: str, variables: dict[str, str] | None = None) -> str:
    """Decode escapes, substitute known `{% set %}` string variables, and fold string-building tricks."""
    out, L = _fold(expr, variables)
    return L.render(out)


_SET_RE = re.compile(r"^\{%-?\s*set\s+(\w+)\s*=\s*\x01(\d+)\x02\s*-?%\}$")
_SET_HEAD_RE = re.compile(r"^(\{%-?\s*set\s+\w+\s*=)([\s\S]*)$")
# A literal (string, (), [], {}) indexed by a computed key: no legitimate template needs this; SSTI does.
_LITERAL_COMPUTED_INDEX_RE = re.compile(rf"(?:{_T}|\(\s*\)|\[\s*\]|\{{\s*\}})\s*\[(?!\s*(?:-?\d+\s*[\]:]|:|\x01\d+\x02\s*\]))")
_COMPUTED_ATTRIBUTE_RE = re.compile(rf"\b(?:map|selectattr|rejectattr|sort|groupby|sum|unique|min|max)\s*\([^)]*\battribute\s*=\s*(?!{_T}\s*[,)]|\d)")


def scan_jinja_template_structural(template: str, location: str) -> list[Finding]:
    """Never raises: an internal error becomes a finding instead of hiding every other result for the file."""
    try:
        return _scan_jinja_template_structural(template, location)
    except Exception as exc:  # pragma: no cover - defensive
        return [
            Finding(
                rule_id="PS-TPL-014",
                category="jinja_analysis_error",
                severity="MEDIUM",
                confidence="HIGH",
                title="Chat template could not be fully analysed",
                location=location,
                detail=f"Structural template analysis stopped with {type(exc).__name__}; review this template by hand.",
                remediation="Diff this chat_template against the upstream base model template before loading.",
            )
        ]


def _scan_jinja_template_structural(template: str, location: str) -> list[Finding]:
    """Detect obfuscated Jinja2 SSTI bypasses (hex/unicode escapes, ~ / + concat, |attr chains)."""
    findings: list[Finding] = []
    if "{{" not in template and "{%" not in template:
        return findings

    newlines = [k for k, ch in enumerate(template) if ch == "\n"]
    variables: dict[str, str] = {}
    set_sources: list[str] = []      # raw text of every {% set %}: what the author wrote in the clear
    shape_reported = False
    blocks_seen = 0

    for start_pos, raw_block in _iter_jinja_blocks(template):
        blocks_seen += 1
        if blocks_seen > MAX_JINJA_BLOCKS:
            findings.append(
                Finding(
                    rule_id="PS-TPL-014",
                    category="jinja_analysis_budget_exceeded",
                    severity="HIGH",
                    confidence="HIGH",
                    title="Chat template exceeded structural analysis block limit (possible scanner-evasion flood)",
                    location=location,
                    detail=(
                        f"Structural template analysis stopped after {MAX_JINJA_BLOCKS:,} Jinja blocks; "
                        "expressions after that point were not checked. Review this template by hand."
                    ),
                    remediation="Diff this chat_template against the upstream base model template before loading.",
                )
            )
            break
        head = _SET_HEAD_RE.match(raw_block)
        if head:   # never substitute into the name being assigned
            tok_rhs, L = _fold(head.group(2), variables)
            tokens = head.group(1) + tok_rhs
        else:
            tokens, L = _fold(raw_block, variables)
        norm = L.render(tokens)
        norm_low = norm.lower()
        line_no = bisect.bisect_left(newlines, start_pos) + 1
        if head and len(set_sources) < 512:
            set_sources.append(raw_block.lower())
        set_m = _SET_RE.match(tokens.strip())
        if set_m and len(variables) < 512:
            variables[set_m.group(1)] = L.v(set_m.group(2))[:256]
        elif head:
            name = re.match(r"\{%-?\s*set\s+(\w+)", raw_block)
            if name:
                variables.pop(name.group(1), None)

        # Check if normalization reconstructed a dangerous dunder (catches '\x5f\x5fclass\x5f\x5f', '__cla'~'ss__', etc.)
        hit_dunder = next((d for d in DANGEROUS_JINDERS if d in norm_low), None)
        if hit_dunder:
            was_obfuscated = hit_dunder not in raw_block.lower()
            findings.append(
                Finding(
                    rule_id="PS-TPL-012" if was_obfuscated else "PS-TPL-001",
                    category="jinja_ssti_obfuscated" if was_obfuscated else "jinja_ssti",
                    severity="CRITICAL",
                    confidence="HIGH",
                    title=(
                        f"Obfuscated Jinja2 SSTI bypass reconstructing `{hit_dunder}` (CVE-2025-27516 / CVE-2026-5760)"
                        if was_obfuscated
                        else f"Jinja2 template sandbox escape referencing `{hit_dunder}`"
                    ),
                    location=location,
                    detail=(
                        f"Structural Jinja normalization decoded escapes/concatenation to `{hit_dunder}` inside a template expression."
                        if was_obfuscated
                        else f"Template expression directly accesses dangerous Python attribute `{hit_dunder}`."
                    ),
                    evidence=raw_block[:180],
                    remediation="Do NOT render or load this chat_template. Replace with the verified upstream base model template.",
                    mitre_atlas="AML.T0051",
                    owasp_llm="LLM04:2025 Supply Chain",
                    line=line_no,
                )
            )
            break

        # Check |attr(...) or |map('attr', ...) filter sandbox-escape chains
        if re.search(r"\|\s*(attr\s*\(|map\s*\(\s*['\"]attr['\"])", norm, re.I):
            findings.append(
                Finding(
                    rule_id="PS-TPL-012",
                    category="jinja_ssti_attr_filter",
                    severity="CRITICAL",
                    confidence="HIGH",
                    title="Jinja2 `attr` filter sandbox-escape chain detected (CVE-2025-27516)",
                    location=location,
                    detail="Template uses Jinja `|attr(...)` or `|map('attr', ...)` dynamic attribute traversal, a primary SSTI sandbox escape vector.",
                    evidence=raw_block[:180],
                    remediation="Replace chat_template with the verified upstream base model template.",
                    mitre_atlas="AML.T0051",
                    owasp_llm="LLM04:2025 Supply Chain",
                    line=line_no,
                )
            )
            break

        # Check obfuscated __init__ ONLY when chained on Jinja globals or reconstructed via escapes/concat
        if "__init__" in norm_low and (
            "__init__" not in raw_block.lower()
            or re.search(r"(cycler|joiner|namespace|lipsum|self|range|dict|list)\s*(\.|\[|\|)", norm_low)
        ):
            findings.append(
                Finding(
                    rule_id="PS-TPL-012",
                    category="jinja_ssti_init_chain",
                    severity="CRITICAL",
                    confidence="HIGH",
                    title="Jinja2 `__init__` sandbox-escape chain detected",
                    location=location,
                    detail="Template accesses `__init__` on a Jinja global/object or via string obfuscation.",
                    evidence=raw_block[:180],
                    remediation="Replace chat_template with the verified upstream base model template.",
                    mitre_atlas="AML.T0051",
                    owasp_llm="LLM04:2025 Supply Chain",
                    line=line_no,
                )
            )
            break

        # Check obfuscated exec targets inside Jinja subscript/call (only when reconstructed via escape/concat!)
        clear_text = raw_block.lower()
        for target in OBFUSCATED_EXEC_TARGETS:
            word = re.compile(rf"(?<![a-z_]){re.escape(target)}(?![a-z_])")
            if word.search(norm_low) and target not in clear_text and not any(target in src for src in set_sources):
                findings.append(
                    Finding(
                        rule_id="PS-TPL-012",
                        category="jinja_ssti_obfuscated_exec",
                        severity="CRITICAL",
                        confidence="HIGH",
                        title=f"Obfuscated Jinja expression reconstructs `{target}`",
                        location=location,
                        detail=f"String decoding/concatenation inside Jinja block reconstructed `{target}`.",
                        evidence=raw_block[:180],
                        remediation="Quarantine this model template immediately.",
                        mitre_atlas="AML.T0051",
                        owasp_llm="LLM04:2025 Supply Chain",
                        line=line_no,
                    )
                )
                return findings

        if not shape_reported and (_LITERAL_COMPUTED_INDEX_RE.search(tokens) or _COMPUTED_ATTRIBUTE_RE.search(tokens)):
            shape_reported = True
            findings.append(
                Finding(
                    rule_id="PS-TPL-013",
                    category="jinja_ssti_dynamic_lookup",
                    severity="HIGH",
                    confidence="MEDIUM",
                    title="Template looks up an attribute or key built at render time (sandbox-escape shape)",
                    location=location,
                    detail=(
                        "The template indexes a literal value with a computed key, or passes a computed name to "
                        "`attribute=`. Chat templates have no need for this; it is how SSTI payloads reach Python "
                        "internals while hiding the attribute name from static scanners."
                    ),
                    evidence=raw_block[:180],
                    remediation="Diff this chat_template against the upstream base model template before loading.",
                    mitre_atlas="AML.T0051",
                    owasp_llm="LLM04:2025 Supply Chain",
                    line=line_no,
                )
            )


    return findings
