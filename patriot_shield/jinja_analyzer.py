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
import string
import time
from typing import Iterator
import warnings

from .schema import Finding

MAX_JINJA_BLOCKS = 20_000
MAX_JINJA_BLOCK_CHARS = 65_536
MAX_FOLD_PASSES = 32
MAX_TEMPLATE_SCAN_SECONDS = 5.0

_RAW_OPEN_RE = re.compile(r"^\{%[-+]?\s*raw\s*[-+]?%\}$")
_RAW_CLOSE_RE = re.compile(r"\{%[-+]?\s*endraw\s*[-+]?%\}")


class _JinjaTimeout(Exception):
    """Raised internally when template analysis exceeds MAX_TEMPLATE_SCAN_SECONDS."""


def _find_jinja_close(template: str, start: int, closer: str) -> tuple[int, bool]:
    """Linear O(N) search for `closer` ('}}' or '%}') outside quoted strings and balanced ()[]{}.

    Returns `(close_index, syntax_anomaly)` where `syntax_anomaly` is True when EOF is reached
    inside an unclosed string literal or unclosed bracket/brace/paren.
    """
    i = start
    n = len(template)
    c0, c1 = closer[0], closer[1]
    in_quote: str | None = None
    depth = 0
    while i < n:
        ch = template[i]
        if in_quote is not None:
            if ch == "\\":
                i += 2
                continue
            if ch == in_quote:
                in_quote = None
            i += 1
            continue
        if ch == "'" or ch == '"':
            in_quote = ch
            i += 1
            continue
        if ch in "([{":
            depth += 1
            i += 1
            continue
        if ch in ")]}":
            if depth == 0 and ch == c0 and i + 1 < n and template[i + 1] == c1:
                return i, False
            if depth > 0:
                depth -= 1
            i += 1
            continue
        if depth == 0 and ch == c0 and i + 1 < n and template[i + 1] == c1:
            return i, False
        i += 1
    return -1, True


def _iter_jinja_blocks(template: str) -> Iterator[tuple[int, str, bool]]:
    """Linear O(N) extractor for {{ ... }} and {% ... %} blocks.

    Skips {# ... #} comments and {% raw %}...{% endraw %} sections, balances ()[]{} inside
    blocks, never rescans to EOF after a missing closer, and signals syntax anomalies.
    """
    pos = 0
    n = len(template)
    next_a = template.find("{{", 0)
    next_b = template.find("{%", 0)
    next_c = template.find("{#", 0)
    eof_a = next_a == -1
    eof_b = next_b == -1
    eof_c = next_c == -1
    while pos < n and (next_a != -1 or next_b != -1 or next_c != -1):
        if not eof_a and next_a != -1 and next_a < pos:
            next_a = template.find("{{", pos)
            if next_a == -1:
                eof_a = True
        if not eof_b and next_b != -1 and next_b < pos:
            next_b = template.find("{%", pos)
            if next_b == -1:
                eof_b = True
        if not eof_c and next_c != -1 and next_c < pos:
            next_c = template.find("{#", pos)
            if next_c == -1:
                eof_c = True
        candidates: list[tuple[int, str]] = []
        if next_a != -1:
            candidates.append((next_a, "{{"))
        if next_b != -1:
            candidates.append((next_b, "{%"))
        if next_c != -1:
            candidates.append((next_c, "{#"))
        if not candidates:
            break
        start, opener = min(candidates, key=lambda item: item[0])
        if opener == "{#":
            end = template.find("#}", start + 2)
            if end == -1:
                yield start, template[start : min(n, start + MAX_JINJA_BLOCK_CHARS)], True
                return
            pos = end + 2
        elif opener == "{{":
            end, anom = _find_jinja_close(template, start + 2, "}}")
            if end == -1:
                if anom:
                    yield start, template[start : min(n, start + MAX_JINJA_BLOCK_CHARS)], True
                    return
                eof_a = True
                next_a = -1
                continue
            yield start, template[start : end + 2], False
            pos = end + 2
        else:
            end, anom = _find_jinja_close(template, start + 2, "%}")
            if end == -1:
                if anom:
                    yield start, template[start : min(n, start + MAX_JINJA_BLOCK_CHARS)], True
                    return
                eof_b = True
                next_b = -1
                continue
            blk = template[start : end + 2]
            if _RAW_OPEN_RE.match(blk):
                m_close = _RAW_CLOSE_RE.search(template, end + 2)
                if m_close is None:
                    yield start, template[start : min(n, start + MAX_JINJA_BLOCK_CHARS)], True
                    return
                pos = m_close.end()
                continue
            yield start, blk, False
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
_AMBIGUOUS_EXEC_TARGETS = frozenset(("system", "eval", "exec"))
_IDENT_TOKEN_RE = re.compile(r"(?<![\w.])(\w+)(?![\w(])(?!\s*=(?!=))")
_RAW_REF_VAR_RE = re.compile(r"(?<![.\w])([A-Za-z_]\w*)(?!\w)")
_OBFUSCATED_EXEC_SPECS: tuple[tuple[str, re.Pattern[str], tuple[re.Pattern[str], ...] | None], ...] = tuple(
    (
        t,
        re.compile(rf"(?<![a-z_]){re.escape(t)}(?![a-z_])"),
        (
            re.compile(rf"\[\s*['\"]{re.escape(t)}['\"]\s*\]"),
            re.compile(rf"(?:[,(]\s*|(?:attribute|name)\s*=\s*)['\"]{re.escape(t)}['\"]\s*[,)]"),
            re.compile(rf"(?:\.\s*{re.escape(t)}\b|\b{re.escape(t)}\s*\()"),
            re.compile(rf"=\s*['\"]{re.escape(t)}['\"]\s*[-+]?%\}}$"),
        )
        if t in _AMBIGUOUS_EXEC_TARGETS
        else None,
    )
    for t in OBFUSCATED_EXEC_TARGETS
)


def _unescape_string(raw: str) -> str:
    if "\\" not in raw:
        return raw
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            return codecs.decode(raw, "unicode_escape")
    except Exception:
        return raw


def _iter_string_literals(expr: str) -> Iterator[tuple[int, int, str]]:
    """Single-pass O(N) string literal scanner (immune to unclosed-quote regex backtracking)."""
    i = 0
    n = len(expr)
    while i < n:
        ch = expr[i]
        if ch == "'" or ch == '"':
            start = i
            q = ch
            i += 1
            closed = False
            while i < n:
                c = expr[i]
                if c == "\\":
                    i += 2
                    continue
                if c == q:
                    yield start, i + 1, expr[start + 1 : i]
                    i += 1
                    closed = True
                    break
                i += 1
            if not closed:
                break
        else:
            i += 1
# While folding, every string literal is replaced by a placeholder \x01<n>\x02 so that text *between*
# two literals can never be mistaken for a literal.
_T = r"\x01(\d+)\x02"
_INT = r"[+-]?\d{1,9}"
_MAX_LIT = 4096
_DICT_OPEN_RE = re.compile(rf"(?:{_T}\s*\.\s*join\s*\(\s*\{{|(?<![.\w])dict\s*\(|\{{)")
_DICT_FILTER_RE = re.compile(rf"\s*\|\s*(join|first|list)\b(?:\s*\(\s*{_T}\s*\))?")
_DICT_KW_KEY_RE = re.compile(r"\s*([A-Za-z_]\w*)\s*=(?!=)\s*(?=\S)")
_DICT_LIT_KEY_RE = re.compile(rf"\s*{_T}\s*:\s*(?=\S)")
_ATTR_FILTERS = frozenset(("map", "selectattr", "rejectattr", "sort", "groupby", "sum", "unique", "min", "max"))
_ATTR_CALL_TOKEN_RE = re.compile(r"\b([A-Za-z_]\w*)\s*\(|\battribute\s*=|[()]")
_SAFE_ATTR_VAL_RE = re.compile(rf"\s*(?:{_T}\s*[,)]|\d)")
_FORMAT_KW_ARG_RE = re.compile(rf"^\s*([A-Za-z_]\w*)\s*=\s*({_T}|{_INT})\s*$")
_FORMAT_POS_ARG_RE = re.compile(rf"^\s*({_T}|{_INT})\s*$")
_TERNARY_RE = re.compile(rf"(^|[(=\[,:{{}}\s])({_T})\s+if\s+(1|true|True|0|false|False)\s+else\s+({_T})")


def _match_brackets(text: str) -> dict[int, int]:
    """Single-pass O(N) bracket matching map for (), [], and {}."""
    pairs = {")": "(", "]": "[", "}": "{"}
    stack: list[tuple[str, int]] = []
    close_map: dict[int, int] = {}
    for i, ch in enumerate(text):
        if ch in "([{":
            stack.append((ch, i))
        elif ch in pairs:
            if stack and stack[-1][0] == pairs[ch]:
                _, open_i = stack.pop()
                close_map[open_i] = i
    return close_map


_TRIVIAL_DICT_VAL_RE = re.compile(rf"(?:{_T}|-?\d+(?:\.\d+)?|[A-Za-z_]\w*|\[\s*\]|\{{\s*\}}|\(\s*\))")


def _extract_top_level_keys(
    out: str,
    open_pos: int,
    close_pos: int,
    close_map: dict[int, int],
    key_re: re.Pattern[str],
    is_kw_dict: bool,
    L: _Lits,
    *,
    extracted_vals: list[str] | None = None,
    extracted_chars: list[int] | None = None,
    extracted_overflow: list[bool] | None = None,
    extracted_seen: set[str] | None = None,
) -> list[str] | None:
    """Extract dict keys while jumping nested brackets in O(1) via close_map (strictly O(N)).

    Non-trivial value expressions are saved into `extracted_vals` (bounded) so callers can still
    analyze values that Jinja evaluates before discarding them for `|join`/`|first`/`|list`.
    """
    keys: list[str] = []
    i = open_pos + 1
    while i < close_pos:
        while i < close_pos and out[i] in " \t\r\n,":
            i += 1
        if i >= close_pos:
            break
        km = key_re.match(out, i, close_pos)
        if not km:
            return None
        keys.append(km.group(1) if is_kw_dict else L.v(km.group(1)))
        val_start = km.end()
        i = val_start
        val_end = close_pos
        while i < close_pos:
            ch = out[i]
            if ch == ",":
                val_end = i
                i += 1
                break
            if ch in "([{":
                end_b = close_map.get(i)
                if end_b is None or end_b >= close_pos:
                    return None
                i = end_b + 1
                continue
            i += 1
        if extracted_vals is not None and extracted_chars is not None:
            v_expr = out[val_start:val_end].strip()
            if v_expr and not _TRIVIAL_DICT_VAL_RE.fullmatch(v_expr):
                rendered_v = L.render(v_expr)
                if extracted_seen is not None:
                    if rendered_v in extracted_seen:
                        continue
                    extracted_seen.add(rendered_v)
                if len(extracted_vals) < 64 and extracted_chars[0] + len(rendered_v) <= MAX_JINJA_BLOCK_CHARS:
                    extracted_vals.append(rendered_v)
                    extracted_chars[0] += len(rendered_v)
                elif extracted_overflow is not None:
                    extracted_overflow[0] = True
    return keys or None


def _fold_dict_joins(
    out: str,
    L: _Lits,
    *,
    deadline: float | None = None,
    extracted_vals: list[str] | None = None,
    extracted_chars: list[int] | None = None,
    extracted_overflow: list[bool] | None = None,
    extracted_seen: set[str] | None = None,
) -> str:
    """Linear balanced scanner for dict(k=v)|join, {...}|join, and sep.join({...})."""
    if "dict" not in out and "{" not in out:
        return out
    close_map = _match_brackets(out)
    if not close_map:
        return out
    res: list[str] = []
    cursor = 0
    pos = 0
    n = len(out)
    while pos < n:
        if deadline is not None and time.monotonic() > deadline:
            raise _JinjaTimeout()
        m = _DICT_OPEN_RE.search(out, pos)
        if m is None:
            break
        open_pos = m.end() - 1
        close_pos = close_map.get(open_pos)
        if close_pos is None:
            pos = m.end()
            continue
        is_method_join = m.group(1) is not None
        is_kw_dict = not is_method_join and out[open_pos] == "("
        if is_method_join:
            pm = re.match(r"\s*\)", out[close_pos + 1 :])
            if pm is None:
                pos = m.start() + 1
                continue
            keys = _extract_top_level_keys(
                out, open_pos, close_pos, close_map, _DICT_LIT_KEY_RE, False, L,
                extracted_vals=extracted_vals, extracted_chars=extracted_chars,
                extracted_overflow=extracted_overflow, extracted_seen=extracted_seen,
            )
            if not keys:
                pos = m.start() + 1
                continue
            sep = L.v(m.group(1))
            uniq_keys = list(dict.fromkeys(keys))
            res.append(out[cursor : m.start()])
            res.append(L.tok(sep.join(uniq_keys)[:_MAX_LIT]))
            end_pos = close_pos + 1 + pm.end()
            cursor = end_pos
            pos = end_pos
            continue
        fm = _DICT_FILTER_RE.match(out, close_pos + 1)
        if fm is None:
            pos = m.start() + 1
            continue
        key_re = _DICT_KW_KEY_RE if is_kw_dict else _DICT_LIT_KEY_RE
        keys = _extract_top_level_keys(
            out, open_pos, close_pos, close_map, key_re, is_kw_dict, L,
            extracted_vals=extracted_vals, extracted_chars=extracted_chars,
            extracted_overflow=extracted_overflow, extracted_seen=extracted_seen,
        )
        if not keys:
            pos = m.start() + 1
            continue
        uniq_keys = list(dict.fromkeys(keys))
        filt = fm.group(1)
        res.append(out[cursor : m.start()])
        if filt == "first":
            res.append(L.tok(uniq_keys[0][:_MAX_LIT]))
        elif filt == "list":
            res.append("[" + ",".join(L.tok(k[:_MAX_LIT]) for k in uniq_keys) + "]")
        else:
            sep = L.v(fm.group(2)) if (filt == "join" and fm.group(2)) else ""
            res.append(L.tok(sep.join(uniq_keys)[:_MAX_LIT]))
        end_pos = fm.end()
        cursor = end_pos
        pos = end_pos
    if not res:
        return out
    res.append(out[cursor:])
    return "".join(res)


def _has_computed_attribute(tokens: str) -> bool:
    """Linear O(N) stack-based check for computed `attribute=` inside Jinja sequence filters."""
    if "attribute" not in tokens:
        return False
    stack: list[str | None] = []
    for m in _ATTR_CALL_TOKEN_RE.finditer(tokens):
        tok = m.group(0)
        if m.group(1) is not None:
            name = m.group(1)
            stack.append(name if name in _ATTR_FILTERS else None)
        elif tok == "(":
            stack.append(None)
        elif tok == ")":
            if stack:
                stack.pop()
        elif stack and stack[-1] in _ATTR_FILTERS:
            if not _SAFE_ATTR_VAL_RE.match(tokens, m.end()):
                return True
    return False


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


def _fold_once(
    out: str,
    L: _Lits,
    *,
    deadline: float | None = None,
    extracted_vals: list[str] | None = None,
    extracted_chars: list[int] | None = None,
    extracted_overflow: list[bool] | None = None,
    extracted_seen: set[str] | None = None,
) -> str:
    """One pass of constant folding over string-building tricks used to hide dunder names."""
    out = re.sub(
        rf"(^|[^\w]|\b(?:or|and|not|in|is|if|else))\(\s*({_T})\s*\)",
        lambda m: m.group(1) + (" " if m.group(1) and m.group(1)[-1].isalnum() else "") + m.group(2),
        out,
    )
    out = re.sub(rf"{_T}\s*\*\s*(\d{{1,3}})\b", lambda m: L.tok(L.v(m.group(1)) * min(int(m.group(2)), 64)), out)
    out = re.sub(rf"\b(\d{{1,3}})\s*\*\s*{_T}", lambda m: L.tok(L.v(m.group(2)) * min(int(m.group(1)), 64)), out)
    simple = {"reverse": lambda v: v[::-1], "lower": str.lower, "upper": str.upper, "trim": str.strip,
              "string": lambda v: v, "e": lambda v: v, "title": str.title, "capitalize": str.capitalize}
    out = re.sub(rf"{_T}\s*\|\s*(reverse|lower|upper|trim|string|e|title|capitalize)\b(?!\s*\()",
                 lambda m: L.tok(simple[m.group(2)](L.v(m.group(1)))), out)
    def _str_replace_sub(m: re.Match[str]) -> str:
        s = L.v(m.group(1))
        old = L.v(m.group(2))
        new = L.v(m.group(3))
        if not old and len(s) * len(new) > _MAX_LIT * 4:
            return m.group(0)
        if len(s) > 1024 and len(new) > 256:
            return m.group(0)
        cnt = m.group(4)
        res = s.replace(old, new, int(cnt)) if cnt is not None else s.replace(old, new)
        return L.tok(res[:_MAX_LIT])

    out = re.sub(
        rf"{_T}\s*\|\s*replace\s*\(\s*{_T}\s*,\s*{_T}(?:\s*,\s*(?:count\s*=\s*)?(\d{{1,9}}))?\s*\)",
        _str_replace_sub,
        out,
    )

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
        rf"(?:\(\s*)?[\[(]\s*(\x01\d+\x02(?:\s*,\s*\x01\d+\x02)*)\s*(?:,\s*)?[\])](?:\s*\))?\s*\|\s*join\b(?:\s*\(\s*{_T}\s*\))?",
        _join, out)

    out = _fold_dict_joins(
        out, L, deadline=deadline, extracted_vals=extracted_vals, extracted_chars=extracted_chars,
        extracted_overflow=extracted_overflow, extracted_seen=extracted_seen,
    )

    # Python string-building methods: sep.join([...]), [...]|reverse, [...][::-1], [...]|list
    def _method_join(m: re.Match[str]) -> str:
        sep = L.v(m.group(1))
        items = m.group(2)
        return L.tok(sep.join(L.v(x) for x in re.findall(_T, items))[:_MAX_LIT])

    out = re.sub(
        rf"{_T}\s*\.\s*join\s*\(\s*[\[(]\s*(\x01\d+\x02(?:\s*,\s*\x01\d+\x02)*)\s*(?:,\s*)?[\])]\s*\)",
        _method_join,
        out,
    )

    def _seq_reverse(m: re.Match[str]) -> str:
        toks = re.findall(r"\x01\d+\x02", m.group(2))
        return "[" + ",".join(reversed(toks)) + "]"

    out = re.sub(
        r"([\[(])\s*(\x01\d+\x02(?:\s*,\s*\x01\d+\x02)*)\s*(?:,\s*)?[\])]\s*(?:\|\s*reverse\b(?!\s*\()|\[\s*:\s*:\s*-1\s*\])",
        _seq_reverse,
        out,
    )
    out = re.sub(
        r"[\[(]\s*(\x01\d+\x02(?:\s*,\s*\x01\d+\x02)*)\s*(?:,\s*)?[\])]\s*\|\s*list\b(?!\s*\()",
        lambda m: "[" + ",".join(re.findall(r"\x01\d+\x02", m.group(1))) + "]",
        out,
    )
    out = re.sub(
        r"[\[(]\s*(\x01\d+\x02)(?:\s*,\s*\x01\d+\x02)*\s*(?:,\s*)?[\])]\s*\|\s*first\b(?!\s*\()",
        r"\1",
        out,
    )
    out = re.sub(
        r"[\[(]\s*\x01\d+\x02(?:\s*,\s*\x01\d+\x02)*\s*(?:,\s*)?(\x01\d+\x02)\s*(?:,\s*)?[\])]\s*\|\s*last\b(?!\s*\()",
        r"\1",
        out,
    )

    # Safe Python str.format(...) folding (never calls str.format on untrusted format strings)
    def _str_format_sub(m: re.Match[str]) -> str:
        fmt = L.v(m.group(1))
        raw = m.group(2).strip()
        pos_args: list[str] = []
        kw_args: dict[str, str] = {}
        if raw:
            saw_kw = False
            for part in raw.split(","):
                if not part.strip():
                    continue
                km = _FORMAT_KW_ARG_RE.match(part)
                if km:
                    saw_kw = True
                    val_tok = km.group(2)
                    kw_args[km.group(1)] = L.v(val_tok[1:-1]) if val_tok.startswith("\x01") else str(int(val_tok))
                    continue
                pm = _FORMAT_POS_ARG_RE.match(part)
                if pm and not saw_kw:
                    val_tok = pm.group(1)
                    pos_args.append(L.v(val_tok[1:-1]) if val_tok.startswith("\x01") else str(int(val_tok)))
                    continue
                return m.group(0)
        parts: list[str] = []
        auto_idx = 0
        total_len = 0
        try:
            for literal_text, field_name, format_spec, conversion in string.Formatter().parse(fmt):
                if literal_text:
                    parts.append(literal_text)
                    total_len += len(literal_text)
                    if total_len > _MAX_LIT:
                        return m.group(0)
                if field_name is None:
                    continue
                if conversion not in (None, "s") or format_spec not in ("", "s"):
                    return m.group(0)
                if field_name == "":
                    idx = auto_idx
                    auto_idx += 1
                    if not (0 <= idx < len(pos_args)):
                        return m.group(0)
                    piece = pos_args[idx]
                elif field_name.isascii() and field_name.isdigit():
                    idx = int(field_name)
                    if not (0 <= idx < len(pos_args)):
                        return m.group(0)
                    piece = pos_args[idx]
                elif field_name.isidentifier() and field_name in kw_args:
                    piece = kw_args[field_name]
                else:
                    return m.group(0)
                parts.append(piece)
                total_len += len(piece)
                if total_len > _MAX_LIT:
                    return m.group(0)
        except Exception:
            return m.group(0)
        return L.tok("".join(parts)[:_MAX_LIT])

    out = re.sub(rf"{_T}\s*\.\s*format\s*\(([^()]*)\)", _str_format_sub, out)

    out = re.sub(
        rf"{_T}\s*\.\s*replace\s*\(\s*{_T}\s*,\s*{_T}(?:\s*,\s*(?:count\s*=\s*)?(\d{{1,9}}))?\s*\)",
        _str_replace_sub,
        out,
    )

    str_methods = {
        "lower": str.lower,
        "upper": str.upper,
        "strip": str.strip,
        "lstrip": str.lstrip,
        "rstrip": str.rstrip,
        "title": str.title,
        "capitalize": str.capitalize,
    }
    out = re.sub(
        rf"{_T}\s*\.\s*(lower|upper|strip|lstrip|rstrip|title|capitalize)\s*\(\s*\)",
        lambda m: L.tok(str_methods[m.group(2)](L.v(m.group(1)))),
        out,
    )

    def _str_slice_sub(m: re.Match[str]) -> str:
        s = L.v(m.group(1))
        a = int(m.group(2)) if m.group(2) is not None else None
        b = int(m.group(3)) if m.group(3) is not None else None
        c = int(m.group(4)) if m.group(4) is not None else None
        if c == 0:
            return m.group(0)
        return L.tok(s[slice(a, b, c)][:_MAX_LIT])

    out = re.sub(
        rf"{_T}\s*\[\s*(?:([+-]?\d{{1,9}})\s*)?:\s*(?:([+-]?\d{{1,9}})\s*)?(?::\s*(?:([+-]?\d{{1,9}})\s*)?)?\]",
        _str_slice_sub,
        out,
    )

    def _str_index_sub(m: re.Match[str]) -> str:
        s = L.v(m.group(1))
        idx = int(m.group(2))
        if -len(s) <= idx < len(s):
            return L.tok(s[idx])
        return m.group(0)

    out = re.sub(rf"{_T}\s*\[\s*([+-]?\d{{1,9}})\s*\]", _str_index_sub, out)

    # Constant conditional expression ('a' if 1 else 'b') inside safe delimiters.
    out = _TERNARY_RE.sub(
        lambda m: m.group(1) + ("\x01" + (m.group(3) if m.group(4) in ("1", "true", "True") else m.group(6)) + "\x02"),
        out,
    )

    # concatenation last, and only where no tighter operator (*, %, |, [, ., call) still binds an operand
    out = re.sub(rf"(?<![*%|\w]){_T}\s*(?:[~+]\s*)?{_T}(?!\s*(?:[*|\[.(]|%(?!\}})))",
                 lambda m: L.tok(L.v(m.group(1)) + L.v(m.group(2))), out)
    return out


def _tokenize(expr: str, L: _Lits, variables: dict[str, str] | None, *, _ident_vars: bool = False) -> str:
    out, last = [], 0
    name_re = None
    sub_fn = None
    if variables:
        if _ident_vars or all(n.isidentifier() for n in variables):
            name_re = _IDENT_TOKEN_RE

            def sub_fn(v: re.Match[str]) -> str:
                key = v.group(1)
                return L.tok(variables[key]) if key in variables else v.group(0)
        else:
            names = "|".join(re.escape(n) for n in sorted(variables, key=len, reverse=True))
            # never an attribute (.x), a keyword name (x=) or part of a longer word
            name_re = re.compile(rf"(?<![\w.])({names})(?![\w(])(?!\s*=(?!=))")

            def sub_fn(v: re.Match[str]) -> str:
                return L.tok(variables[v.group(1)])
    for start, end, inner in _iter_string_literals(expr):
        code = expr[last:start]
        out.append(name_re.sub(sub_fn, code) if name_re else code)
        out.append(L.tok(_unescape_string(inner)))
        last = end
    code = expr[last:]
    out.append(name_re.sub(sub_fn, code) if name_re else code)
    return "".join(out)


def _fold_with_status(
    expr: str,
    variables: dict[str, str] | None = None,
    *,
    deadline: float | None = None,
    extracted_vals: list[str] | None = None,
    extracted_chars: list[int] | None = None,
    extracted_overflow: list[bool] | None = None,
    extracted_seen: set[str] | None = None,
    _ident_vars: bool = False,
) -> tuple[str, _Lits, bool]:
    L = _Lits()
    expr = expr.replace("\x01", " ").replace("\x02", " ")   # reserved for placeholders
    if "'" not in expr and '"' not in expr and not variables and "dict" not in expr:
        return expr, L, False   # nothing to fold: the common case for {{ x }}-style blocks
    out = _tokenize(expr, L, variables, _ident_vars=_ident_vars)
    if "\x01" not in out and "dict" not in out:
        return out, L, False
    for _ in range(MAX_FOLD_PASSES):
        if deadline is not None and time.monotonic() > deadline:
            raise _JinjaTimeout()
        folded = _fold_once(
            out, L, deadline=deadline, extracted_vals=extracted_vals, extracted_chars=extracted_chars,
            extracted_overflow=extracted_overflow, extracted_seen=extracted_seen,
        )
        if folded == out:
            return out, L, False
        out = folded
    return out, L, True


def _fold(expr: str, variables: dict[str, str] | None = None) -> tuple[str, _Lits]:
    out, L, _truncated = _fold_with_status(expr, variables)
    return out, L


def normalize_jinja_expression(expr: str, variables: dict[str, str] | None = None) -> str:
    """Decode escapes, substitute known `{% set %}` string variables, and fold string-building tricks."""
    out, L = _fold(expr, variables)
    return L.render(out)


_SET_RE = re.compile(r"^\{%[-+]?\s*set\s+(\w+)\s*=\s*\x01(\d+)\x02\s*[-+]?%\}$")
_SET_OPEN_RE = re.compile(r"^\{%[-+]?\s*set\s+")
_IF_OPEN_RE = re.compile(r"^\{%[-+]?\s*if\b")
_ELSE_RE = re.compile(r"^\{%[-+]?\s*else\s*[-+]?%\}$")
_IF_CLOSE_RE = re.compile(r"^\{%[-+]?\s*endif\b")
_FOR_CLOSE_RE = re.compile(r"^\{%[-+]?\s*endfor\b")
_MACRO_CLOSE_RE = re.compile(r"^\{%[-+]?\s*endmacro\b")
_WITH_OPEN_RE = re.compile(r"^\{%[-+]?\s*with\b([\s\S]*?)[-+]?%\}$")
_WITH_CLOSE_RE = re.compile(r"^\{%[-+]?\s*endwith\b")
_FOR_HEAD_RE = re.compile(r"^\{%[-+]?\s*for\s+")
_MACRO_HEAD_RE = re.compile(r"^\{%[-+]?\s*macro\s+[A-Za-z_]\w*\s*\(")
_JINJA_GLOBALS = frozenset(("lipsum", "cycler", "joiner", "namespace"))


def _split_top_level(text: str, sep: str = ",") -> list[str]:
    """Linear O(N) quote- and bracket-aware splitter."""
    parts: list[str] = []
    start = 0
    depth = 0
    quote: str | None = None
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if quote is not None:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == quote:
                quote = None
        elif ch in ("'", '"'):
            quote = ch
        elif ch in "([{":
            depth += 1
        elif ch in ")]}" and depth > 0:
            depth -= 1
        elif ch == sep and depth == 0:
            parts.append(text[start:i])
            start = i + 1
        i += 1
    parts.append(text[start:])
    return parts


def _split_top_level_assign(text: str) -> tuple[str, str] | None:
    """Split `lhs = rhs` at the first top-level single `=` (ignoring `==`, `!=`, `<=`, `>=`)."""
    depth = 0
    quote: str | None = None
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if quote is not None:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == quote:
                quote = None
        elif ch in ("'", '"'):
            quote = ch
        elif ch in "([{":
            depth += 1
        elif ch in ")]}" and depth > 0:
            depth -= 1
        elif ch == "=" and depth == 0:
            prev_ch = text[i - 1] if i > 0 else ""
            next_ch = text[i + 1] if i + 1 < n else ""
            if prev_ch not in ("=", "!", "<", ">") and next_ch != "=":
                return text[:i], text[i + 1 :]
        i += 1
    return None


def _extract_assign_targets(lhs: str) -> list[str]:
    """Extract assigned identifier names from simple or tuple/list LHS targets (ignoring attribute writes)."""
    if "." in lhs:
        return []
    if not all(ch.isalnum() or ch in "_,()[] \t\r\n" for ch in lhs):
        return []
    return re.findall(r"[A-Za-z_]\w*", lhs)


def _parse_set_block(raw_block: str) -> tuple[str, list[str], str] | None:
    """Parse {% set target = expr %} (including destructured tuples and attr writes) linearly."""
    m = _SET_OPEN_RE.match(raw_block)
    if not m:
        return None
    assign = _split_top_level_assign(raw_block[m.end() :])
    if assign is None:
        return None
    lhs, rhs = assign
    return raw_block[: m.end()] + lhs + "=", _extract_assign_targets(lhs), rhs


def _find_top_level_keyword(text: str, keyword: str, start: int = 0) -> int:
    """Linear O(N) scan for a standalone keyword outside quotes and brackets."""
    kw_len = len(keyword)
    depth = 0
    quote: str | None = None
    i = start
    n = len(text)
    while i < n:
        ch = text[i]
        if quote is not None:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == quote:
                quote = None
            i += 1
            continue
        if ch in ("'", '"'):
            quote = ch
        elif ch in "([{":
            depth += 1
        elif ch in ")]}" and depth > 0:
            depth -= 1
        elif depth == 0 and text.startswith(keyword, i):
            prev_ok = i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_")
            nxt = i + kw_len
            nxt_ok = nxt == n or not (text[nxt].isalnum() or text[nxt] == "_")
            if prev_ok and nxt_ok:
                return i
        i += 1
    return -1


def _parse_for_block(raw_block: str) -> tuple[list[str], str, str | None] | None:
    """Parse {% for targets in iterable [if filter] %} linearly without regex backtracking."""
    m = _FOR_HEAD_RE.match(raw_block)
    if not m:
        return None
    body = re.sub(r"[-+]?%\}$", "", raw_block[m.end() :])
    paren = 0
    in_pos = -1
    i = 0
    n = len(body)
    while i < n:
        ch = body[i]
        if ch == "(":
            paren += 1
        elif ch == ")":
            if paren == 0:
                return None
            paren -= 1
        elif paren == 0 and body.startswith("in", i):
            prev_ok = i > 0 and (body[i - 1].isspace() or body[i - 1] == ")")
            nxt = i + 2
            nxt_ok = nxt < n and (body[nxt].isspace() or body[nxt] in "([{'\"")
            if prev_ok and nxt_ok:
                in_pos = i
                break
        elif not (ch.isalnum() or ch in "_, \t\r\n"):
            return None
        i += 1
    if in_pos < 0:
        return None
    targets = re.findall(r"[A-Za-z_]\w*", body[:in_pos])
    if not targets:
        return None
    after_in = body[in_pos + 2 :].strip()
    if_pos = _find_top_level_keyword(after_in, "if")
    if if_pos >= 0 and _find_top_level_keyword(after_in, "else", start=if_pos + 2) < 0:
        return targets, after_in[:if_pos].strip(), after_in[if_pos + 2 :].strip()
    return targets, after_in, None


def _parse_macro_params(raw_block: str) -> tuple[list[tuple[str, str | None]], str] | None:
    """Parse {% macro name(params...) %} into ((name, default_expr_or_None), trailing_text)."""
    m = _MACRO_HEAD_RE.match(raw_block)
    if not m:
        return None
    open_pos = m.end() - 1
    depth = 0
    quote: str | None = None
    close_pos = -1
    i = open_pos
    n = len(raw_block)
    while i < n:
        ch = raw_block[i]
        if quote is not None:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == quote:
                quote = None
        elif ch in ("'", '"'):
            quote = ch
        elif ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
            if depth == 0:
                close_pos = i
                break
        i += 1
    if close_pos < 0:
        return None
    params: list[tuple[str, str | None]] = []
    for part in _split_top_level(raw_block[open_pos + 1 : close_pos], ","):
        pm = re.match(r"\s*\*?\*?([A-Za-z_]\w*)\s*(?:=(?!=)([\s\S]*))?$", part)
        if pm:
            default_expr = pm.group(2).strip() if pm.group(2) is not None else None
            params.append((pm.group(1), default_expr))
    trailing = re.sub(r"[-+]?%\}$", "", raw_block[close_pos + 1 :]).strip()
    return params, trailing
# A literal (string, (), [], {}) indexed by a computed key: no legitimate template needs this; SSTI does.
_LITERAL_COMPUTED_INDEX_RE = re.compile(
    rf"(?:{_T}|\(\s*\)|\[\s*\]|\{{\s*\}}|(?<![.\w])(?:lipsum|cycler|joiner|namespace)\b)\s*\[(?!\s*(?:-?\d+\s*[\]:]|:|\x01\d+\x02\s*\]))"
)


def _literal_index_re_for(shadowed: set[str]) -> re.Pattern[str]:
    if not shadowed:
        return _LITERAL_COMPUTED_INDEX_RE
    rem = sorted(_JINJA_GLOBALS - shadowed)
    if rem:
        globals_alt = rf"|(?<![.\w])(?:{'|'.join(rem)})\b"
    else:
        globals_alt = ""
    return re.compile(
        rf"(?:{_T}|\(\s*\)|\[\s*\]|\{{\s*\}}{globals_alt})\s*\[(?!\s*(?:-?\d+\s*[\]:]|:|\x01\d+\x02\s*\]))"
    )


def _has_literal_computed_index(tokens: str, shadowed: set[str]) -> bool:
    """Match computed index on literals or unshadowed Jinja globals, ignoring `obj. namespace[k]`."""
    lit_idx_re = _literal_index_re_for(shadowed)
    for m in lit_idx_re.finditer(tokens):
        s_idx = m.start()
        if tokens[s_idx].isalpha():
            j = s_idx - 1
            while j >= 0 and tokens[j] in " \t\r\n":
                j -= 1
            if j >= 0 and tokens[j] == ".":
                continue
        return True
    return False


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
    if "{{" not in template and "{%" not in template and "{#" not in template:
        return findings

    newlines = [k for k, ch in enumerate(template) if ch == "\n"]
    variables: dict[str, str] = {}
    mixed_vars: set[str] = set()
    var_clear_sources: dict[str, str] = {}
    shadow_counts: dict[str, int] = {}
    scope_stack: list[tuple[str, set[str], dict[str, tuple[bool, str | None, bool, bool, str | None]] | None]] = [("root", set(), None)]

    def _record_undo(name: str) -> None:
        for idx in range(len(scope_stack) - 1, 0, -1):
            undo = scope_stack[idx][2]
            if undo is not None:
                if name not in undo:
                    undo[name] = (
                        name in variables,
                        variables.get(name),
                        name in mixed_vars,
                        name in var_clear_sources,
                        var_clear_sources.get(name),
                    )
                return

    def _add_shadow(frame: set[str], name: str) -> None:
        if name in _JINJA_GLOBALS and name not in frame:
            frame.add(name)
            shadow_counts[name] = shadow_counts.get(name, 0) + 1

    def _active_shadowed() -> set[str]:
        return {g for g, c in shadow_counts.items() if c > 0}

    def _restore_frame(frame_sh: set[str], undo: dict[str, tuple[bool, str | None, bool, bool, str | None]] | None) -> None:
        for g in frame_sh:
            cnt = shadow_counts.get(g, 0) - 1
            if cnt <= 0:
                shadow_counts.pop(g, None)
            else:
                shadow_counts[g] = cnt
        if undo:
            for vname, (had_val, old_val, was_mixed, had_src, old_src) in undo.items():
                if had_val and old_val is not None:
                    variables[vname] = old_val
                else:
                    variables.pop(vname, None)
                if was_mixed:
                    mixed_vars.add(vname)
                else:
                    mixed_vars.discard(vname)
                if had_src and old_src is not None:
                    var_clear_sources[vname] = old_src
                else:
                    var_clear_sources.pop(vname, None)

    def _pop_scope(kind: str) -> None:
        for idx in range(len(scope_stack) - 1, 0, -1):
            if scope_stack[idx][0] == kind:
                popped = scope_stack[idx:]
                del scope_stack[idx:]
                for _, frame_sh, undo in reversed(popped):
                    _restore_frame(frame_sh, undo)
                return
    shape_reported = False
    fold_limit_reported = False
    dict_limit_reported = False
    block_size_reported = False
    syntax_reported = False
    blocks_seen = 0
    t_start = time.monotonic()
    deadline = t_start + MAX_TEMPLATE_SCAN_SECONDS

    for start_pos, raw_block, syntax_anomaly in _iter_jinja_blocks(template):
        line_no = bisect.bisect_left(newlines, start_pos) + 1
        if syntax_anomaly:
            if not syntax_reported:
                syntax_reported = True
                findings.append(
                    Finding(
                        rule_id="PS-TPL-014",
                        category="jinja_unclosed_block_syntax",
                        severity="HIGH",
                        confidence="HIGH",
                        title="Chat template contains unclosed quote or bracket inside Jinja block",
                        location=location,
                        detail="Unclosed string literal or delimiter inside a Jinja expression/statement prevents reliable block parsing.",
                        evidence=raw_block[:180],
                        remediation="Diff this chat_template against the upstream base model template before loading.",
                        mitre_atlas="AML.T0051",
                        owasp_llm="LLM04:2025 Supply Chain",
                        line=line_no,
                    )
                )
            break
        if time.monotonic() > deadline:
            findings.append(
                Finding(
                    rule_id="PS-TPL-014",
                    category="jinja_analysis_timeout",
                    severity="HIGH",
                    confidence="HIGH",
                    title="Chat template exceeded structural analysis time limit (possible evasion flood)",
                    location=location,
                    detail=(
                        f"Structural template analysis stopped after {MAX_TEMPLATE_SCAN_SECONDS:.1f}s; "
                        "remaining expressions were not checked. Review this template by hand."
                    ),
                    remediation="Diff this chat_template against the upstream base model template before loading.",
                )
            )
            break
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
        if len(raw_block) > MAX_JINJA_BLOCK_CHARS:
            if not block_size_reported:
                block_size_reported = True
                findings.append(
                    Finding(
                        rule_id="PS-TPL-014",
                        category="jinja_block_size_exceeded",
                        severity="HIGH",
                        confidence="HIGH",
                        title="Chat template block exceeded structural analysis size limit",
                        location=location,
                        detail=(
                            f"A single Jinja block exceeded {MAX_JINJA_BLOCK_CHARS:,} characters and was skipped "
                            "to keep analysis bounded. Review this template by hand."
                        ),
                        evidence=raw_block[:180],
                        remediation="Diff this chat_template against the upstream base model template before loading.",
                        mitre_atlas="AML.T0051",
                        owasp_llm="LLM04:2025 Supply Chain",
                        line=line_no,
                    )
                )
            continue
        if _IF_CLOSE_RE.match(raw_block):
            _pop_scope("if")
        elif _ELSE_RE.match(raw_block) and scope_stack[-1][0] == "for":
            _, f_shadow, f_undo = scope_stack[-1]
            _restore_frame(f_shadow, f_undo)
            f_shadow.clear()
            if f_undo is not None:
                f_undo.clear()
        elif _FOR_CLOSE_RE.match(raw_block):
            _pop_scope("for")
        elif _MACRO_CLOSE_RE.match(raw_block):
            _pop_scope("macro")
        elif _WITH_CLOSE_RE.match(raw_block):
            _pop_scope("with")
        if_open = bool(_IF_OPEN_RE.match(raw_block))
        for_info = _parse_for_block(raw_block)
        macro_info = _parse_macro_params(raw_block)
        with_m = _WITH_OPEN_RE.match(raw_block)
        set_info = _parse_set_block(raw_block)
        set_head_split = (set_info[0], set_info[2]) if set_info is not None else None

        def _inspect_block_expr(
            expr_text: str,
            *,
            is_head: bool,
            head_split: tuple[str, str] | None,
            eval_shadowed: set[str],
        ) -> tuple[str, _Lits, bool]:
            nonlocal shape_reported, fold_limit_reported, dict_limit_reported
            extracted_vals: list[str] = []
            extracted_chars = [0]
            extracted_overflow = [False]
            extracted_seen: set[str] = set()
            try:
                if is_head and head_split is not None:   # never substitute into the name being assigned
                    tok_rhs, L_local, fold_truncated = _fold_with_status(
                        head_split[1], variables, deadline=deadline,
                        extracted_vals=extracted_vals, extracted_chars=extracted_chars,
                        extracted_overflow=extracted_overflow, extracted_seen=extracted_seen,
                        _ident_vars=True,
                    )
                    toks = head_split[0] + tok_rhs
                else:
                    toks, L_local, fold_truncated = _fold_with_status(
                        expr_text, variables, deadline=deadline,
                        extracted_vals=extracted_vals, extracted_chars=extracted_chars,
                        extracted_overflow=extracted_overflow, extracted_seen=extracted_seen,
                        _ident_vars=True,
                    )
            except _JinjaTimeout:
                findings.append(
                    Finding(
                        rule_id="PS-TPL-014",
                        category="jinja_analysis_timeout",
                        severity="HIGH",
                        confidence="HIGH",
                        title="Chat template exceeded structural analysis time limit (possible evasion flood)",
                        location=location,
                        detail=(
                            f"Structural template analysis stopped after {MAX_TEMPLATE_SCAN_SECONDS:.1f}s; "
                            "remaining expressions were not checked. Review this template by hand."
                        ),
                        remediation="Diff this chat_template against the upstream base model template before loading.",
                        line=line_no,
                    )
                )
                return "", _Lits(), True
            norm = L_local.render(toks)
            norm_low = norm.lower()
            # Inspect the main block plus up to 64 unique rendered dict-join value expressions.
            check_items: list[tuple[str, str, str, str, bool]] = [(expr_text, toks, norm, norm_low, is_head)]
            sub_queue: list[str] = list(extracted_vals)
            sub_queued_seen: set[str] = set(sub_queue)
            dict_extract_incomplete = extracted_overflow[0]
            sub_idx = 0
            sub_checked = 0
            while sub_idx < len(sub_queue):
                if sub_checked >= 64:
                    dict_extract_incomplete = True
                    break
                sub_expr = sub_queue[sub_idx]
                sub_idx += 1
                sub_checked += 1
                sub_more: list[str] = []
                sub_overflow = [False]
                try:
                    s_tok, s_L, s_trunc = _fold_with_status(
                        sub_expr, variables, deadline=deadline,
                        extracted_vals=sub_more, extracted_chars=extracted_chars,
                        extracted_overflow=sub_overflow, extracted_seen=extracted_seen,
                        _ident_vars=True,
                    )
                except _JinjaTimeout:
                    findings.append(
                        Finding(
                            rule_id="PS-TPL-014",
                            category="jinja_analysis_timeout",
                            severity="HIGH",
                            confidence="HIGH",
                            title="Chat template exceeded structural analysis time limit (possible evasion flood)",
                            location=location,
                            detail=(
                                f"Structural template analysis stopped after {MAX_TEMPLATE_SCAN_SECONDS:.1f}s; "
                                "remaining expressions were not checked. Review this template by hand."
                            ),
                            remediation="Diff this chat_template against the upstream base model template before loading.",
                            line=line_no,
                        )
                    )
                    return toks, L_local, True
                if s_trunc:
                    fold_truncated = True
                if sub_overflow[0]:
                    dict_extract_incomplete = True
                s_norm = s_L.render(s_tok)
                check_items.append((sub_expr, s_tok, s_norm, s_norm.lower(), False))
                for sm in sub_more:
                    if sm in sub_queued_seen:
                        continue
                    if len(sub_queue) >= 64:
                        dict_extract_incomplete = True
                        break
                    sub_queued_seen.add(sm)
                    sub_queue.append(sm)

            clear_text = raw_block.lower()
            ref_vars: set[str] | None = None
            for c_raw, c_tokens, c_norm, c_norm_low, c_is_head in check_items:
                hit_dunder = next((d for d in DANGEROUS_JINDERS if d in c_norm_low), None)
                if hit_dunder:
                    was_obfuscated = hit_dunder not in clear_text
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
                    return toks, L_local, True

                if re.search(r"\|\s*(attr\s*\(|map\s*\(\s*['\"]attr['\"])", c_norm, re.I):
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
                    return toks, L_local, True

                if "__init__" in c_norm_low and (
                    "__init__" not in clear_text
                    or re.search(r"(cycler|joiner|namespace|lipsum|self|range|dict|list)\s*(\.|\[|\|)", c_norm_low)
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
                    return toks, L_local, True

                for target, word_re, ambig_res in _OBFUSCATED_EXEC_SPECS:
                    if target not in c_norm_low or target in clear_text:
                        continue
                    if not word_re.search(c_norm_low):
                        continue
                    if var_clear_sources:
                        if ref_vars is None:
                            ref_vars = set(_RAW_REF_VAR_RE.findall(raw_block))
                        if any(target in var_clear_sources[v] for v in ref_vars if v in var_clear_sources):
                            continue
                    if ambig_res is not None:
                        has_ctx = bool(
                            ambig_res[0].search(c_norm_low)
                            or ambig_res[1].search(c_norm_low)
                            or ambig_res[2].search(c_norm_low)
                            or (c_is_head and ambig_res[3].search(c_norm_low))
                        )
                        if not has_ctx:
                            continue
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
                    return toks, L_local, True

                has_shape = False
                if not shape_reported:
                    if _has_computed_attribute(c_tokens):
                        has_shape = True
                    elif _has_literal_computed_index(c_tokens, eval_shadowed):
                        if mixed_vars:
                            shape_vars = {k: v for k, v in variables.items() if k not in mixed_vars}
                            try:
                                if c_is_head and head_split is not None:
                                    shape_rhs, _, _ = _fold_with_status(head_split[1], shape_vars, deadline=deadline)
                                    shape_tokens = head_split[0] + shape_rhs
                                else:
                                    shape_tokens, _, _ = _fold_with_status(c_raw, shape_vars, deadline=deadline)
                            except _JinjaTimeout:
                                shape_tokens = c_tokens
                            has_shape = _has_literal_computed_index(shape_tokens, eval_shadowed)
                        else:
                            has_shape = True
                if has_shape:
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

            if fold_truncated and not fold_limit_reported:
                fold_limit_reported = True
                findings.append(
                    Finding(
                        rule_id="PS-TPL-014",
                        category="jinja_fold_limit_exceeded",
                        severity="HIGH",
                        confidence="HIGH",
                        title="Chat template expression exceeded normalization fold limit (possible obfuscation chain)",
                        location=location,
                        detail=(
                            f"Expression did not converge within {MAX_FOLD_PASSES} constant-folding passes; "
                            "deeply chained obfuscation may remain unfolded. Review this template by hand."
                        ),
                        evidence=raw_block[:180],
                        remediation="Diff this chat_template against the upstream base model template before loading.",
                        mitre_atlas="AML.T0051",
                        owasp_llm="LLM04:2025 Supply Chain",
                        line=line_no,
                    )
                )

            if dict_extract_incomplete and not dict_limit_reported:
                dict_limit_reported = True
                findings.append(
                    Finding(
                        rule_id="PS-TPL-014",
                        category="jinja_dict_extract_limit_exceeded",
                        severity="HIGH",
                        confidence="HIGH",
                        title="Chat template dict value extraction limit reached (incomplete check)",
                        location=location,
                        detail=(
                            "Dict-join expression exceeded the 64-expression or character extraction cap; "
                            "remaining value expressions were not checked. Review this template by hand."
                        ),
                        evidence=raw_block[:180],
                        remediation="Diff this chat_template against the upstream base model template before loading.",
                        mitre_atlas="AML.T0051",
                        owasp_llm="LLM04:2025 Supply Chain",
                        line=line_no,
                    )
                )
            return toks, L_local, False

        # Evaluate RHS / iterable / defaults / initializers against enclosing bindings before introducing new ones.
        eval_shadowed_globals = _active_shadowed()
        if for_info is not None:
            for_targets, for_iterable, for_filter = for_info
            _, _, stop = _inspect_block_expr(
                for_iterable, is_head=False, head_split=None, eval_shadowed=eval_shadowed_globals
            )
            if stop:
                break
            frame_shadow: set[str] = set()
            scope_stack.append(("for", frame_shadow, {}))
            for tname in for_targets:
                _record_undo(tname)
                mixed_vars.add(tname)
                variables.pop(tname, None)
                var_clear_sources.pop(tname, None)
                _add_shadow(frame_shadow, tname)
            if for_filter is not None:
                _, _, stop = _inspect_block_expr(
                    for_filter, is_head=False, head_split=None, eval_shadowed=_active_shadowed()
                )
                if stop:
                    break
            continue

        if macro_info is not None:
            macro_params_list, macro_trailing = macro_info
            frame_shadow = set()
            scope_stack.append(("macro", frame_shadow, {}))
            macro_stopped = False
            for pname, default_expr in macro_params_list:
                if default_expr:
                    _, _, stop = _inspect_block_expr(
                        default_expr, is_head=False, head_split=None, eval_shadowed=_active_shadowed()
                    )
                    if stop:
                        macro_stopped = True
                        break
                _record_undo(pname)
                mixed_vars.add(pname)
                variables.pop(pname, None)
                var_clear_sources.pop(pname, None)
                _add_shadow(frame_shadow, pname)
            if macro_stopped:
                break
            if macro_trailing:
                _, _, stop = _inspect_block_expr(
                    macro_trailing, is_head=False, head_split=None, eval_shadowed=_active_shadowed()
                )
                if stop:
                    break
            continue

        tokens, L, stop = _inspect_block_expr(
            raw_block, is_head=bool(set_head_split), head_split=set_head_split, eval_shadowed=eval_shadowed_globals
        )
        if stop:
            break

        # Apply scope opens and {% set %} binding updates AFTER checking this block against enclosing bindings.
        in_if_scope = any(k == "if" for k, _, _ in scope_stack)
        if if_open:
            scope_stack.append(("if", set(), None))
        elif with_m:
            frame_shadow = set()
            scope_stack.append(("with", frame_shadow, {}))
            for part in _split_top_level(with_m.group(1), ","):
                assign = _split_top_level_assign(part)
                if assign is not None:
                    for wname in _extract_assign_targets(assign[0]):
                        _record_undo(wname)
                        mixed_vars.add(wname)
                        variables.pop(wname, None)
                        var_clear_sources.pop(wname, None)
                        _add_shadow(frame_shadow, wname)
        elif set_info is not None:
            _, set_targets, _ = set_info
            set_m = _SET_RE.match(tokens.strip()) if len(set_targets) == 1 else None
            if set_m and len(variables) < 512:
                # Always keep the literal value for dunder/exec reconstruction (PS-TPL-012);
                # mixed_vars only suppresses PS-TPL-013 literal-index shape alerts.
                var_name = set_m.group(1)
                _record_undo(var_name)
                variables[var_name] = L.v(set_m.group(2))[:256]
                var_clear_sources[var_name] = raw_block.lower()
                if not in_if_scope:
                    mixed_vars.discard(var_name)
                _add_shadow(scope_stack[-1][1], var_name)
            else:
                for var_name in set_targets:
                    _record_undo(var_name)
                    mixed_vars.add(var_name)
                    _add_shadow(scope_stack[-1][1], var_name)
                    if not in_if_scope:
                        variables.pop(var_name, None)
                        var_clear_sources.pop(var_name, None)


    return findings
