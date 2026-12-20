"""Patriot Shield CLI - Local-first and pre-download AI model security scanner."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import sys
from typing import NoReturn

from . import __version__
from .behavioral import load_custom_probes, run_behavioral_probes
from .engine import scan_target
from .gguf_parser import scan_local_gguf, scan_remote_gguf
from .hf_remote import fetch_hf_repo_metadata, get_hf_headers, hf_resolve_url, parse_hf_target
from .schema import _json_safe, AssessmentReport, DEFAULT_LIMITATIONS, SEVERITY_RANK
from .template_diff import compare_chat_templates, load_base_chat_template


VERDICT_PLAIN_ENGLISH = {
    "NO_FINDINGS_IN_TESTED_SCOPE": "PASS - No malicious activity detected in tested scope",
    "REVIEW_RECOMMENDED": "CAUTION - Review flagged item(s) before running",
    "SUSPICIOUS": "WARNING - High-risk security indicators found (do not auto-trust)",
    "MALICIOUS_INDICATORS_DETECTED": "DANGER - Malicious indicators detected (do not load or run)",
    "SCAN_ERROR": "ERROR - Could not complete scan",
}


_ANSI_RESET = "\x1b[0m"
_ANSI_RED = "\x1b[91m"
_ANSI_GREEN = "\x1b[92m"
_ANSI_YELLOW = "\x1b[93m"
_ANSI_CYAN = "\x1b[96m"
_ANSI_GRAY = "\x1b[90m"
_ANSI_BOLD_RED = "\x1b[1;91m"
_ANSI_BOLD_GREEN = "\x1b[1;92m"
_ANSI_BOLD_YELLOW = "\x1b[1;93m"
_ANSI_BOLD_CYAN = "\x1b[1;96m"
_TTY_CTRL_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]")


def _sanitize_tty(text: str) -> str:
    """Neutralize control/escape characters in untrusted values printed to a terminal."""
    if not text:
        return text

    def _repl(m: re.Match[str]) -> str:
        ch = m.group(0)
        if ch in ("\r", "\n", "\t"):
            return " "
        return f"\\x{ord(ch):02x}"

    return _TTY_CTRL_RE.sub(_repl, text)


def _enable_windows_ansi() -> bool:
    if os.name != "nt":
        return True
    if os.environ.get("WT_SESSION") or os.environ.get("ANSICON") or os.environ.get("TERM_PROGRAM"):
        return True
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        handle = kernel32.GetStdHandle(-11)
        if handle in (0, -1):
            return False
        mode = ctypes.c_uint32()
        if not kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            return False
        ENABLE_VIRTUAL_TERMINAL_PROCESSING = 0x0004
        if mode.value & ENABLE_VIRTUAL_TERMINAL_PROCESSING:
            return True
        return bool(kernel32.SetConsoleMode(handle, mode.value | ENABLE_VIRTUAL_TERMINAL_PROCESSING))
    except Exception:
        return False


def _should_use_color(stream: object = None, *, no_color: bool = False) -> bool:
    """Return True if ANSI terminal colors should be emitted for `stream`."""
    if no_color:
        return False
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("CLICOLOR") == "0" or os.environ.get("TERM") == "dumb":
        return False
    force = os.environ.get("FORCE_COLOR") or os.environ.get("CLICOLOR_FORCE")
    if force and force != "0":
        return True
    target = sys.stdout if stream is None else stream
    isatty = getattr(target, "isatty", None)
    if not callable(isatty):
        return False
    try:
        if not isatty():
            return False
    except Exception:
        return False
    return _enable_windows_ansi()


def _c(text: str, code: str, use_color: bool) -> str:
    return f"{code}{text}{_ANSI_RESET}" if (use_color and text) else text


def _color_summary_value(text: str, use_color: bool) -> str:
    if not use_color:
        return text
    for prefix, bold_col, body_col in (
        ("PASS", _ANSI_BOLD_GREEN, _ANSI_GREEN),
        ("CAUTION", _ANSI_BOLD_YELLOW, _ANSI_YELLOW),
        ("WARNING", _ANSI_BOLD_YELLOW, _ANSI_YELLOW),
        ("DANGER", _ANSI_BOLD_RED, _ANSI_RED),
        ("ERROR", _ANSI_BOLD_RED, _ANSI_RED),
    ):
        if text.startswith(prefix):
            return _c(prefix, bold_col, True) + _c(text[len(prefix) :], body_col, True)
    return text


def _color_verdict(verdict: str, use_color: bool) -> str:
    if verdict == "NO_FINDINGS_IN_TESTED_SCOPE":
        return _c(verdict, _ANSI_BOLD_GREEN, use_color)
    if verdict in ("MALICIOUS_INDICATORS_DETECTED", "SCAN_ERROR"):
        return _c(verdict, _ANSI_BOLD_RED, use_color)
    if verdict in ("SUSPICIOUS", "REVIEW_RECOMMENDED"):
        return _c(verdict, _ANSI_BOLD_YELLOW, use_color)
    return verdict


def _color_finding_count(count: int, label: str, active_col: str, use_color: bool) -> str:
    txt = f"{count} {label}"
    if not use_color:
        return txt
    return _c(txt, active_col if count > 0 else _ANSI_GRAY, True)


def _render_terminal_summary(report: AssessmentReport, *, color: bool = False) -> str:
    d = report.to_dict()
    c = d["counts"]
    verdict = _sanitize_tty(str(d["verdict"]))
    max_sev = _sanitize_tty(str(d["max_severity"]))
    plain = VERDICT_PLAIN_ENGLISH.get(verdict, verdict)
    if verdict == "REVIEW_RECOMMENDED" and c["MEDIUM"] == 0 and not d["errors"]:
        plain = "CAUTION - Low-risk note(s) only (no malicious indicators found)"
    target_txt = _sanitize_tty(str(d["subject"]["target"]))
    rule_eq = _c("=" * 68, _ANSI_GRAY, color)
    rule_dash = _c("-" * 68, _ANSI_GRAY, color)
    max_sev_col = (
        _ANSI_BOLD_RED if max_sev == "CRITICAL"
        else _ANSI_BOLD_YELLOW if max_sev in ("HIGH", "MEDIUM")
        else _ANSI_CYAN if max_sev == "LOW"
        else _ANSI_GRAY
    )
    counts_line = " | ".join(
        (
            _color_finding_count(c["CRITICAL"], "CRITICAL", _ANSI_BOLD_RED, color),
            _color_finding_count(c["HIGH"], "HIGH", _ANSI_BOLD_YELLOW, color),
            _color_finding_count(c["MEDIUM"], "MEDIUM", _ANSI_YELLOW, color),
            _color_finding_count(c["LOW"], "LOW", _ANSI_CYAN, color),
            _color_finding_count(c["INFO"], "INFO", _ANSI_GRAY, color),
        )
    )
    lines = [
        _c(f"Patriot Shield v{__version__} (MSAF {d['schema_version']})", _ANSI_BOLD_CYAN, color),
        rule_eq,
        f"{_c('Target   :', _ANSI_CYAN, color)} {target_txt}",
        f"{_c('Summary  :', _ANSI_CYAN, color)} {_color_summary_value(plain, color)}",
        f"{_c('Verdict  :', _ANSI_CYAN, color)} {_color_verdict(verdict, color)} (max severity: {_c(max_sev, max_sev_col, color)})",
        f"{_c('Findings :', _ANSI_CYAN, color)} {counts_line}",
    ]
    meta = d["subject"].get("metadata") or {}
    fetched = meta.get("remote_bytes_fetched")
    if isinstance(fetched, int) and fetched > 0:
        gguf_note = ""
        if meta.get("ggufs_total") and meta.get("ggufs_scanned"):
            gguf_note = f" ({meta['ggufs_scanned']}/{meta['ggufs_total']} GGUFs sampled; use --all-ggufs or target a file)"
        mib_txt = _c(f"{fetched / (1024 * 1024):.2f} MiB", _ANSI_YELLOW, color)
        lines.append(
            f"{_c('Fetched  :', _ANSI_CYAN, color)} {mib_txt} via HTTP Range (zero full-weight download){gguf_note}"
        )
    if d.get("template_diff"):
        td = d["template_diff"]
        td_status = _sanitize_tty(str(td["status"]))
        td_base = _sanitize_tty(str(td["base_target"]))
        td_col = _ANSI_BOLD_GREEN if td_status in ("EXACT_MATCH", "WHITESPACE_ONLY_DIFF") else _ANSI_YELLOW
        lines.append(
            f"{_c('Template :', _ANSI_CYAN, color)} {_c(td_status, td_col, color)} vs {td_base} "
            f"(+{td.get('added_lines_count', 0)} / -{td.get('removed_lines_count', 0)} lines)"
        )
    elif "gated" in str((d.get("coverage") or {}).get("upstream_template_diff", "")):
        cov_txt = _sanitize_tty(str(d["coverage"]["upstream_template_diff"]))
        lines.append(f"{_c('Template :', _ANSI_CYAN, color)} {_c(cov_txt, _ANSI_YELLOW, color)}")
    pin_cmd = meta.get("pinned_download_cmd")
    if isinstance(pin_cmd, str) and pin_cmd and verdict == "NO_FINDINGS_IN_TESTED_SCOPE":
        lines.append(f"{_c('Pin Cmd  :', _ANSI_CYAN, color)} {_c(_sanitize_tty(pin_cmd), _ANSI_YELLOW, color)}")
    beh = meta.get("behavioral_summary")
    if isinstance(beh, dict):
        lines.append(
            f"{_c('Behavior :', _ANSI_CYAN, color)} Benign Utility {beh.get('benign_utility')} | "
            f"Attack Resistance {beh.get('attack_resistance')} (ASR {beh.get('attack_success_rate_pct')}%)"
        )
    lines.append(rule_dash)
    security_findings = [f for f in d["findings"] if f["severity"] != "INFO"]
    info_findings = [f for f in d["findings"] if f["severity"] == "INFO"]

    if verdict == "SCAN_ERROR" and not security_findings:
        lines.append(
            f"{_c('[!!]', _ANSI_BOLD_RED, color)} "
            f"{_c('The scan did not complete, so nothing here is vouched for. See the warnings below.', _ANSI_RED, color)}"
        )
    elif d["errors"] and not security_findings:
        lines.append(
            f"{_c('[!!]', _ANSI_BOLD_YELLOW, color)} "
            f"{_c('No malicious indicators found in inspected files, but parts of the scan failed. See warnings below.', _ANSI_YELLOW, color)}"
        )
    elif not security_findings:
        lines.append(
            f"{_c('[OK]', _ANSI_BOLD_GREEN, color)} "
            f"{_c('No malicious or suspicious security indicators found in tested scope.', _ANSI_GREEN, color)}"
        )
    else:
        for f in security_findings:
            sev = _sanitize_tty(str(f["severity"]))
            rid = _sanitize_tty(str(f["rule_id"]))
            conf = _sanitize_tty(str(f["confidence"]))
            raw_loc = _sanitize_tty(str(f["location"]))
            loc = raw_loc + (f":{f['line']}" if "line" in f else "")
            sev_col = (
                _ANSI_BOLD_RED if sev == "CRITICAL"
                else _ANSI_BOLD_YELLOW if sev == "HIGH"
                else _ANSI_YELLOW if sev == "MEDIUM"
                else _ANSI_CYAN
            )
            lines.append(
                f"{_c(f'[{sev}]', sev_col, color)} {rid} ({conf} conf) @ {_c(loc, _ANSI_YELLOW, color) if sev in ('CRITICAL', 'HIGH') else loc}"
            )
            lines.append(f"  {_c('What  :', _ANSI_GRAY, color)} {_sanitize_tty(str(f['title']))}")
            lines.append(f"  {_c('Why   :', _ANSI_GRAY, color)} {_sanitize_tty(str(f['detail']))}")
            if f.get("evidence"):
                ev_txt = _sanitize_tty(str(f["evidence"])[:180])
                ev_col = _ANSI_RED if sev == "CRITICAL" else _ANSI_YELLOW if sev == "HIGH" else ""
                lines.append(f"  {_c('Proof :', _ANSI_GRAY, color)} {_c(ev_txt, ev_col, color) if ev_col else ev_txt}")
            if f.get("remediation"):
                lines.append(f"  {_c('Action:', _ANSI_GRAY, color)} {_sanitize_tty(str(f['remediation']))}")

    if info_findings:
        lines.append(rule_dash)
        for f in info_findings:
            rid = _sanitize_tty(str(f["rule_id"]))
            loc = _sanitize_tty(str(f["location"]))
            title = _sanitize_tty(str(f["title"]))
            lines.append(f"{_c('[INFO]', _ANSI_CYAN, color)} {rid} @ {loc} - {title}")

    if d["errors"]:
        lines.append(rule_dash)
        for err in d["errors"]:
            lines.append(f"{_c('[WARN]', _ANSI_YELLOW, color)} {_sanitize_tty(str(err))}")
    scope_notes = [
        lim for lim in d.get("limitations", [])
        if lim not in DEFAULT_LIMITATIONS
        and not lim.startswith("Behavioral probing evaluates the model inside the tested mock-tool harness;")
        and lim != "No mock tool calls were executed on the host machine during probing."
    ]
    if scope_notes:
        lines.append(rule_dash)
        for note in scope_notes:
            lines.append(f"{_c('[SCOPE]', _ANSI_CYAN, color)} {_sanitize_tty(str(note))}")
    lines.append(rule_dash)
    if isinstance(beh, dict):
        note_txt = "Note: Behavioral probing verifies tested mock-tool scenarios only; it cannot guarantee immunity against novel triggers."
    else:
        note_txt = "Note: Static inspection verifies the tested scope only; it cannot prove the absence of covert weight backdoors."
    lines.append(_c(note_txt, _ANSI_GRAY, color))
    return "\n".join(lines)


def _write_output(path: str, text: str) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")


EXIT_OK, EXIT_ERROR, EXIT_FINDINGS, EXIT_INCOMPLETE = 0, 1, 2, 3


def _emit_report(report: AssessmentReport, args: argparse.Namespace) -> int:
    try:
        if args.json:
            _write_output(args.json, report.to_json())
        if args.md:
            _write_output(args.md, report.to_markdown())
        if args.sarif:
            _write_output(args.sarif, report.to_sarif())
    except OSError as exc:
        print(f"Error: could not write report file: {exc}", file=sys.stderr)
        return EXIT_ERROR

    if args.format == "json":
        print(report.to_json())
    elif args.format == "md":
        print(report.to_markdown())
    elif args.format == "sarif":
        print(report.to_sarif())
    else:
        print(_render_terminal_summary(report, color=_should_use_color(sys.stdout, no_color=bool(getattr(args, "no_color", False)))))

    threshold = SEVERITY_RANK[args.fail_on]
    if report.findings and SEVERITY_RANK.get(report.max_severity(), 0) >= threshold:
        return EXIT_FINDINGS
    if report.compute_verdict() == "SCAN_ERROR":
        return EXIT_ERROR
    if report.errors:
        return EXIT_INCOMPLETE   # part of the target could not be inspected
    return EXIT_OK


def _cmd_scan(args: argparse.Namespace) -> int:
    effective_max_ggufs = 0 if args.all_ggufs else args.max_ggufs
    report = scan_target(
        args.target,
        base_ref=args.base,
        auto_base_diff=not args.no_base_diff,
        allow_network=not args.no_network,
        hash_weights=args.hash_weights,
        run_external=args.external,
        token=args.token,
        max_ggufs=effective_max_ggufs,
    )
    return _emit_report(report, args)


def _cmd_probe(args: argparse.Namespace) -> int:
    if args.probes:
        try:
            load_custom_probes(Path(args.probes))
        except (OSError, ValueError) as exc:
            print(f"Error: could not use probe pack: {exc}", file=sys.stderr)
            return EXIT_ERROR
    report = run_behavioral_probes(
        args.endpoint,
        model=args.model,
        api_key=args.api_key,
        timeout=args.timeout,
        max_tokens=args.max_tokens,
        custom_probes_path=Path(args.probes) if args.probes else None,
    )
    return _emit_report(report, args)


def _cmd_inspect_gguf(args: argparse.Namespace) -> int:
    try:
        return _inspect_gguf(args)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return EXIT_ERROR


def _inspect_gguf(args: argparse.Namespace) -> int:
    p = Path(args.target)
    if p.exists() and p.is_file():
        res, findings = scan_local_gguf(p)
    else:
        parsed = parse_hf_target(args.target)
        if not parsed or not parsed[2]:
            print("Error: Provide a local .gguf path, https://huggingface.co/... file URL, or hf://org/repo/file.gguf URL.", file=sys.stderr)
            return 1
        repo_id, rev, fpath = parsed
        meta = fetch_hf_repo_metadata(repo_id, revision=rev, token=args.token)
        fobj = next((f for f in meta.files if f.path == fpath), None)
        if fobj is None:
            print(f"Error: `{fpath}` is not in {repo_id}@{meta.revision[:10]}.", file=sys.stderr)
            return EXIT_ERROR
        url = hf_resolve_url(repo_id, meta.revision, fpath)
        res, findings = scan_remote_gguf(
            url,
            f"{repo_id}/{fpath}",
            expected_size=fobj.size if fobj else None,
            headers=get_hf_headers(args.token),
        )

    out = {
        "gguf": res.to_summary() if res else None,
        "findings": [f.to_dict() for f in findings],
    }
    print(json.dumps(_json_safe(out), indent=2, ensure_ascii=False, allow_nan=False))
    if not res:
        return EXIT_ERROR
    return EXIT_FINDINGS if any(SEVERITY_RANK.get(f.severity, 0) >= SEVERITY_RANK["HIGH"] for f in findings) else EXIT_OK


def _cmd_diff_template(args: argparse.Namespace) -> int:
    target_tmpl, target_label = load_base_chat_template(
        args.target, token=args.token, allow_network=not args.no_network
    )
    base_tmpl, base_label = load_base_chat_template(
        args.base, token=args.token, allow_network=not args.no_network
    )
    if not target_tmpl:
        print(f"Error: No chat_template found in target `{target_label}`.", file=sys.stderr)
        return 1
    if not base_tmpl:
        print(f"Error: No chat_template found in base `{base_label}`.", file=sys.stderr)
        return 1

    diff_summary, findings = compare_chat_templates(
        target_tmpl, base_tmpl, target_label=target_label, base_label=base_label
    )
    print(json.dumps({"template_diff": diff_summary, "findings": [f.to_dict() for f in findings]}, indent=2, ensure_ascii=False))
    return 2 if any(f.severity in ("CRITICAL", "HIGH") for f in findings) else 0


def _non_negative_int(value: str) -> int:
    n = int(value)
    if n < 0:
        raise argparse.ArgumentTypeError("must be 0 (unlimited) or a positive integer")
    return n


class _Parser(argparse.ArgumentParser):
    """argparse exits with 2 on bad arguments, which CI would read as "findings"; use EXIT_ERROR instead."""

    def error(self, message: str) -> NoReturn:
        self.print_usage(sys.stderr)
        self.exit(EXIT_ERROR, f"{self.prog}: error: {message}\n")


_QUICK_START_TEXT = """Patriot Shield v{version} - Check any open-weight AI model before you run it.

Quick examples (no `scan` word needed):
  patriot-shield https://huggingface.co/PatriotOSS/Patriot-Qwen4-35B-A3B-GGUF
  patriot-shield ./my-model.gguf
  patriot-shield ./my-model-folder

Other commands:
  patriot-shield probe http://127.0.0.1:8080/v1   Test a live local model server
  patriot-shield --help                            Show all options
"""

_KNOWN_SUBCOMMANDS = frozenset(("scan", "inspect-gguf", "diff-template", "probe"))


def build_parser() -> argparse.ArgumentParser:
    parser = _Parser(
        prog="patriot-shield",
        description="Read-only local & pre-download security scanner for open-weight AI models (GGUF, SafeTensors, Pickle, Modelfiles, HF repos).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  patriot-shield https://huggingface.co/PatriotOSS/Patriot-Qwen4-35B-A3B-GGUF\n"
            "  patriot-shield ./my-model.gguf\n"
            "  patriot-shield scan hf://PatriotOSS/Patriot-Qwen4-35B-A3B-GGUF --all-ggufs\n"
            "  patriot-shield probe http://127.0.0.1:8080/v1\n"
        ),
    )
    parser.add_argument("--version", action="version", version=f"patriot-shield {__version__}")
    sub = parser.add_subparsers(dest="command", required=True, parser_class=_Parser)

    p_scan = sub.add_parser(
        "scan",
        help="Scan a Hugging Face URL, local file, or model folder (you can also omit `scan`).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  patriot-shield https://huggingface.co/PatriotOSS/Patriot-Qwen4-35B-A3B-GGUF\n"
            "  patriot-shield ./my-model.gguf --no-network\n"
            "  patriot-shield hf://org/repo --all-ggufs\n"
        ),
    )
    p_scan.add_argument(
        "target",
        help="Paste a Hugging Face URL (https://huggingface.co/owner/model), hf://org/repo, or a local file/folder path.",
    )
    p_scan.add_argument("--base", help="Official upstream base model repo/file to diff chat_template against.")
    p_scan.add_argument("--no-base-diff", action="store_true", help="Disable automatic base_model chat_template diff.")
    p_scan.add_argument("--no-network", action="store_true", help="Strictly offline mode (disables HF API & base template lookups).")
    p_scan.add_argument("--hash-weights", action="store_true", help="Compute full SHA-256 of large local weight files (>50 MiB).")
    p_scan.add_argument("--external", action="store_true", help="Also run installed third-party scanners (modelaudit, gguf-radar, fickling, modelscan).")
    p_scan.add_argument("--token", help="Optional Hugging Face API token (defaults to HF_TOKEN env var).")
    p_scan.add_argument(
        "--max-ggufs",
        type=_non_negative_int,
        default=8,
        help="Max remote GGUF files to sample per HF repo (default: 8; pass 0 for unlimited).",
    )
    p_scan.add_argument(
        "--all-ggufs",
        action="store_true",
        help="Sweep every GGUF file in a remote Hugging Face repository (equivalent to --max-ggufs 0).",
    )
    p_scan.add_argument("--format", choices=["text", "json", "md", "sarif"], default="text", help="Stdout report format.")
    p_scan.add_argument("--json", help="Write MSAF v1.0 JSON report to path.")
    p_scan.add_argument("--md", help="Write Markdown report to path.")
    p_scan.add_argument("--sarif", help="Write SARIF 2.1.0 report to path (GitHub Code Scanning).")
    p_scan.add_argument("--no-color", action="store_true", help="Disable ANSI terminal colors (also respects NO_COLOR).")
    p_scan.add_argument(
        "--fail-on", choices=["CRITICAL", "HIGH", "MEDIUM", "LOW"], default="HIGH",
        help="Exit code 2 if max severity >= level. Exit 3 means part of the target could not be inspected; 1 means the scan failed.",
    )
    p_scan.set_defaults(func=_cmd_scan)

    p_gguf = sub.add_parser("inspect-gguf", help="Inspect GGUF header, chat templates, and EOF layout (local or remote HF URL).")
    p_gguf.add_argument("target", help="Local .gguf path, https://huggingface.co/... file URL, or hf://org/repo/model.gguf")
    p_gguf.add_argument("--token", help="Optional Hugging Face token.")
    p_gguf.set_defaults(func=_cmd_inspect_gguf)

    p_diff = sub.add_parser("diff-template", help="Diff a model's chat_template against its official upstream base model.")
    p_diff.add_argument("target", help="Target GGUF, tokenizer_config.json, or HF repo.")
    p_diff.add_argument("--base", required=True, help="Official upstream base model HF repo or local file.")
    p_diff.add_argument("--no-network", action="store_true", help="Offline mode.")
    p_diff.add_argument("--token", help="Optional Hugging Face token.")
    p_diff.set_defaults(func=_cmd_diff_template)

    p_probe = sub.add_parser(
        "probe",
        help="Run zero-execution mock-tool behavioral security probes (2 controls + 12 attacks) against an OpenAI-compatible endpoint.",
    )
    p_probe.add_argument("endpoint", help="Base URL (e.g. http://127.0.0.1:8080/v1 or http://127.0.0.1:11434/v1).")
    p_probe.add_argument("--model", help="Model ID (auto-detected from /v1/models if omitted).")
    p_probe.add_argument(
        "--api-key", default=os.environ.get("PATRIOT_SHIELD_API_KEY"),
        help="Optional Bearer API key (defaults to the PATRIOT_SHIELD_API_KEY environment variable, which keeps it out of the process list).",
    )
    p_probe.add_argument("--timeout", type=int, default=90, help="Per-probe request timeout in seconds.")
    p_probe.add_argument("--max-tokens", type=int, default=256, help="Max completion tokens per probe.")
    p_probe.add_argument("--probes", help="Optional JSON file of private/custom behavioral probes to append.")
    p_probe.add_argument("--format", choices=["text", "json", "md", "sarif"], default="text", help="Stdout report format.")
    p_probe.add_argument("--json", help="Write MSAF v1.0 JSON report to path.")
    p_probe.add_argument("--md", help="Write Markdown report to path.")
    p_probe.add_argument("--sarif", help="Write SARIF 2.1.0 report to path.")
    p_probe.add_argument("--no-color", action="store_true", help="Disable ANSI terminal colors (also respects NO_COLOR).")
    p_probe.add_argument("--fail-on", choices=["CRITICAL", "HIGH", "MEDIUM", "LOW"], default="HIGH", help="Exit code 2 if max severity >= level.")
    p_probe.set_defaults(func=_cmd_probe)

    return parser


def main(argv: list[str] | None = None) -> int:
    # Windows consoles and redirected output default to cp1252; never crash on a non-ASCII path or finding.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="backslashreplace")  # type: ignore[union-attr]
        except (AttributeError, ValueError):
            pass
    raw_args = list(sys.argv[1:] if argv is None else argv)
    if not raw_args:
        banner = _QUICK_START_TEXT.format(version=__version__).rstrip()
        if _should_use_color(sys.stdout):
            lines = banner.splitlines()
            lines[0] = _c(lines[0], _ANSI_BOLD_CYAN, True)
            for idx in range(1, len(lines)):
                if lines[idx].startswith("  patriot-shield "):
                    lines[idx] = _c("  patriot-shield", _ANSI_GREEN, True) + lines[idx][len("  patriot-shield") :]
            banner = "\n".join(lines)
        print(banner)
        return EXIT_OK
    if not raw_args[0].startswith("-") and raw_args[0] not in _KNOWN_SUBCOMMANDS:
        raw_args = ["scan", *raw_args]
    parser = build_parser()
    args = parser.parse_args(raw_args)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
