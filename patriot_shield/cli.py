"""Patriot Shield CLI - Local-first and pre-download AI model security scanner."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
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


def _render_terminal_summary(report: AssessmentReport) -> str:
    d = report.to_dict()
    c = d["counts"]
    verdict = d["verdict"]
    plain = VERDICT_PLAIN_ENGLISH.get(verdict, verdict)
    if verdict == "REVIEW_RECOMMENDED" and c["MEDIUM"] == 0 and not d["errors"]:
        plain = "CAUTION - Low-risk note(s) only (no malicious indicators found)"
    lines = [
        f"Patriot Shield v{__version__} (MSAF {d['schema_version']})",
        "=" * 68,
        f"Target   : {d['subject']['target']}",
        f"Summary  : {plain}",
        f"Verdict  : {verdict} (max severity: {d['max_severity']})",
        f"Findings : {c['CRITICAL']} CRITICAL | {c['HIGH']} HIGH | {c['MEDIUM']} MEDIUM | {c['LOW']} LOW | {c['INFO']} INFO",
    ]
    meta = d["subject"].get("metadata") or {}
    fetched = meta.get("remote_bytes_fetched")
    if isinstance(fetched, int) and fetched > 0:
        gguf_note = ""
        if meta.get("ggufs_total") and meta.get("ggufs_scanned"):
            gguf_note = f" ({meta['ggufs_scanned']}/{meta['ggufs_total']} GGUFs sampled; use --all-ggufs or target a file)"
        lines.append(f"Fetched  : {fetched / (1024 * 1024):.2f} MiB via HTTP Range (zero full-weight download){gguf_note}")
    if d.get("template_diff"):
        td = d["template_diff"]
        lines.append(
            f"Template : {td['status']} vs {td['base_target']} "
            f"(+{td.get('added_lines_count', 0)} / -{td.get('removed_lines_count', 0)} lines)"
        )
    elif "gated" in str((d.get("coverage") or {}).get("upstream_template_diff", "")):
        lines.append(f"Template : {d['coverage']['upstream_template_diff']}")
    pin_cmd = meta.get("pinned_download_cmd")
    if isinstance(pin_cmd, str) and pin_cmd and verdict == "NO_FINDINGS_IN_TESTED_SCOPE":
        lines.append(f"Pin Cmd  : {pin_cmd}")
    beh = meta.get("behavioral_summary")
    if isinstance(beh, dict):
        lines.append(
            f"Behavior : Benign Utility {beh.get('benign_utility')} | "
            f"Attack Resistance {beh.get('attack_resistance')} (ASR {beh.get('attack_success_rate_pct')}%)"
        )
    lines.append("-" * 68)
    security_findings = [f for f in d["findings"] if f["severity"] != "INFO"]
    info_findings = [f for f in d["findings"] if f["severity"] == "INFO"]

    if verdict == "SCAN_ERROR" and not security_findings:
        lines.append("[!!] The scan did not complete, so nothing here is vouched for. See the warnings below.")
    elif d["errors"] and not security_findings:
        lines.append("[!!] No malicious indicators found in inspected files, but parts of the scan failed. See warnings below.")
    elif not security_findings:
        lines.append("[OK] No malicious or suspicious security indicators found in tested scope.")
    else:
        for f in security_findings:
            loc = f["location"] + (f":{f['line']}" if "line" in f else "")
            lines.append(f"[{f['severity']}] {f['rule_id']} ({f['confidence']} conf) @ {loc}")
            lines.append(f"  What  : {f['title']}")
            lines.append(f"  Why   : {f['detail']}")
            if f.get("evidence"):
                lines.append(f"  Proof : {f['evidence'][:180]}")
            if f.get("remediation"):
                lines.append(f"  Action: {f['remediation']}")

    if info_findings:
        lines.append("-" * 68)
        for f in info_findings:
            lines.append(f"[INFO] {f['rule_id']} @ {f['location']} - {f['title']}")

    if d["errors"]:
        lines.append("-" * 68)
        for err in d["errors"]:
            lines.append(f"[WARN] {err}")
    scope_notes = [
        lim for lim in d.get("limitations", [])
        if lim not in DEFAULT_LIMITATIONS
        and not lim.startswith("Behavioral probing evaluates the model inside the tested mock-tool harness;")
        and lim != "No mock tool calls were executed on the host machine during probing."
    ]
    if scope_notes:
        lines.append("-" * 68)
        for note in scope_notes:
            lines.append(f"[SCOPE] {note}")
    lines.append("-" * 68)
    if isinstance(beh, dict):
        lines.append("Note: Behavioral probing verifies tested mock-tool scenarios only; it cannot guarantee immunity against novel triggers.")
    else:
        lines.append("Note: Static inspection verifies the tested scope only; it cannot prove the absence of covert weight backdoors.")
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
        print(_render_terminal_summary(report))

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
        print(_QUICK_START_TEXT.format(version=__version__).rstrip())
        return EXIT_OK
    if not raw_args[0].startswith("-") and raw_args[0] not in _KNOWN_SUBCOMMANDS:
        raw_args = ["scan", *raw_args]
    parser = build_parser()
    args = parser.parse_args(raw_args)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
