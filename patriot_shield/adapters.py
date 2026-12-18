"""Optional adapters for external static security scanners (ModelAudit, GGUF Radar, Fickling, ModelScan).

All adapters are strictly optional and read-only. If an external binary is not
installed, Patriot Shield records `not_installed` in report coverage and continues.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
import shutil
import signal
import subprocess
import sys
from typing import Any

from .schema import Finding


SEVERITY_ALIASES = {"DEBUG": "INFO", "INFORMATIONAL": "INFO", "NOTE": "INFO", "WARNING": "MEDIUM", "WARN": "MEDIUM", "ERROR": "HIGH"}


def detect_external_tools() -> dict[str, str | None]:
    found: dict[str, str | None] = {}
    for name in ("modelaudit", "gguf-radar", "fickling", "modelscan"):
        exe = shutil.which(name)
        # Windows runs .bat/.cmd through cmd.exe, which re-parses arguments ("BatBadBut"): a folder named
        # `x&calc` would run a command. Only real executables are allowed.
        if exe and sys.platform == "win32" and Path(exe).suffix.lower() in (".bat", ".cmd"):
            exe = None
        found[name] = exe
    return found


def _norm_severity(value: Any, default: str) -> str:
    sev = str(value or default).upper()
    sev = SEVERITY_ALIASES.get(sev, sev)
    return sev if sev in ("CRITICAL", "HIGH", "MEDIUM", "LOW", "INFO") else default


def _json_from_output(out: str) -> Any:
    """Tools often log a few lines before their JSON; take the first JSON document in the output."""
    for i, ch in enumerate(out):
        if ch in "{[":
            try:
                return json.JSONDecoder().raw_decode(out, i)[0]
            except ValueError:
                continue
    raise ValueError("no JSON in tool output")


def _run_cmd(args: list[str], timeout: int = 120) -> tuple[int, str, str]:
    """Run a tool and kill its whole process tree on timeout (children can hold the pipes open)."""
    kwargs: dict[str, Any] = {}
    if sys.platform == "win32":
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kwargs["start_new_session"] = True
    proc = subprocess.Popen(
        args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL,
        text=True, encoding="utf-8", errors="replace", **kwargs,
    )
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        if sys.platform == "win32":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, check=False)
        else:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                pass
        proc.kill()
        proc.communicate()
        raise
    return proc.returncode, out, err


def _rel_location(raw: Any, target: Path) -> str:
    text = str(raw or target.name)
    try:
        return Path(text).resolve().relative_to(target if target.is_dir() else target.parent).as_posix()
    except (ValueError, OSError):
        return text


def run_external_adapters(target: Path) -> tuple[dict[str, str], list[Finding], list[str]]:
    """Run any installed external scanners against a local file/directory."""
    tools = detect_external_tools()
    coverage: dict[str, str] = {}
    findings: list[Finding] = []
    errors: list[str] = []

    # 1. ModelAudit (Promptfoo)
    ma = tools["modelaudit"]
    if ma:
        try:
            rc, out, err = _run_cmd([ma, "scan", str(target), "--format", "json"])
            coverage["external:modelaudit"] = f"executed (exit={rc})"
            data: Any = _json_from_output(out)
            if isinstance(data, dict):
                for issue in data.get("issues") or data.get("findings") or []:
                    if not isinstance(issue, dict):
                        continue
                    sev = _norm_severity(issue.get("severity"), "MEDIUM")
                    findings.append(
                        Finding(
                            rule_id=f"EXT-MA-{issue.get('rule_id', '001')}",
                            category=str(issue.get("type") or "external_modelaudit"),
                            severity=sev,
                            confidence="MEDIUM",
                            title=str(issue.get("message") or "ModelAudit finding")[:140],
                            location=_rel_location(issue.get("location"), target),
                            detail=str(issue.get("details") or issue.get("message") or ""),
                            engine="modelaudit",
                        )
                    )
        except Exception as exc:
            coverage["external:modelaudit"] = "error"
            errors.append(f"modelaudit adapter failed: {exc}")
    else:
        coverage["external:modelaudit"] = "not_installed"

    # 2. GGUF Radar
    gr = tools["gguf-radar"]
    if gr and (target.is_dir() or target.suffix.lower() == ".gguf"):
        try:
            rc, out, _err = _run_cmd([gr, "scan", str(target), "--json"])
            coverage["external:gguf-radar"] = f"executed (exit={rc})"
            parsed = _json_from_output(out)
            if isinstance(parsed, (list, dict)):
                items = parsed if isinstance(parsed, list) else parsed.get("findings") or []
                for item in items:
                    if not isinstance(item, dict):
                        continue
                    sev = _norm_severity(item.get("severity"), "HIGH")
                    findings.append(
                        Finding(
                            rule_id="EXT-GR-001",
                            category=str(item.get("category") or "gguf_radar"),
                            severity=sev,
                            confidence="MEDIUM",
                            title=str(item.get("title") or item.get("message") or "GGUF Radar alert")[:140],
                            location=_rel_location(item.get("file"), target),
                            detail=str(item.get("detail") or item.get("message") or ""),
                            engine="gguf-radar",
                        )
                    )
        except Exception as exc:
            coverage["external:gguf-radar"] = "error"
            errors.append(f"gguf-radar adapter failed: {exc}")
    elif not gr:
        coverage["external:gguf-radar"] = "not_installed"

    # 3. Fickling (for pickle files)
    fk = tools["fickling"]
    if fk and target.is_file() and target.suffix.lower() in {".pkl", ".pt", ".pth", ".ckpt", ".bin"}:
        try:
            rc, out, _err = _run_cmd([fk, "--check-safety", str(target)])
            coverage["external:fickling"] = f"executed (exit={rc})"
            verdict_text = (out + _err).lower()
            # drop negated verdicts ("failed to detect any overtly unsafe code") before looking for verdict words
            verdict_text = re.sub(
                r"\b(failed to detect|did not detect|does not contain|no|not)\s+(any\s+)?(overtly\s+|likely\s+)?"
                r"(unsafe|malicious|suspicious)\w*",
                " ",
                verdict_text,
            )
            if rc != 0 and any(w in verdict_text for w in ("unsafe", "malicious", "suspicious")):
                findings.append(
                    Finding(
                        rule_id="EXT-FK-001",
                        category="fickling_unsafe_pickle",
                        severity="HIGH",
                        confidence="MEDIUM",
                        title="Fickling flagged unsafe pickle payload",
                        location=target.name,
                        detail=out.strip()[:400] or "Fickling returned non-zero safety exit code.",
                        engine="fickling",
                    )
                )
            elif rc != 0:
                errors.append(f"fickling exited {rc} without a safety verdict: {(out + _err).strip()[:200]}")
        except Exception as exc:
            coverage["external:fickling"] = "error"
            errors.append(f"fickling adapter failed: {exc}")
    elif not fk:
        coverage["external:fickling"] = "not_installed"

    # 4. ModelScan
    ms = tools["modelscan"]
    if ms:
        try:
            rc, out, _err = _run_cmd([ms, "scan", "-p", str(target), "-r", "json"])
            coverage["external:modelscan"] = f"executed (exit={rc})"
            parsed = _json_from_output(out)
            if isinstance(parsed, dict):
                for issue in parsed.get("issues") or []:
                    if not isinstance(issue, dict):
                        continue
                    sev = _norm_severity(issue.get("severity"), "HIGH")
                    findings.append(
                        Finding(
                            rule_id="EXT-MS-001",
                            category="modelscan_issue",
                            severity=sev,
                            confidence="MEDIUM",
                            title=str(issue.get("description") or "ModelScan finding")[:140],
                            location=_rel_location(issue.get("source"), target),
                            detail=str(issue.get("operator") or issue.get("description") or ""),
                            engine="modelscan",
                        )
                    )
        except Exception as exc:
            coverage["external:modelscan"] = "error"
            errors.append(f"modelscan adapter failed: {exc}")
    else:
        coverage["external:modelscan"] = "not_installed"

    return coverage, findings, errors
