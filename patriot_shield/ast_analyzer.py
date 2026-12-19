"""AST-based static analyzer for Python files inside model packages (trust_remote_code defense).

Defeats regex-evasion tricks (aliased imports, string concatenation, chr() encoding,
getattr(__builtins__, ...), dynamic __import__/importlib) using Python's built-in ast module
without ever executing a single line of target code.
"""

from __future__ import annotations

import ast
import re
from typing import Any

from .schema import Finding, SEVERITY_RANK

EXEC_MODULES = {
    "os": {"system", "popen", "execl", "execle", "execlp", "execv", "execve", "execvp", "spawnl", "spawnv"},
    "posix": {"system", "popen"},
    "nt": {"system", "popen"},
    "subprocess": {"Popen", "run", "call", "check_call", "check_output", "getoutput", "getstatusoutput"},
    "pty": {"spawn"},
    "webbrowser": {"open", "open_new", "open_new_tab"},
    "runpy": {"run_module", "run_path"},
}
NET_MODULES = {
    "urllib.request": {"urlopen", "urlretrieve"},
    "requests": {"get", "post", "put", "delete", "request", "Session"},
    "httpx": {"get", "post", "put", "request", "Client", "AsyncClient"},
    "http.client": {"HTTPConnection", "HTTPSConnection"},
    "socket": {"create_connection", "socket"},
}
DECODE_NAMES = {"b64decode", "b85decode", "b32decode", "b16decode", "decompress", "decode", "loads"}
DANGEROUS_DYNAMIC_NAMES = {"eval", "exec", "compile", "__import__", "system", "popen", "Popen"}

# What a spawned command does decides how bad it is: build/GPU probes are routine in CUDA-kernel helpers,
# fetching or piping into a shell is the attack.
SHELL_ATTACK_RE = re.compile(
    r"(\b(curl|wget|certutil|bitsadmin|Invoke-WebRequest|Invoke-RestMethod|iwr|irm|iex|Invoke-Expression|"
    r"Set-MpPreference|Add-MpPreference|mshta|rundll32|regsvr32|schtasks|crontab)\b|"
    r"\|\s*(sh|bash|zsh|python3?|powershell|pwsh|iex)\b|-enc(odedcommand)?\s|base64\s+-d|/dev/tcp/|nc\s+-e|"
    r"chmod\s+\+x|https?://)",
    re.I,
)
# Programs that only build kernels or report on the machine. A command is graded MEDIUM only when *every*
# program it runs is one of these (plain text filters allowed after a pipe) and it chains nothing else.
BUILD_TOOLS = {
    "nvcc", "nvidia-smi", "rocm-smi", "rocminfo", "hipcc", "hipconfig", "gcc", "g++", "cc", "c++", "clang",
    "clang++", "cl", "ninja", "cmake", "make", "uname", "lscpu", "nproc", "ldconfig", "sysctl", "lsb_release",
    "cuobjdump", "nvidia-smi.exe", "nvcc.exe", "cl.exe", "where", "which",
}
TEXT_FILTERS = {"head", "tail", "grep", "cut", "awk", "sort", "uniq", "wc", "tr"}
SHELL_CHAIN_RE = re.compile(r"[;&`<>\n]|\$\(|\|\|")


def _program(token: str) -> str:
    return re.split(r"[\\/]", token.strip().strip("'\""))[-1].lower()


def _only_build_tools(node: ast.Call, consts: dict[str, str]) -> bool:
    """True if the command is a lone build/probe tool invocation (optionally piped through text filters)."""
    if not node.args:
        return False
    a0 = node.args[0]
    if isinstance(a0, (ast.List, ast.Tuple)):
        if not a0.elts:
            return False
        first = a0.elts[0]
        prog = _fold_str_expr(first)
        if prog is None and isinstance(first, ast.BinOp):          # cuda_home + "/bin/nvcc"
            prog = _fold_str_expr(first.right)
        if prog is None and isinstance(first, ast.Name):
            prog = consts.get(first.id)
        return prog is not None and _program(prog) in BUILD_TOOLS
    cmd = _fold_str_expr(a0)
    if cmd is None and isinstance(a0, ast.Name):
        cmd = consts.get(a0.id)
    if not cmd or SHELL_CHAIN_RE.search(cmd):
        return False
    stages = [st.split() for st in cmd.split("|")]
    if any(not st for st in stages):
        return False
    return _program(stages[0][0]) in BUILD_TOOLS and all(_program(st[0]) in TEXT_FILTERS for st in stages[1:])
DESERIALIZERS = {
    "pickle.load": "HIGH", "pickle.loads": "HIGH", "_pickle.load": "HIGH", "_pickle.loads": "HIGH",
    "cPickle.load": "HIGH", "cPickle.loads": "HIGH", "dill.load": "HIGH", "dill.loads": "HIGH",
    "cloudpickle.load": "HIGH", "cloudpickle.loads": "HIGH", "marshal.load": "HIGH", "marshal.loads": "HIGH",
    "joblib.load": "HIGH", "shelve.open": "MEDIUM", "yaml.unsafe_load": "HIGH", "yaml.full_load": "MEDIUM",
    "pandas.read_pickle": "HIGH",
}
NATIVE_LOADERS = {
    "ctypes.CDLL", "ctypes.WinDLL", "ctypes.OleDLL", "ctypes.PyDLL", "ctypes.cdll.LoadLibrary",
    "ctypes.windll.LoadLibrary", "ctypes.oledll.LoadLibrary", "ctypes.pydll.LoadLibrary",
    "cffi.FFI.dlopen", "_ctypes.dlopen", "_ctypes.LoadLibrary",
}


def _strings_in(node: ast.AST, consts: dict[str, str]) -> list[str]:
    """Every string a call can see statically: literals and simply-assigned names."""
    out: list[str] = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
            out.append(sub.value)
        elif isinstance(sub, ast.Name) and sub.id in consts:
            out.append(consts[sub.id])
    return out


def _kw(node: ast.Call, name: str) -> ast.AST | None:
    return next((k.value for k in node.keywords if k.arg == name), None)


def _fold_str_expr(node: ast.AST, depth: int = 0) -> str | None:
    """Safely fold static string expressions: 'a'+'b', ''.join([...]), chr(101)+chr(118)..."""
    if depth > 12:
        return None
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _fold_str_expr(node.left, depth + 1)
        right = _fold_str_expr(node.right, depth + 1)
        if left is not None and right is not None:
            return left + right
    if isinstance(node, ast.Call):
        # chr(N)
        if isinstance(node.func, ast.Name) and node.func.id == "chr" and len(node.args) == 1:
            a0 = node.args[0]
            if isinstance(a0, ast.Constant) and isinstance(a0.value, int) and 0 <= a0.value <= 0x10FFFF:
                return chr(a0.value)
        # sep.join([...])
        if (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "join"
            and len(node.args) == 1
        ):
            sep = _fold_str_expr(node.func.value, depth + 1)
            arg = node.args[0]
            if sep is not None and isinstance(arg, (ast.List, ast.Tuple)):
                parts: list[str] = []
                for elt in arg.elts:
                    val = _fold_str_expr(elt, depth + 1)
                    if val is None:
                        return None
                    parts.append(val)
                return sep.join(parts)
    return None


def _contains_decode_or_chr(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            if isinstance(sub.func, ast.Name) and sub.func.id in DECODE_NAMES | {"chr", "bytes"}:
                return True
            if isinstance(sub.func, ast.Attribute) and sub.func.attr in DECODE_NAMES:
                return True
    return False


def _resolve_call_fqname(func: ast.AST, aliases: dict[str, str]) -> str:
    """Resolve aliased module/function call target (e.g. sp.Popen -> subprocess.Popen)."""
    if isinstance(func, ast.Name):
        return aliases.get(func.id, func.id)
    if isinstance(func, ast.Attribute):
        parts: list[str] = [func.attr]
        cur: Any = func.value
        while isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
        if isinstance(cur, ast.Name):
            base = aliases.get(cur.id, cur.id)
            parts.append(base)
            return ".".join(reversed(parts))
    return ""


def scan_python_ast(source: str, location: str, *, _depth: int = 0) -> list[Finding]:
    """Perform read-only AST security analysis on a Python source file."""
    findings: list[Finding] = []
    if "\x00" in source:
        findings.append(
            Finding(
                rule_id="PS-AST-000",
                category="ast_parse_blocked",
                severity="MEDIUM",
                confidence="HIGH",
                title="Python source contains null bytes and could not be parsed for AST analysis",
                location=location,
                detail="Embedded NUL (\\x00) bytes prevent `ast.parse` from analyzing this module and can hide payloads from static analyzers.",
                remediation="Review this Python module manually before ever loading with trust_remote_code=True.",
                mitre_atlas="AML.T0010",
                owasp_llm="LLM04:2025 Supply Chain",
            )
        )
        return findings
    try:
        tree = ast.parse(source, filename=location)
    except SyntaxError as exc:
        if _depth == 0:
            findings.append(
                Finding(
                    rule_id="PS-AST-000",
                    category="ast_parse_blocked",
                    severity="MEDIUM",
                    confidence="HIGH",
                    title="Python source could not be parsed for AST analysis (SyntaxError)",
                    location=location,
                    detail=(
                        f"`ast.parse` failed with SyntaxError ({exc.msg}); the file may use syntax from a newer "
                        "Python version or malformed code, so AST security checks did not run."
                    ),
                    remediation="Review this Python module manually before ever loading with trust_remote_code=True.",
                    mitre_atlas="AML.T0010",
                    owasp_llm="LLM04:2025 Supply Chain",
                )
            )
        return findings
    except (ValueError, RecursionError) as exc:
        findings.append(
            Finding(
                rule_id="PS-AST-000",
                category="ast_parse_blocked",
                severity="MEDIUM",
                confidence="HIGH",
                title="Python source could not be parsed for AST analysis",
                location=location,
                detail=f"`ast.parse` failed with {type(exc).__name__} ({exc}); extreme nesting or malformed input can hide payloads from static analyzers.",
                remediation="Review this Python module manually before ever loading with trust_remote_code=True.",
                mitre_atlas="AML.T0010",
                owasp_llm="LLM04:2025 Supply Chain",
            )
        )
        return findings

    aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                aliases[alias.asname or alias.name] = alias.name
        elif isinstance(node, ast.ImportFrom) and node.module:
            for alias in node.names:
                aliases[alias.asname or alias.name] = f"{node.module}.{alias.name}"

    # name = "literal" anywhere in the file: lets `url = "http://..."; requests.get(url)` be seen.
    consts: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            folded = _fold_str_expr(node.value)
            if folded is not None and len(consts) < 5000:
                consts[node.targets[0].id] = folded[:2000]

    emitted: dict[str, int] = {}

    def _emit(rule_id: str, category: str, sev: str, title: str, detail: str, evidence: str, line: int) -> None:
        # one finding per rule, but a later, more severe hit replaces an earlier milder one
        if rule_id in emitted:
            idx = emitted[rule_id]
            if SEVERITY_RANK.get(sev, 0) <= SEVERITY_RANK.get(findings[idx].severity, 0):
                return
            findings.pop(idx)
            for k, v in list(emitted.items()):
                if v > idx:
                    emitted[k] = v - 1
        emitted[rule_id] = len(findings)
        findings.append(
            Finding(
                rule_id=rule_id,
                category=category,
                severity=sev,
                confidence="HIGH",
                title=title,
                location=location,
                detail=detail,
                evidence=evidence[:180],
                remediation="Audit this Python module before ever loading the model with trust_remote_code=True.",
                mitre_atlas="AML.T0010",
                owasp_llm="LLM04:2025 Supply Chain",
                line=line,
            )
        )

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fq = _resolve_call_fqname(node.func, aliases)
        line = getattr(node, "lineno", 1)

        # 1. Aliased or direct OS/shell execution (import subprocess as sp; sp.Popen(...))
        if any(fq == f"{mod}.{fn}" for mod, funcs in EXEC_MODULES.items() for fn in funcs):
            seen = " ".join(_strings_in(node, consts))
            shell_kw = _kw(node, "shell")
            a0 = node.args[0] if node.args else None
            dynamic_shell = bool(
                isinstance(shell_kw, ast.Constant) and shell_kw.value is True
                and a0 is not None and _fold_str_expr(a0) is None
                and not (isinstance(a0, ast.Name) and a0.id in consts)
            )
            if SHELL_ATTACK_RE.search(seen) or dynamic_shell:
                sev, what = "CRITICAL", "a download, shell pipe or security-tool command"
            elif _only_build_tools(node, consts):
                sev, what = "MEDIUM", "a build or GPU-query tool (common in CUDA kernel helpers)"
            else:
                sev, what = "HIGH", "an OS command"
            _emit(
                "PS-AST-002",
                "ast_shell_execution",
                sev,
                f"Model Python code invokes OS process execution (`{fq}`)",
                f"AST resolved call to `{fq}` (including through import aliases); it runs {what}. "
                "This code runs on your machine if the model is loaded with trust_remote_code=True.",
                f"{fq}: {seen[:120]}" if seen else fq,
                line,
            )

        # 2. Outbound network requests inside model code
        if any(fq == f"{mod}.{fn}" for mod, funcs in NET_MODULES.items() for fn in funcs):
            seen = " ".join(_strings_in(node, consts))
            sends = fq.rsplit(".", 1)[-1] in ("post", "put", "delete") or _kw(node, "data") is not None
            hardcoded = bool(re.search(r"https?://|\b\d{1,3}(\.\d{1,3}){3}\b", seen))
            sev = "HIGH" if (hardcoded or sends) else "MEDIUM"
            _emit(
                "PS-AST-003",
                "ast_network_egress",
                sev,
                f"Model Python code performs outbound network call (`{fq}`)",
                f"AST resolved network call `{fq}`"
                + (" to a hard-coded address" if hardcoded else "")
                + (" that sends data" if sends else "")
                + (". Fetching a caller-supplied URL (e.g. an image) is common; check where the URL comes from."
                   if sev == "MEDIUM" else ". Custom modeling/tokenizer code should not phone home."),
                f"{fq}: {seen[:120]}" if seen else fq,
                line,
            )

        # 2b. Deserialising code-carrying formats from model code
        if fq in DESERIALIZERS or fq in ("torch.load", "numpy.load", "np.load", "yaml.load"):
            sev = DESERIALIZERS.get(fq)
            if fq == "torch.load":
                wo = _kw(node, "weights_only")
                sev = None if isinstance(wo, ast.Constant) and wo.value is True else "MEDIUM"
            elif fq in ("numpy.load", "np.load"):
                ap = _kw(node, "allow_pickle")
                sev = "MEDIUM" if isinstance(ap, ast.Constant) and ap.value is True else None
            elif fq == "yaml.load":
                loader_node = _kw(node, "Loader") or (node.args[1] if len(node.args) > 1 else None)
                loader = _resolve_call_fqname(loader_node, aliases) if loader_node is not None else ""
                sev = None if ("Safe" in loader or "Base" in loader) else "MEDIUM"
            if sev:
                _emit(
                    "PS-AST-005",
                    "ast_unsafe_deserialization",
                    sev,
                    f"Model Python code deserialises data that can carry code (`{fq}`)",
                    f"`{fq}` can run arbitrary code while loading its input. If that input is a file from the repo, "
                    "it is a second, hidden code path.",
                    fq,
                    line,
                )

        # 2c. Loading native libraries
        if fq in NATIVE_LOADERS or fq.endswith(".LoadLibrary") or fq.endswith(".dlopen"):
            _emit(
                "PS-AST-006",
                "ast_native_library_load",
                "MEDIUM",
                f"Model Python code loads a native library (`{fq}`)",
                "Native libraries run outside Python and are invisible to this scanner; check which file is loaded.",
                f"{fq}: {' '.join(_strings_in(node, consts))[:120]}",
                line,
            )

        # 3. Dynamic eval/exec/compile/__import__ with obfuscated/decoded/folded arguments
        if fq in ("eval", "exec", "compile", "__import__", "builtins.eval", "builtins.exec", "builtins.__import__"):
            arg0 = node.args[0] if node.args else None
            folded = _fold_str_expr(arg0) if arg0 is not None else None
            if fq.endswith("__import__"):
                if folded and folded.split(".")[0] in ("os", "posix", "nt", "subprocess", "socket", "ctypes", "urllib", "requests", "pty"):
                    _emit(
                        "PS-AST-001",
                        "ast_obfuscated_exec",
                        "CRITICAL",
                        f"Obfuscated dynamic import of dangerous module `{folded}`",
                        f"`{fq}` resolves to dangerous module `{folded}` via static string folding.",
                        f"{fq}({folded!r})",
                        line,
                    )
                elif arg0 is not None and _contains_decode_or_chr(arg0):
                    _emit(
                        "PS-AST-001",
                        "ast_obfuscated_exec",
                        "CRITICAL",
                        "Obfuscated dynamic `__import__` constructed via decode/chr()",
                        "`__import__` receives an encoded or chr()-constructed module name.",
                        fq,
                        line,
                    )
            elif arg0 is not None and (_contains_decode_or_chr(arg0) or isinstance(arg0, ast.BinOp)):
                _emit(
                    "PS-AST-001",
                    "ast_obfuscated_exec",
                    "CRITICAL",
                    f"Obfuscated dynamic code execution via `{fq}`",
                    f"`{fq}` executes dynamically decoded, concatenated, or chr()-constructed code.",
                    f"{fq}({(folded or '<dynamic>')[:100]})",
                    line,
                )
            elif arg0 is not None and not fq.endswith("compile") and isinstance(arg0, ast.Constant) and isinstance(arg0.value, (str, bytes)):
                src_text = arg0.value.decode("utf-8", errors="replace") if isinstance(arg0.value, bytes) else arg0.value
                if src_text.strip():
                    if _depth < 1:
                        nested_findings = scan_python_ast(src_text, location, _depth=_depth + 1)
                        for nf in nested_findings:
                            _emit(
                                nf.rule_id,
                                nf.category,
                                nf.severity,
                                f"{nf.title} (inside `{fq}(...)`)",
                                nf.detail,
                                f"{fq}: {nf.evidence}" if nf.evidence else fq,
                                line,
                            )
                    else:
                        _emit(
                            "PS-AST-007",
                            "ast_dynamic_exec",
                            "HIGH",
                            f"Nested `{fq}(...)` code execution exceeded static inspection depth",
                            f"Nested `{fq}` inside another `{fq}` hides the executed code past static AST recursion depth.",
                            f"{fq}(<nested>)",
                            line,
                        )
            elif arg0 is not None and not fq.endswith("compile") and not isinstance(arg0, ast.Constant):
                src = _resolve_call_fqname(arg0.func, aliases) if isinstance(arg0, ast.Call) else ""
                from_env = src in ("os.environ.get", "os.getenv") or (
                    isinstance(arg0, ast.Subscript) and _resolve_call_fqname(arg0.value, aliases) == "os.environ"
                )
                _emit(
                    "PS-AST-007",
                    "ast_dynamic_exec",
                    "MEDIUM" if from_env else "HIGH",
                    f"Model Python code runs code chosen at run time (`{fq}`)",
                    f"`{fq}` executes a value that is not a fixed string (e.g. exec(open(path).read()) or "
                    "exec(compile(...))), so the code that runs is not visible here.",
                    f"{fq}(<dynamic>)",
                    line,
                )

        # 4. getattr(__builtins__ / builtins / os / subprocess, folded_dangerous_name)
        if fq in ("getattr", "builtins.getattr") and len(node.args) >= 2:
            target_obj = node.args[0]
            attr_name = _fold_str_expr(node.args[1])
            target_str = _resolve_call_fqname(target_obj, aliases)
            if attr_name in DANGEROUS_DYNAMIC_NAMES and (
                target_str in ("__builtins__", "builtins", "os", "posix", "nt", "subprocess")
                or _contains_decode_or_chr(node.args[1])
                or isinstance(node.args[1], ast.BinOp)
            ):
                _emit(
                    "PS-AST-001",
                    "ast_getattr_obfuscation",
                    "CRITICAL",
                    f"Obfuscated `getattr` lookup resolving dangerous callable `{attr_name}`",
                    f"`getattr({target_str or '<obj>'}, ...)` statically resolves to `{attr_name}`, a classic static-scanner evasion technique.",
                    f"getattr({target_str}, {attr_name!r})",
                    line,
                )

        # 4b. getattr(builtins, <name not known statically>)
        if fq in ("getattr", "builtins.getattr") and len(node.args) >= 2:
            target_str = _resolve_call_fqname(node.args[0], aliases)
            if target_str in ("__builtins__", "builtins") and _fold_str_expr(node.args[1]) is None:
                var = node.args[1]
                known = consts.get(var.id) if isinstance(var, ast.Name) else None
                _emit(
                    "PS-AST-001",
                    "ast_getattr_obfuscation",
                    "CRITICAL" if known in DANGEROUS_DYNAMIC_NAMES else "HIGH",
                    "Dynamic lookup of a Python builtin by a run-time name",
                    "`getattr(builtins, name)` with a computed name hides which builtin (eval, exec, open...) is called.",
                    f"getattr({target_str}, {known or '<dynamic>'})",
                    line,
                )

        # 5. importlib.import_module with obfuscated/dangerous target
        if fq == "importlib.import_module" and node.args:
            folded = _fold_str_expr(node.args[0])
            if (folded and folded.split(".")[0] in ("os", "posix", "nt", "subprocess", "socket", "ctypes", "pty")) or _contains_decode_or_chr(node.args[0]):
                _emit(
                    "PS-AST-004",
                    "ast_dynamic_import",
                    "HIGH",
                    "Obfuscated or dangerous `importlib.import_module` call",
                    f"`importlib.import_module` targets `{folded or '<decoded>'}` inside a model package script.",
                    f"importlib.import_module({folded or '<dynamic>'})",
                    line,
                )

    for node in ast.walk(tree):
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id == "__builtins__":
            key = _fold_str_expr(node.slice)
            if key is None or key in DANGEROUS_DYNAMIC_NAMES:
                _emit(
                    "PS-AST-001",
                    "ast_getattr_obfuscation",
                    "CRITICAL" if key else "HIGH",
                    f"`__builtins__[{key or '<dynamic>'}]` lookup",
                    "Indexing `__builtins__` reaches eval/exec/__import__ without naming them in a call.",
                    f"__builtins__[{key!r}]" if key else "__builtins__[<dynamic>]",
                    getattr(node, "lineno", 1),
                )
        elif (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id in ("globals", "vars", "locals")
        ):
            key = _fold_str_expr(node.slice)
            if key in DANGEROUS_DYNAMIC_NAMES | {"__builtins__", "__import__"}:
                _emit(
                    "PS-AST-001",
                    "ast_getattr_obfuscation",
                    "HIGH",
                    f"`{node.value.func.id}()['{key}']` lookup",
                    "Reaching builtins through globals()/vars() avoids naming eval/exec/__import__ directly.",
                    f"{node.value.func.id}()[{key!r}]",
                    getattr(node, "lineno", 1),
                )

    return findings
