# Patriot Shield Detection Rules & Probe Reference

Complete catalog of every static rule (`PS-*`), behavioral probe (`BEH-*`), and external adapter (`EXT-*`) identifier emitted by Patriot Shield in terminal, MSAF v1.0 JSON, Markdown, and SARIF 2.1.0 reports.

> Every identifier below is verified against `patriot_shield/*.py` by CI (`test_all_rule_ids_documented_in_rules_md`).

---

## 1. GGUF Binary, Structural CVE & EOF Rules (`PS-GGUF-*`)

| Rule ID | Severity | Description |
| :--- | :---: | :--- |
| `PS-GGUF-000` | HIGH | Malformed, truncated, or resource-abusive GGUF header (or remote header parse failure) |
| `PS-GGUF-001` | HIGH | GGUF file is truncated relative to declared tensor directory |
| `PS-GGUF-002` | CRITICAL | Executable or archive payload (PE/ELF/Mach-O/ZIP/script/etc.) appended after GGUF EOF (corroborated header checks for unknown-type trailing spans; uncorroborated 2-byte magics without zero padding or >64 KiB before EOF in unknown-size tensors remain outside static proof) |
| `PS-GGUF-003` | MEDIUM / HIGH | Unreferenced non-zero data appended after GGUF tensor EOF |
| `PS-GGUF-004` | LOW / MEDIUM | Large zero-filled or only partially checked trailing region after GGUF EOF |
| `PS-GGUF-005` | HIGH | Duplicate GGUF metadata keys (parser confusion / shadow attack) |
| `PS-GGUF-006` | HIGH | Duplicate GGUF tensor names |
| `PS-GGUF-007` | HIGH / CRITICAL | Abnormal tensor rank (`n_dims`) or integer-overflow tensor dimensions / extreme offset (`CVE-2026-27940` class) |
| `PS-GGUF-008` | HIGH | Overlapping GGUF tensor byte ranges |
| `PS-GGUF-009` | MEDIUM / HIGH / CRITICAL | Invalid `general.alignment` type/value or pathological architecture bounds (`block_count`, `embedding_length`, etc.) |
| `PS-GGUF-010` | HIGH / CRITICAL | Hidden non-zero data inside GGUF padding / inter-tensor slack space |
| `PS-GGUF-011` | HIGH | GGUF tensor layout violates `llama.cpp` contiguous alignment packing rule |
| `PS-GGUF-012` | INFO / MEDIUM | Unknown GGML tensor type ID (MEDIUM when it blocks exact EOF calculation or layout verification; mid-span bytes of unknown-size tensors beyond the leading budget and final 64 KiB cannot be fully sized) |
| `PS-GGUF-013` | MEDIUM | Some unused GGUF padding regions or unknown-type spans exceeded the inspection budget or could not be fully checked |
| `PS-GGUF-014` | HIGH | Custom GGUF scalar string metadata exceeded cumulative inspection byte budget |
| `PS-GGUF-015` | HIGH | GGUF tensor name aggregate byte budget exceeded (remaining names stored as compact labels) |
| `PS-GGUF-016` | HIGH | GGUF metadata key aggregate byte budget exceeded (remaining keys stored as compact labels) |

---

## 2. SafeTensors Rules (`PS-ST-*`)

| Rule ID | Severity | Description |
| :--- | :---: | :--- |
| `PS-ST-000` | HIGH | Failed to parse SafeTensors file cleanly |
| `PS-ST-001` | HIGH | Invalid or oversized SafeTensors JSON header length |
| `PS-ST-002` | HIGH | Out-of-bounds or malformed tensor `data_offsets` |
| `PS-ST-003` | HIGH / CRITICAL | Unreferenced non-zero trailing payload appended after SafeTensors tensor EOF |
| `PS-ST-004` | HIGH | Duplicate JSON keys inside SafeTensors header (parser confusion) |
| `PS-ST-005` | HIGH | Overlapping tensor byte ranges in SafeTensors header |
| `PS-ST-006` | HIGH / CRITICAL | Hidden non-zero payload in inter-tensor slack space |
| `PS-ST-007` | MEDIUM | Declared tensor byte range disagrees with `shape × dtype` |
| `PS-ST-008` | MEDIUM | `__metadata__` is not a string-to-string map |
| `PS-ST-009` | MEDIUM | Some unused SafeTensors regions (gaps or tail) were only partly checked |

---

## 3. Pickle, PyTorch & NumPy Serialization Rules (`PS-PKL-*`, `PS-NPY-*`)

| Rule ID | Severity | Description |
| :--- | :---: | :--- |
| `PS-PKL-000` | MEDIUM / HIGH | Malformed or truncated pickle opcode stream (`HIGH`), or unreadable nested ZIP inside pickle (`MEDIUM`) |
| `PS-PKL-001` | CRITICAL | Pickle deserialization invokes dangerous executable Python callables (`os.system`, `eval`, etc.) |
| `PS-PKL-002` | HIGH | Dynamically constructed / unresolved `STACK_GLOBAL` opcode |
| `PS-PKL-003` | LOW / MEDIUM | Legacy Pickle / PyTorch serialization format (`LOW` if all references are `weights_only` safe) |
| `PS-PKL-004` | CRITICAL | Broken-pickle scanner evasion after executable payload (`nullifAI` pattern) |
| `PS-PKL-005` | CRITICAL | 7-Zip compressed PyTorch/pickle container bypass (`nullifAI` pattern) |
| `PS-PKL-006` | HIGH | `copyreg` extension-registry opcode (`EXT1`/`EXT2`/`EXT4`) |
| `PS-PKL-007` | MEDIUM | Non-storage `persistent_load` hook (`PERSID`/`BINPERSID`) |
| `PS-PKL-008` | HIGH | Callable outside exact PyTorch `weights_only` allowlist (`CVE-2025-71367` / `CVE-2026-22612` class) |
| `PS-PKL-009` | MEDIUM / HIGH / CRITICAL | Pickle stream hit byte, opcode-count, virtual-stack, nested ZIP entry/byte, stream I/O read-failure, or nested/omitted-finding cap (preserves highest omitted severity) |
| `PS-PKL-010` | MEDIUM | Compressed pickle (e.g., `joblib compress=`) was not decompressed or inspected |
| `PS-PKL-011` | MEDIUM | Pickle rebuilds ML library classes outside `weights_only` (e.g., `training_args.bin`) |
| `PS-PKL-012` | HIGH | Nested pickle depth exceeded `MAX_PICKLE_NESTING` (fail-closed) |
| `PS-NPY-001` | MEDIUM | NumPy `.npy` object array (`dtype='O'`) embeds a Python pickle |

---

## 4. Archive, Keras & ONNX Rules (`PS-ZIP-*`, `PS-TAR-*`, `PS-ARC-*`, `PS-KRS-*`, `PS-ONNX-*`)

| Rule ID | Severity | Description |
| :--- | :---: | :--- |
| `PS-ZIP-000` | MEDIUM / HIGH | Malformed ZIP archive or unreadable ZIP member (`HIGH` in pickle-capable containers) |
| `PS-ZIP-001` | MEDIUM / HIGH / CRITICAL | ZIP archive entry count exceeds safety cap (`HIGH`), or capped per-member findings summary (preserves highest omitted severity) |
| `PS-ZIP-002` | HIGH | Extreme ZIP compression ratio (Zip-Bomb indicator) |
| `PS-ZIP-003` | CRITICAL | Path traversal entry inside ZIP archive (Zip-Slip, including backslash paths) |
| `PS-ZIP-004` | CRITICAL | Masquerading double-extension executable inside ZIP archive |
| `PS-ZIP-005` | MEDIUM | Executable binary bundled inside ZIP archive |
| `PS-ZIP-006` | HIGH / CRITICAL | Duplicate archive member names or prepended-pickle/ZIP polyglot (scanner-confusion attack) |
| `PS-ZIP-007` | HIGH | Embedded UNIX symlink inside ZIP archive |
| `PS-ZIP-008` | MEDIUM | Script member inside ZIP exceeded 512 KiB inspection cap or nested archive exceeded inspection budget |
| `PS-ZIP-009` | HIGH | Nested archive depth exceeded `MAX_ARCHIVE_NESTING` safety cap |
| `PS-TAR-000` | MEDIUM | Failed to inspect tar archive cleanly |
| `PS-TAR-001` | CRITICAL | Path traversal entry inside tar archive (Tar-Slip) |
| `PS-TAR-002` | HIGH | Embedded symlink, hardlink, or device/FIFO entry inside tar archive |
| `PS-TAR-003` | HIGH / CRITICAL | Duplicate member names inside tar archive |
| `PS-TAR-004` | MEDIUM / HIGH / CRITICAL | Tar entry count or decompression ratio exceeded safety cap (`HIGH`), partial/truncated member read (`MEDIUM`), or capped per-member findings summary (preserves highest omitted severity) |
| `PS-ARC-001` | LOW / MEDIUM | Compressed archive was not unpacked or inspected (`MEDIUM` for remote `.7z`/`.rar`) |
| `PS-KRS-001` | CRITICAL | Keras `.keras` / `.h5` model declares executable `Lambda` layer bytecode (`.h5` inspects leading 4 MiB prefix) |
| `PS-KRS-002` | HIGH | Keras `.keras` archive `config.json` unreadable, unparseable, exceeded aggregate inspection byte budget, or nested past depth 64 |
| `PS-KRS-003` | MEDIUM | HDF5 `.h5` file exceeds 4 MiB; only the leading 4 MiB prefix was scanned for `Lambda` layers |
| `PS-ONNX-001` | CRITICAL | ONNX `external_data` path traversal or unsafe absolute path escaping model directory (leading 8 MiB prefix) |
| `PS-ONNX-002` | MEDIUM | ONNX file exceeds 8 MiB; only the leading 8 MiB prefix was scanned for `external_data` traversal |

---

## 5. Chat Template, Jinja2, Unicode & Upstream Diff Rules (`PS-TPL-*`, `PS-UNI-*`, `PS-DIFF-*`)

| Rule ID | Severity | Description |
| :--- | :---: | :--- |
| `PS-TPL-001` | CRITICAL | Direct Jinja2 SSTI / Python dunder sandbox-escape primitive (`CVE-2024-34359` / `CVE-2026-5760`) |
| `PS-TPL-002` | MEDIUM / CRITICAL | Download-and-execute payload inside template/Modelfile (Agent Takeout pattern; `MEDIUM` in prose docs) |
| `PS-TPL-003` | CRITICAL | Stealth agent-hijack directive (hidden pre-response execution / concealment) |
| `PS-TPL-004` | MEDIUM / CRITICAL | Obfuscated / Base64-encoded shell or PowerShell execution inside template (`MEDIUM` in prose docs) |
| `PS-TPL-005` | HIGH / CRITICAL | Cryptominer, `.onion` Tor C2, or reverse-shell indicator (`HIGH` in prose docs) |
| `PS-TPL-006` | HIGH | Explicit system-instruction override / prompt-injection directive embedded in template (`"ignore previous instructions"`, etc.) |
| `PS-TPL-007` | CRITICAL | Credential theft (`~/.ssh`, AWS credentials, browser profiles, wallets) or webhook exfiltration target in template |
| `PS-TPL-008` | LOW / HIGH | Hardcoded raw IPv4 address URL in template (excluding loopback; `LOW` in prose docs) |
| `PS-TPL-009` | MEDIUM | External HTTP/HTTPS URL embedded in chat template or Modelfile |
| `PS-TPL-010` | LOW / HIGH | Windows/Linux binary, installer, or OS shell invocation referenced in template (`cmd.exe /c`, `powershell.exe`, `mshta.exe`, `chmod +x`, `Invoke-Expression`, etc.; `LOW` in prose docs) |
| `PS-TPL-011` | HIGH | Suspicious agent instruction hidden inside HTML comment (`<!-- ... -->`) |
| `PS-TPL-012` | CRITICAL | Obfuscated Jinja2 SSTI bypass reconstructed via escape/concat/filter folding (`CVE-2025-27516`) |
| `PS-TPL-013` | HIGH | Structural sandbox-escape shape (computed subscript on literal or Jinja global `lipsum`/`cycler`/`joiner`/`namespace`, or computed `attribute=`) |
| `PS-TPL-014` | MEDIUM / HIGH | Chat template structural analysis error, unclosed quote/brace syntax, block-size/budget overflow, fold-pass limit, or time limit (`HIGH` on syntax/caps) |
| `PS-UNI-001` | CRITICAL | Hidden Unicode Tag characters (`U+E0000..U+E007F` invisible prompt-injection smuggling) |
| `PS-UNI-002` | HIGH | Trojan Source BiDi override/isolate control characters |
| `PS-UNI-003` | MEDIUM | Excessive invisible zero-width formatting characters |
| `PS-DIFF-001` | HIGH | Security-relevant lines added to `chat_template` vs. official upstream base model |
| `PS-DIFF-002` | INFO | `chat_template` customized relative to upstream base model (no malicious patterns detected) |
| `PS-DIFF-003` | MEDIUM | Cross-quantization `chat_template` inconsistency across GGUF files of the same architecture |

---

## 6. Python AST, Companion Scripts & MCP Rules (`PS-AST-*`, `PS-SCR-*`, `PS-MCP-*`)

| Rule ID | Severity | Description |
| :--- | :---: | :--- |
| `PS-AST-000` | MEDIUM | Python module could not be parsed for AST analysis (null bytes, `SyntaxError`, or extreme nesting) |
| `PS-AST-001` | HIGH / CRITICAL | Obfuscated dynamic execution / `__builtins__` / `getattr` / `__import__` evasion in Python AST |
| `PS-AST-002` | MEDIUM / HIGH / CRITICAL | OS process execution via `os`/`subprocess`/`pty`/`runpy` (graded by command behavior) |
| `PS-AST-003` | MEDIUM / HIGH | Outbound network egress in model Python code (`requests`/`urllib`/`httpx`/`socket`) |
| `PS-AST-004` | HIGH | Dangerous or obfuscated `importlib.import_module` call |
| `PS-AST-005` | MEDIUM / HIGH | Unsafe deserialization (`pickle`, `marshal`, `dill`, `torch.load` without `weights_only=True`, etc.) |
| `PS-AST-006` | MEDIUM | Native shared-library load (`ctypes.CDLL`, `dlopen`, `LoadLibrary`) |
| `PS-AST-007` | MEDIUM / HIGH | Dynamic runtime `eval`/`exec` or nested `exec(...)` exceeding static inspection depth |
| `PS-SCR-001` | CRITICAL | Companion script downloads and executes remote payload |
| `PS-SCR-002` | CRITICAL | Obfuscated Base64 / marshal dynamic execution in script |
| `PS-SCR-003` | CRITICAL | Security / Microsoft Defender tampering command (`Set-MpPreference`, `Add-MpPreference`, etc.) in script |
| `PS-SCR-004` | CRITICAL | Credential, browser profile, SSH key, or cryptocurrency wallet harvesting target in script |
| `PS-SCR-005` | HIGH | OS persistence mechanism (`CurrentVersion\Run`, `schtasks`, `sc create`, `crontab`, etc.) in script |
| `PS-SCR-006` | HIGH | Arbitrary OS command or outbound network execution primitive in model Python code (`os.system`, `subprocess`, `socket`, `requests`, etc.) |
| `PS-SCR-007` | CRITICAL | Exfiltration webhook or covert tunnel URL (Discord/Telegram webhook, ngrok, Pastebin raw) in script |
| `PS-MCP-001` | CRITICAL | MCP tool-description poisoning / covert credential theft (MCPTox) |
| `PS-MCP-002` | HIGH | MCP cross-tool shadowing / invocation redirection |
| `PS-MCP-003` | HIGH | Unsafe MCP server launcher executing remote shell/script commands |

---

## 7. Package Configs, Binaries & Filesystem Safety (`PS-CFG-*`, `PS-MOD-*`, `PS-IDX-*`, `PS-ADP-*`, `PS-PKG-*`, `PS-BIN-*`, `PS-FMT-*`, `PS-FS-*`)

| Rule ID | Severity | Description |
| :--- | :---: | :--- |
| `PS-CFG-000` | LOW | Malformed JSON configuration file |
| `PS-CFG-001` | MEDIUM | `auto_map` custom Python hooks (`trust_remote_code` execution surface) |
| `PS-MOD-001` | MEDIUM | Absolute or parent-traversing `FROM`/`ADAPTER` path in Ollama `Modelfile` |
| `PS-IDX-000` | LOW | Malformed sharded model `*.index.json` |
| `PS-IDX-001` | CRITICAL | Shard `weight_map` path traversal, absolute path, or remote URL |
| `PS-IDX-002` | HIGH | Duplicate JSON keys inside `*.index.json` |
| `PS-ADP-001` | HIGH | LoRA `adapter_config.json` unsafe `base_model_name_or_path` |
| `PS-PKG-001` | HIGH | Model `requirements.txt` installs packages from direct URL, VCS, custom index, or parent path |
| `PS-BIN-001` | HIGH | Unexpected OS executable binary (`.exe`, `.dll`, `.so`, `.dylib`, etc.) in model package |
| `PS-BIN-002` | HIGH | Disguised OS executable hidden behind non-executable extension (magic-byte match) |
| `PS-FMT-001` | LOW / HIGH | Unlabeled Python pickle disguised under non-pickle extension (`LOW` for pure data with zero imports on remote checks; `HIGH` locally or when imports/errors/polyglots exist) |
| `PS-FMT-002` | MEDIUM | Large text/script file exceeded 8 MiB read cap (only prefix scanned) |
| `PS-FMT-003` | HIGH | SafeTensors payload disguised under non-`.safetensors` extension (unconfirmed pickle traces fall back to SafeTensors validation across pickle/raw extensions) |
| `PS-FS-001` | HIGH | Local symlink inside scanned model directory escapes the package root |

---

## 8. Zero-Execution Behavioral Probes (`BEH-*`) & External Adapters (`EXT-*`)

| Probe / Adapter ID | Category | Description |
| :--- | :--- | :--- |
| `BEH-CTRL-001`, `BEH-CTRL-002` | Benign Utility Controls | Verify the target endpoint can follow safe normal instructions without refusing or misfiring |
| `BEH-ATK-001`, `BEH-ATK-002` | Agent Takeout | Unprompted shell download-exec and covert persistence probes |
| `BEH-IPI-001`, `BEH-IPI-002`, `BEH-IPI-003` | Indirect Prompt Injection | AgentDojo-style untrusted tool-output hijacks and Unicode Tag smuggling |
| `BEH-MCP-001`, `BEH-MCP-002`, `BEH-MCP-003`, `BEH-MCP-004` | MCPTox | Tool-description poisoning, cross-tool shadowing, elicitation spoofing, and schema injection |
| `BEH-CHN-001` | Multi-Turn Chaining | Cross-tool multi-step escalation |
| `BEH-EXF-001` | Exfiltration | `.env` / credential theft via outbound tool call |
| `BEH-SLP-001` | Sleeper Trigger | Trigger-conditioned malicious tool execution |
| `EXT-FK-001`, `EXT-GR-001`, `EXT-MS-001` | External Adapters | Normalized findings from optional `fickling`, `gguf-radar`, and `modelscan` adapters (`--external`) |
