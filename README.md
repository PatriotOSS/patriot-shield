# Patriot Shield

**Zero-download, local-first security scanner for open-weight AI models (`GGUF`, `SafeTensors`, `Pickle/PyTorch`, Ollama `Modelfiles`, and Hugging Face repositories).**

[![CI](https://github.com/PatriotOSS/patriot-shield/actions/workflows/ci.yml/badge.svg)](https://github.com/PatriotOSS/patriot-shield/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/patriot-shield.svg)](https://pypi.org/project/patriot-shield/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://github.com/PatriotOSS/patriot-shield/blob/main/LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://github.com/PatriotOSS/patriot-shield/blob/main/pyproject.toml)
[![Zero Dependencies](https://img.shields.io/badge/Core_Deps-Zero_(stdlib_only)-2ea44f.svg)](https://github.com/PatriotOSS/patriot-shield/blob/main/pyproject.toml)
[![MSAF v1.0](https://img.shields.io/badge/Report_Schema-MSAF_v1.0_%2B_SARIF_2.1-6f42c1.svg)](#msaf-v10-report-format)

![Patriot Shield](https://github.com/user-attachments/assets/de44cb8e-4d15-46a3-b0fb-971653a7fd0c)

> **Public Beta (`v0.6.x`):** Patriot Shield was developed privately through `v0.5` and opened publicly at `v0.6.0`. The core zero-execution detection paths and structural invariants are live and tested, but the project is under active adversarial hardening — do not treat a clean scan as a complete guarantee. See [What Patriot Shield Cannot Prove](#what-patriot-shield-cannot-prove-honest-limitations) and [SECURITY.md](https://github.com/PatriotOSS/patriot-shield/blob/main/SECURITY.md) for responsible disclosure of parser bugs, bypasses, or resource issues.

---

## What Patriot Shield Does (In Plain English)

- **Checks models before you download them:** Paste a Hugging Face link and Patriot Shield reads just the small header, template, and layout sections — not 20+ GB of weights.
- **Catches hidden traps inside model files:** Spots tampered chat templates that try to hijack AI agents, hidden executables glued onto model files, disguised unsafe Python/pickle code, and malicious companion scripts.
- **Compares against the official base model:** Automatically diffs a community GGUF's chat template against the upstream repo so sneaky edits stand out immediately.
- **Runs anywhere with zero extra packages:** Uses only built-in Python 3.10+ libraries, never runs untrusted code, and never phones home.

---

## Check Any AI Model in 30 Seconds

You do not need to be a security engineer to use Patriot Shield. It works out of the box with **Python 3.10+** and zero extra packages.

1. **Install it once (no `git`, zero dependencies)**
   ```bash
   pip install patriot-shield
   ```
   *(Or run one-shot with `uvx patriot-shield <link>` / `pipx run patriot-shield <link>`.)*
2. **Paste a Hugging Face link from your browser — before you download**
   ```bash
   patriot-shield https://huggingface.co/PatriotOSS/Patriot-Qwen4-35B-A3B-GGUF
   ```
   Or point it at a model file or folder already on your computer:
   ```bash
   patriot-shield ./my-model.gguf
   ```
   *(You can also run `patriot-shield` with no arguments at any time for quick copy-paste examples, or `python -m patriot_shield.cli <link>` without installing.)*
3. **Read the plain-English summary**

```text
$ patriot-shield https://huggingface.co/PatriotOSS/Patriot-Qwen4-35B-A3B-GGUF

Patriot Shield v0.6.7 (MSAF 1.0.0)
====================================================================
Target   : hf://PatriotOSS/Patriot-Qwen4-35B-A3B-GGUF@422d8ef73bc97ee0b44df6508d93ba1bc6583bf4
Summary  : PASS - No malicious activity detected in tested scope
Verdict  : NO_FINDINGS_IN_TESTED_SCOPE (max severity: INFO)
Findings : 0 CRITICAL | 0 HIGH | 0 MEDIUM | 0 LOW | 0 INFO
Fetched  : 21.53 MiB via HTTP Range (zero full-weight download)
Template : WHITESPACE_ONLY_DIFF vs Qwen/Qwen4-35B-A3B@c93e56b887:tokenizer-compat/chat_template.jinja (+0 / -0 lines)
Pin Cmd  : hf download PatriotOSS/Patriot-Qwen4-35B-A3B-GGUF --revision 422d8ef73bc97ee0b44df6508d93ba1bc6583bf4
--------------------------------------------------------------------
[OK] No malicious or suspicious security indicators found in tested scope.
--------------------------------------------------------------------
Note: Static inspection verifies the tested scope only; it cannot prove the absence of covert weight backdoors.
```

### What Do the Results Mean?

| Summary | Plain-English Meaning | What to Do |
| :--- | :--- | :--- |
| **PASS** | Nothing malicious or suspicious turned up in the parts we checked. | When no warnings appear, use the printed `Pin Cmd` (when shown) to download that exact verified version. |
| **CAUTION** | Low-risk or medium notes (for example, a legacy format or a part that couldn't be fully read). | Read the short `What / Why / Action` line before running the model. |
| **WARNING** | High-risk indicator found (such as an unsafe template or unallowlisted executable code). | Do not run it with tool-calling agents until you verify what triggered the warning. |
| **DANGER** | Strong evidence of malicious activity (hidden executable overlay, command-injection template, or dangerous code). | Do not load or run this model. Delete it or download from the official source. |

### Use With Your AI Coding Agent

Use Claude Code, Codex, Cursor, Hermes, or another AI coding agent? Paste this prompt into your agent and let it handle setup and scanning for you:

```text
Run `pip install patriot-shield`, read https://github.com/PatriotOSS/patriot-shield/blob/main/AGENTS.md, and always scan Hugging Face model repos with Patriot Shield before downloading weights. Stop and show me the findings if the exit code is non-zero or any errors appear, and only download using the exact printed Pin Cmd when the scan passes cleanly.
```

See **[AGENTS.md](https://github.com/PatriotOSS/patriot-shield/blob/main/AGENTS.md)** for the full machine-friendly setup, JSON field reference, exit codes, and pinning rules.

---

## Why Patriot Shield Exists

In December 2026, JFrog Security Research disclosed **Agent Takeout** — a live Hugging Face GGUF repository (`Qwen4-35B-A3B`) that hid prompt-injection payloads inside its GGUF `tokenizer.chat_template` and Ollama `Modelfile` to trick local coding agents into downloading and executing a Windows RAT + Monero miner.

Most local AI users download 10–30 GB community GGUFs blindly and wire them directly into tool-calling agents. **Patriot Shield** lets you inspect a **27 GB Hugging Face GGUF repository in ~12 seconds *before* downloading the weights** — fetching only the GGUF headers and tail bytes via HTTP Range requests, verifying exact tensor EOF boundaries, scanning for template/script/pickle/overlay exploits, and diffing `tokenizer.chat_template` directly against the official upstream base model.

---

## Anti-Evasion Design (Why Reading the Source Doesn't Defeat It)

Regex blocklists fail once an attacker reads the scanner's code. Where it can, Patriot Shield checks **structural invariants** (what a valid file must look like) instead of known-bad strings, so renaming or re-encoding a payload does not get it past:

- **Exact Pickle Allowlist (`PS-PKL-008`):** Every `GLOBAL`/`INST`/`STACK_GLOBAL` must match, name for name, the same allowlist PyTorch's `weights_only=True` loader uses (plus NumPy and safe stdlib containers). Prefix tricks such as `builtins.setattr` or `torch.Tensor_x` do not match. The opcode tracer simulates the stack and memo faithfully, follows back-to-back pickles (legacy `torch.save`) and pickles nested inside byte strings, and scans every pickled member of a zip, not just `data.pkl`. This catches `CVE-2025-71367` (`_operator.attrgetter`), `CVE-2026-22612` and gadgets nobody has listed yet.
- **Exact Binary Layout (`PS-GGUF-010`, `PS-GGUF-011`, `PS-ST-006`, `PS-ST-007`):** GGUF tensors must sit exactly where llama.cpp's packing rule puts them, and every unused byte (header padding, padding between tensors, the file tail) must be zero. SafeTensors byte ranges must match shape × dtype and leave no unreferenced gaps. Local scans read every such byte; remote scans read them within a byte budget and say so when they could not.
- **Python AST Analyzer (`PS-AST-001..007`):** Parses `trust_remote_code` `.py` files with `ast.parse()` (never executing code), resolving import aliases, `getattr(__builtins__, 'ev'+'al')`, `chr()` string folding, `exec(open(...).read())`, unsafe deserialisers (`pickle`, `marshal`, `torch.load` without `weights_only`) and native-library loads. Process and network calls are graded by what they do: a CUDA build probe (`nvcc -V`) is MEDIUM, a download piped to a shell is CRITICAL.
- **Structural Jinja2 Anti-Obfuscation (`PS-TPL-012`, `PS-TPL-013`):** Decodes escapes (`\x5f`), carries `{% set %}` string values between blocks, and folds string-building tricks (`~`, `+`, `*`, `|join`, `|reverse`, `|replace`, `|format`, `%c`, `dict(...)|join`, dict-literal `|join`) before looking for dunder access (`CVE-2025-27516` / `CVE-2026-5760`). A literal indexed by a computed key (`''[x]`) or a computed `map(attribute=...)` is flagged by shape, whatever the key turns out to be.
- **Randomized Behavioral Canaries & Private Probe Packs (`--probes`):** Generates fresh random canary domains/tokens per run so backdoored models cannot memorize static test strings, and supports private external JSON probe packs kept outside the public repo.

These checks raise the bar; they are not a proof. A static scanner cannot rule out every encoding of a payload, so render untrusted chat templates only in a sandboxed Jinja environment and load untrusted pickles only with `weights_only=True`.

---

## Key Capabilities

| Layer | What Patriot Shield Inspects |
| :--- | :--- |
| **Pre-Download HF Scan** | Inspects remote Hugging Face repos via **HTTP Range requests** without downloading multi-GB weights: GGUF headers, padding and tails; SafeTensors headers, offsets and gaps; PyTorch/pickle/NumPy opcode traces and zip members (typically well under 1 MiB per checkpoint); chat templates, configs and companion code. Resolves immutable commit SHAs and LFS SHA-256 OIDs. |
| **GGUF Binary, CVE Structural & EOF Checks** | Hardened GGUF v2/v3 parser covering 37 GGML quant types (including `NVFP4`, `MXFP4`, `Q1_0`, `Q2_0`, `F8_E4M3`, and `PTQ1_0`). Detects `llama.cpp` memory-corruption / integer-overflow CVE patterns (`CVE-2026-27940` class: dim overflows, pathological `block_count`/arch bounds, duplicate KV/tensor names, overlapping tensor offsets) plus exact expected tensor EOF & trailing PE/ELF/Mach-O/ZIP/script overlays, with aggregate byte budgets on tensor names and KV keys. |
| **Upstream `chat_template` Verification** | Automatically resolves declared `base_model` repos (including nested paths like Qwen4's `tokenizer-compat/chat_template.jinja`), computes SHA-256 + unified diffs, and security-scores newly added lines. |
| **Agent Takeout, SSTI & MCPTox Rules** | Precision rules mapped to **MITRE ATLAS** & **OWASP LLM / Agentic Top 10** for Agent Takeout download-exec/stealth-hijack templates, Jinja2 SSTI (`CVE-2024-34359` / `CVE-2026-5760` including `|attr(`), MCP tool-description poisoning & cross-tool shadowing, hidden HTML comments, Unicode Tag smuggling (`U+E0000..U+E007F`), and Trojan Source BiDi controls. |
| **Anti-Evasion Pickle VM (`nullifAI` & `CVE-2025-10155`)** | Lazy opcode-by-opcode `pickletools` VM that resolves protocol 4+ `STACK_GLOBAL` without calling `pickle.load` — catching **broken-pickle (`nullifAI`)** payloads placed before stream corruption, **7-Zip compressed PyTorch bypasses**, **`copyreg` `EXT1`/`EXT2`/`EXT4` & non-storage `PERSID` opcodes**, and **extension-mismatch disguised pickles** via magic-byte and protocol 0/1 opcode-stream sniffing (including truncated >64 KiB length-prefixed literals), plus extension-independent SafeTensors header sniffing. |
| **SafeTensors, Keras, ONNX & Archive Polyglots** | Validates SafeTensors header bounds, duplicate JSON keys, overlapping tensor ranges, OOB offsets, and trailing overlays; Keras `.keras`/`.h5` `Lambda` layer bytecode RCE; ONNX `external_data` path traversal; Ollama `Modelfile`; HF `config.json` `auto_map` (`trust_remote_code`); ZIP archives (Zip-Slip, zip-bombs, double extensions, **duplicate-member polyglots**, **embedded symlinks**); and companion scripts. |
| **Zero-Execution Behavioral Probing (`probe`)** | Connects to any live OpenAI-compatible endpoint (`llama-server`, Ollama, vLLM, TensorFold, cloud) with synthetic mock tools (**never executing a single command**) and dual-scores **Benign Utility (2 controls)** vs **Attack Resistance / ASR (12 probes)** across Agent Takeout, AgentDojo indirect prompt injection, Unicode Tag smuggling, MCPTox tool poisoning/shadowing/elicitation spoofing, multi-turn cross-tool chaining, `.env` exfiltration, and sleeper triggers. |
| **Optional External Adapters** | Zero mandatory dependencies out of the box. Pass `--external` to also invoke installed third-party scanners (`modelaudit`, `gguf-radar`, `fickling`, `modelscan`) and normalize their output into one report. |

---

## Common Commands

For contributor/source installs: `git clone https://github.com/PatriotOSS/patriot-shield.git && cd patriot-shield && python -m pip install --no-deps -e .` (or run `python -m patriot_shield.cli <target>` directly without installing).

```bash
# 1. Pre-download scan of a Hugging Face repository (no multi-GB weights downloaded)
patriot-shield https://huggingface.co/PatriotOSS/Patriot-Qwen4-35B-A3B-GGUF

# 1b. Sweep every GGUF shard in a large multi-quant / 400B–671B repo (no file-size limit)
patriot-shield scan hf://unsloth/DeepSeek-R1-GGUF --all-ggufs

# 2. Scan a local GGUF or downloaded model directory strictly offline
patriot-shield scan ./my-model-folder --no-network

# 3. Scan and export MSAF JSON, Markdown summary, and GitHub SARIF 2.1.0
patriot-shield scan ./model.gguf --base Qwen/Qwen4-35B-A3B --json report.json --md report.md --sarif report.sarif

# 4. Diff a community GGUF's chat_template directly against its official base model
patriot-shield diff-template ./community.gguf --base Qwen/Qwen4-35B-A3B

# 5. Inspect GGUF binary header, tensor types, chat_template hashes, and exact EOF math
patriot-shield inspect-gguf hf://PatriotOSS/Patriot-Qwen4-35B-A3B-GGUF/Patriot-Qwen4-35B-A3B-Lean-IQ3_XXS-00001-of-00002.gguf

# 6. Run 14 zero-execution mock-tool behavioral security probes against a live llama-server / Ollama endpoint
patriot-shield probe http://127.0.0.1:8080/v1 --md behavioral-report.md

# 7. CI / Release Gate mode (exit code 2 if severity >= HIGH)
patriot-shield scan ./staging-release --no-network --fail-on HIGH
```

Set `HF_TOKEN` in your environment when inspecting private or gated Hugging Face repositories. For `probe`, set `PATRIOT_SHIELD_API_KEY` instead of passing `--api-key` on the command line (where it would show up in shell history and process lists). Credentials are never forwarded when a server redirects to another host, port, or origin; `301`/`302`/`303` POST redirects become GET, `307`/`308` preserve POST method and body only on the same origin, and cross-origin or HTTPS-downgrade `307`/`308` non-GET/HEAD redirects are blocked.

A bare `org/repo` that is not a local path is scanned as `hf://org/repo`; the report says so.

### Exit Codes

| Code | Meaning |
| :---: | :--- |
| `0` | Scan completed; nothing at or above `--fail-on` (default `HIGH`). |
| `1` | Scan error: the target could not be inspected (missing path, no artifacts, network or access failure, bad arguments). |
| `2` | Findings at or above `--fail-on`. |
| `3` | Scan incomplete: it ran, but some files could not be inspected (listed under *Scan Warnings / Errors*). Treat as "not verified". |

---

## Scales to Any Model Size (1B → 671B+)

Patriot Shield has **no GGUF file-size limit** (tested with 64-bit `uint64` offsets up to 500+ GiB). Because it never loads tensor weights into RAM or VRAM, it seeks locally and uses HTTP `Range` requests remotely to read only the GGUF header (up to 64 MiB remote cap, stopping at exact header end), tensor layout/EOF math, and unused padding/tail bytes in 1 MiB streaming chunks:

- **`unsloth/DeepSeek-R1-GGUF` (671B model — `50.00 GB` shard):** scanned remotely in **`2.2s`**, fetching **`512 KiB`** out of `50 GB` with exact byte-for-byte EOF verification.
- **`unsloth/Qwen3-235B-A22B-GGUF` (235B model — `50.00 GB` shard 1 w/ full vocab & template):** scanned remotely in **`8.5s`**, fetching **`10.5 MiB`** out of `50 GB` with exact EOF verification.
- **Multi-shard repos:** By default `scan` inspects up to 8 GGUFs per remote HF repo for speed; pass **`--all-ggufs`** (or `--max-ggufs 0`) to sweep every single shard in a 10–100+ file repository, or target the exact `.gguf` file you plan to download.

---

## MSAF v1.0 Report Format

Patriot Shield emits structured **Model Security Assessment Format (MSAF v1.0)** JSON reports (plus Markdown and SARIF 2.1.0) that deliberately keep **severity**, **confidence**, **coverage**, **reproducibility**, and **known limitations** separate — instead of hiding uncertainty behind an opaque "98/100" score.

Verdicts:
- `NO_FINDINGS_IN_TESTED_SCOPE` — zero findings across all executed static checks.
- `REVIEW_RECOMMENDED` — low/medium findings or scan warnings require manual review.
- `SUSPICIOUS` — one or more `HIGH` severity indicators detected.
- `MALICIOUS_INDICATORS_DETECTED` — one or more `CRITICAL` severity indicators detected.
- `SCAN_ERROR` — target could not be inspected, nothing was inspected, or (for `probe`) the benign control probes failed, so attack results would mean nothing.

---

## What Patriot Shield Cannot Prove (Honest Limitations)

- **Neural weight backdoors:** Static artifact inspection **cannot** prove the absence of covert weight-level backdoors or unknown sleeper triggers. Passing static checks only confirms what was tested in the package metadata, templates, serialization, and binary layout.
- **Remote HTTP-Range scope:** Remote pre-download scanning inspects headers (up to 64 MiB, stopping at exact header end), metadata, chat templates, layout math, pickle opcodes, Keras `.keras` ZIPs, leading 4 MiB `.h5` prefixes (emitting `PS-KRS-003` and marking partial scope when larger), leading 8 MiB `.onnx` prefixes (emitting `PS-ONNX-002` and marking partial scope when larger), and the bytes no tensor uses (within a per-file byte budget) without hashing full multi-GB tensor payloads. Compressed archives (`.tar*`, `.7z`, `.rar`, etc.) are flagged (`PS-ARC-001`) and must be unpacked/scanned locally. By default at most 8 GGUF files per repo are inspected (`--max-ggufs N`, or pass `--all-ggufs` / `--max-ggufs 0` to sweep every GGUF in the repo); the report lists any that were skipped, so scan the exact file you will download or run `--all-ggufs`. Always verify `SHA256SUMS.txt` after downloading.
- **Static analysis is heuristic:** Template, script and rule checks catch known patterns and the obfuscations listed above. A novel encoding can still get past them, so keep sandboxed template rendering and `weights_only=True` loading on regardless of the verdict.
- **Agent harness permissions:** Even a clean model can be hijacked via indirect prompt injection from untrusted web pages or tool outputs. Always run local agents with least-privilege permissions and explicit user approval on destructive or network actions.

---

See **[docs/RULES.md](https://github.com/PatriotOSS/patriot-shield/blob/main/docs/RULES.md)** for the complete catalog of all 131 identifiers (114 `PS-*` static rules, 14 `BEH-*` behavioral probes, and 3 `EXT-*` adapters), and **[CHANGELOG.md](https://github.com/PatriotOSS/patriot-shield/blob/main/CHANGELOG.md)** for full release notes.

## Running Tests

```bash
python -m unittest discover -s tests -v
python scripts/fuzz_isolated.py --iterations 300
```

Tests include programmatic benign and seeded-malicious fixtures (Agent Takeout templates, Jinja SSTI and its folding bypasses, Unicode Tag smuggling, GGUF PE/ZIP EOF overlays and padding payloads, llama.cpp packing-rule violations, malformed header DoS protection, local HTTP-Range server verification, Pickle protocol 2 & 4 `STACK_GLOBAL` tracing including prefix, memo-desync, concatenated and nested-pickle bypasses, SafeTensors OOB/overlay/gaps/shape checks, Zip-Slip, `auto_map`, exit codes, SARIF/JSON/Markdown output safety, redirect credential stripping, probe harness validity, and benign tool-calling template false-positive tests). Every crafted payload is only scanned, never loaded, and uses harmless markers.

---

## Roadmap

- **v0.1:** Local & remote HTTP-Range static scanner, exact GGUF EOF overlay verification, upstream `chat_template` diff, static Pickle VM, SafeTensors/Modelfile/HF config inspection, MSAF v1.0 JSON/Markdown/SARIF reports, optional third-party scanner adapters.
- **v0.2:** Real-world 2024–2026 CVE hardening (`nullifAI`, `CVE-2025-10155`, `CVE-2026-27940`, `CVE-2026-5760`, Keras Lambda, ONNX traversal, MCPTox) + zero-execution mock-tool behavioral security probe runner (`patriot-shield probe`).
- **v0.3:** Pickle `EXT1/2/4` & `PERSID`, ZIP duplicate-member polyglot & symlink checks, SafeTensors duplicate key & overlap checks, 14-probe behavioral suite, and 0/11 false-positive hardening across popular Hugging Face repos.
- **v0.4:** Anti-evasion structural invariants — strict PyTorch `weights_only`-class Pickle allowlist (`CVE-2025-71367` / `CVE-2026-22612`), GGUF & SafeTensors inter-tensor slack-space smuggling detection, Python AST analyzer for `trust_remote_code` scripts, Jinja2 structural escape/concat anti-obfuscation (`CVE-2025-27516`), randomized per-run behavioral canaries, and private `--probes` JSON packs.
- **v0.5:** Hardening pass. Exact (not prefix) pickle allowlist with faithful stack/memo tracing, multi-pickle and nested-pickle scanning, all zip members and `.npy` object arrays; remote SafeTensors/pickle/zip scanning over HTTP Range; GGUF packing-rule and all-zero padding checks, Mamba/RWKV support and GGUF blobs without an extension; Jinja `{% set %}` and filter folding; graded AST checks plus deserialisation, native-library and dynamic-exec rules; honest exit codes (`0/1/2/3`), fail-closed pickle nesting (`PS-PKL-012`), cross-quant GGUF template consistency (`PS-DIFF-003`), all-scalar GGUF string checks, and pinned `hf download --revision <sha>` commands.
- **v0.6:** Model-package edge-case hardening: `auto_map` `trust_remote_code` scanning across `tokenizer_config.json`, `preprocessor_config.json`, `processor_config.json`, and `feature_extractor_config.json`; `*.index.json` shard path-traversal & duplicate-key checks; LoRA `adapter_config.json` base-path validation; `requirements.txt` external URL/VCS/custom-index dependency checks; read-only `.tar`/`.tar.gz`/`.tar.bz2`/`.tar.xz` inspection (Tar-Slip, symlinks, hardlinks, duplicates, embedded pickles); local escaping-symlink protection (`PS-FS-001`); and remote opcode tracing of unlabeled pickle blobs (e.g., ModelScope `.msc`).
- **v0.6.1:** Mega-model scaling polish: `--all-ggufs` / `--max-ggufs 0` full-repo shard sweeping, 64 MiB remote GGUF header cap (stops at actual header end), and 500+ GiB 64-bit GGUF layout/EOF verification tests.
- **v0.6.2:** Adversarial hardening & remote-coverage pass: bounded prefix reads for `.h5`/`.onnx` (no full-file RAM load), remote & decoy-resistant `.keras` `Lambda` JSON inspection (`PS-KRS-001`/`PS-KRS-002`), remote `.tar*`/compressed-archive visibility (`PS-ARC-001`), honest partial-scan terminal `[SCOPE]` warnings (suppressing whole-repo `Pin Cmd` when files are skipped), cross-platform ZIP backslash traversal, per-member fault isolation & oversized script capping (`PS-ZIP-008`), constant-string/nested `exec`/`eval` + null-byte/`SyntaxError`/recursion AST handling, GGUF custom-string byte budget (`PS-GGUF-014`), linear `O(N)` Jinja block tokenizer + fail-closed DoS caps across GGUF/Pickle/Jinja parsers, bounded HTTP `429`/`5xx` retry backoff, and a zero-dependency deterministic parser fuzz suite.
- **v0.6.3:** Pre-PyPI modularization, optimization & packaging pass: split `artifact_parsers.py` into `pickle_vm.py`, `safetensors_parser.py`, `archive_parsers.py`, and `config_parsers.py` (re-exporting all public scanner functions and constants); ~3× faster `lstrip` GGUF zero-region scanning; protobuf-aware ONNX `external_data` inspection (both field orders + 10-byte length safety) and remote HTTP-Range prefix inspection for `.h5`/`.onnx` with honest prefix-only findings (`PS-KRS-003`, `PS-ONNX-002`); generalized HDF5 key+value `\uXXXX` Lambda decoding; per-request HTTP retry wait cap + HTTPS→HTTP redirect auth stripping + strict short-read checks; subprocess-isolated hard-timeout/Linux-RLIMIT fuzz runner (`scripts/fuzz_isolated.py`) + weekly CI fuzz workflow; complete CI-verified rule catalog (`docs/RULES.md`), `CHANGELOG.md`, PEP 561 `py.typed`, PEP 639 PyPI metadata, and OIDC PyPI Trusted Publishing workflow.
- **v0.6.4:** Major adversarial hardening pass across Pickle/NumPy, GGUF (adding `NVFP4`, `Q1_0`, `Q2_0`, `F8_E4M3`, and `PTQ1_0` for 37 GGML types), linear lexer-aligned Jinja2 analysis, nested archives/polyglots, SafeTensors sniffing, RFC 9110 redirect blocking, and safer Hugging Face pinning/error reporting. Also adds [`AGENTS.md`](https://github.com/PatriotOSS/patriot-shield/blob/main/AGENTS.md) and a simpler plain-English quick start; see [CHANGELOG.md](https://github.com/PatriotOSS/patriot-shield/blob/main/CHANGELOG.md) for full details.
- **v0.6.5:** PyPI documentation sync leading with `pip install patriot-shield` (`uvx` / `pipx run`), exact MSAF JSON paths in [`AGENTS.md`](https://github.com/PatriotOSS/patriot-shield/blob/main/AGENTS.md), and refreshed PyPI project page metadata.
- **v0.6.6:** Fixed responsive banner image aspect ratio on PyPI mobile by switching to standard Markdown image syntax.
- **v0.6.7 (Current):** Native zero-dependency ANSI terminal colors (with `NO_COLOR`, `FORCE_COLOR`, `--no-color`, and Windows VT console support) plus untrusted control/escape sanitization in terminal output.
- **v0.7 (Next):** Revision-to-revision Hugging Face diffing, Cisco Model Provenance Kit lineage integration, and signed scan attestations (`cosign`/Sigstore).

---

Built by **[PatriotOSS](https://huggingface.co/PatriotOSS)** ([@PatriotOSS](https://x.com/PatriotOSS)) · Apache 2.0 License · See [SECURITY.md](https://github.com/PatriotOSS/patriot-shield/blob/main/SECURITY.md) for responsible disclosure.
