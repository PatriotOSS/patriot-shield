# Changelog

All notable changes to **Patriot Shield** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html) (`0.x` public beta until `1.0.0`).

> **Note:** Versions `0.6.0` through `0.6.3` were released rapidly during the initial public beta launch on `2026-12-18` (following private development through `v0.5`).

---

## [0.6.7] - 2026-12-19

### Added
- **Native zero-dependency ANSI terminal colors:** Automatically colorizes interactive TTY terminal summaries (`PASS` green, `CAUTION`/`WARNING` yellow, `DANGER`/`CRITICAL` red, cyan labels, muted gray dividers/notes) on Linux, macOS, and Windows (enabling VT processing via `ctypes`). Respects `NO_COLOR`, `CLICOLOR=0`, `TERM=dumb`, `FORCE_COLOR`, and `--no-color`, and never emits ANSI sequences into `json`, `md`, `sarif`, or written files.

### Security
- **Terminal escape sanitization:** `_sanitize_tty` neutralizes C0/DEL/C1 control characters and escape sequences in untrusted dynamic fields (`target`, `location`, `title`, `detail`, `evidence`, `remediation`, `errors`, `limitations`) so a hostile model cannot spoof terminal colors or inject CSI/OSC sequences.

---

## [0.6.6] - 2026-12-19

### Fixed
- **Responsive banner on PyPI mobile:** Replaced hardcoded `width="1672" height="941"` HTML `<img>` attributes in `README.md` with standard Markdown image syntax so the banner preserves its 16:9 aspect ratio on narrow mobile screens.

---

## [0.6.5] - 2026-12-19

### Changed
- **PyPI documentation sync:** Streamlined `README.md` to lead with `pip install patriot-shield` (plus one-shot `uvx patriot-shield` / `pipx run patriot-shield`), added the PyPI badge, and removed duplicate install blocks so the published PyPI project page reflects the simpler zero-`git` workflow.
- **Exact MSAF JSON paths in `AGENTS.md`:** Documented `counts`, `coverage`, `limitations`, `subject.revision`, and `subject.metadata.pinned_download_cmd` matching `schema.py` verbatim.

---

## [0.6.4] - 2026-12-19

### Security & Hardening
- **Protocol 0/1 & >64 KiB literal pickle sniffing with false-positive confirmation:** `looks_like_pickle_magic` uses lightweight stack/memo validation (including `POP` of `MARK`, `POP_MARK`, identifier validation for both `GLOBAL`/`INST` module and attribute names, rejecting bare 2-opcode non-dangerous `GLOBAL`+`STOP` and trailing non-pickle text on strict text sniffing, and STOP-less/broken streams reaching an executing opcode or dangerous global) to detect disguised protocol 0/1 opcode streams and >64 KiB literals locally, inside ZIP/TAR members, inside nested bytes literals, and over remote HTTP Range. Only genuinely truncated >=64 KiB literal prefixes fall back past strict text checks (preventing false positives on large prose/vocab files). `.bin` files trace directly without sniffer veto while preserving bare-import detection (`PS-PKL-008`) and ignoring isolated 1-opcode broken hits on raw data; compressed `.bin`/`.joblib`/`.pkl` payloads fall through to emit `PS-PKL-010` while `BZh`/compression-magic-prefixed real pickles still trace first.
- **Extension-independent SafeTensors sniffing (`PS-FMT-003`) & polyglot precedence:** Detects valid SafeTensors headers disguised under non-`.safetensors` extensions locally and remotely while always running pickle inspection first so pickle/SafeTensors polyglots cannot bypass `PS-PKL-001`. Reuses default-block HTTP-Range readers (plus NUL-gated detection on small text/JSON files) and skips `PS-FMT-003` on extensionless content-hash blobs.
- **Pickle VM, stack confirmation & aggregate ops budgeting:** Replaced `_CappedReader` rereads with a buffered zero-reread byte cap covering `read`/`readline`/`peek` and clipped continuation-pickle detection, preventing attacker-declared `BINBYTES8` length allocations and overlapping lookahead amplification. Eliminated quadratic `_MARK in stack` checks in `INST`/`OBJ` and required a class operand above `MARK` before counting `OBJ` as executable. Capped stored/reported symbol lengths (`MAX_PICKLE_SYMBOL_LEN=256`), unique evidence entries per category (`MAX_PICKLE_EVIDENCE_ITEMS=64`), error text length, and tracked tuple depth/width (`MAX_TUPLE_TRACK=8`) with `reprlib.Repr` formatting. Tracked frame- and memo-aware operand-stack validity across traced pickles (routing non-stack-valid and trivial pure-data SafeTensors header collisions such as 11,824-byte `0.`, 11,912-byte `\x88.`, and 28,456-byte empty-`MARK` `OBJ` headers to `PS-FMT-003`, rejecting empty-stack memo writes and cross-mark underflows, requiring stronger confirmation for broken `PERSID` streams so benign PGM headers stay clean, and keeping ambiguous broken raw binaries clean), parsed structured NumPy dtype descriptors recursively so numeric struct arrays stay quiet while object fields remain traced, separated stream `OSError` failures from malformed pickles (`PS-PKL-009` + `meta["io_error"]`), aligned compressed `.bin` probes with `.pkl`/`.joblib` standalone and inside ZIP/TAR (`PS-PKL-010`, preserving `trailing_zip_error` on compressed `.bin`), required confirmation for heuristic-only nested byte-string candidates while keeping explicit headers and >64 KiB payloads caught, deduplicated nested pickle blobs by BLAKE2b hash (`MAX_NESTED_PICKLES=2048`, `MAX_NESTED_TOTAL_BYTES=64 MiB`), enforced recursive shared nested-ZIP byte (reserved on failed reads) and entry caps with parse-error reporting (`PS-PKL-009`/`PS-PKL-000`), and checked `MAX_PICKLE_OPS` before decoding each opcode across nested calls and back-to-back lookaheads so aggregate budgets never go negative.
- **GGUF aggregate name/key budgets & corroborated unknown-type span checks:** Added UTF-8 byte budgets for GGUF tensor names (`PS-GGUF-015`) and metadata keys (`PS-GGUF-016`), capped duplicate/overflow/padding findings (`MAX_DUP_LIST=32`, `MAX_PADDING_FINDINGS=16`), excluded unknown-size tensor spans between known tensors from padding scans (`PS-GGUF-010`) while running corroborated executable/archive magic checks on mid-file unknown-type spans (up to 32 spans, bounded budget, setting `unknown_span_unverified` / `PS-GGUF-013` on partial/capped/failed/skipped spans) and independently scanning the final 64 KiB window after trailing unknown-type tensors (marking failed, short, or uninspected-middle-gap tail spans as `unknown_span_unverified` / `PS-GGUF-013`) with full-sample corroborated checks for PE (`MZ`+`PE\0\0`), ELF (`e_type`/`e_machine`), ZIP (incl. zstd/AES), 7z, RAR, Mach-O (32/64/fat), and 128-byte-bounded shebangs (including `#! /bin/` and `#!/usr/local/bin/`). Drops bare 2-byte GZIP inside raw unknown-type spans to avoid false positives, emits `PS-GGUF-013` (`MEDIUM`) when a span exceeds the inspection budget, and coalesces clustered remote padding gaps (including gaps below `general.alignment`) into up to `MAX_REMOTE_PADDING_REGIONS=64` Range windows.
- **Jinja2 linear lexer-aligned parsing, ReDoS fixes & method folding:** `_iter_jinja_blocks` skips `{# ... #}` comments and `{% raw %}...{% endraw %}` blocks, balances `()[]{}` inside blocks, never rescans to EOF after a missing closer, caps single blocks at `MAX_JINJA_BLOCK_CHARS=65,536`, and emits fail-closed `PS-TPL-014` (`HIGH`) on unclosed quote/brace syntax, block-size overflow, fold-pass limit (`MAX_FOLD_PASSES=32`), dict value extraction overflow (64 unique canonical rendered expressions counted separately from the main block), or in-loop timeout (`5.0s`). Replaced the string-literal regex with a single-pass `O(N)` scanner, replaced `dict(k=v)|join`/`{...}|join`/`sep.join({...})` and computed-`attribute=` regexes with linear balanced/stack scanners (no 256-char cap or value narrowing), preserved list semantics for dict `|list` (plus list `|first`/`|last` folding), added size guards on both `|replace` and `.replace()` (supporting `count=` and 9-digit counts), kept `{% set %}` literals for `PS-TPL-012`, replaced full-scope copies with linear-memory per-scope undo deltas and O(1) shadow counts across `for`/`macro`/`with` using linear parenthesis-balanced parsers (supporting parenthesized tuple loop/`set`/`with` targets, `for ... if` filter scoping under target bindings, `for ... else` binding restoration, sequential macro-default evaluation with preceding parameters in scope, and balanced `macro`/`with`/`set` clauses) while evaluating `set`/loop-iterable/macro-default/`with` expressions against enclosing bindings first and clearing obsolete `mixed_vars` on unconditional literal reassignment, replaced template-wide `set_sources` suppression with per-variable `var_clear_sources` tied to variables actually referenced in the block, required lookup/callable/exact-assignment context for ambiguous reconstructed exec words (`system`, `eval`, `exec`) so formatted prompt role labels such as `<|system|>` stay quiet, added folding for dict literals, `dict(k=v)`, `str.join`, `|reverse`/`[::-1]`/`|list`, constant ternary, safe positional/keyword `str.format` (`!s`/`:s`), `str.replace`, case/strip methods, and 9-digit signed string slice/index, and flagged computed subscripts on Jinja globals (`lipsum`, `cycler`, `joiner`, `namespace`) under `PS-TPL-013`.
- **Polyglot, nested-archive & report-size DoS hardening:** Caught prepended-pickle/trailing-ZIP polyglots across `.pt`/`.zip`/`.npz`/`.keras`/`.npy` locally (preserving relative paths on directory scans, surfacing initial-read and trailing-ZIP seek/read errors), inside TAR/ZIP archives (with aggregate ZIP prefix-read budgeting, outer nested-ZIP CRC budget reservation, and skipping redundant trailing probes on exact-size complete numeric `.npy` members even when array bytes contain incidental `PK\x03\x04`, while still catching appended ZIP polyglots and >64 KiB overlays, or `PS-ZIP-008` when oversized), and on remote HF targets (`PS-ZIP-006` + inner ZIP scan; local, archive, and remote trailing-ZIP Range/EOCD and stream I/O errors across `.pt`/`.pkl`/`.bin`/`.npy`/unlabeled blobs surface in `report.errors` and prevent `LOW` downgrade), applied SafeTensors collision and independent sniffing consistently across remote `.npy`, archived ZIP/TAR members (including non-pickle extensions such as `weight.dat`), and unconfirmed/trivial-data pickle extensions (`PS-FMT-003`), skipped reopening rejected bomb `.keras` archives and debited failed reads against aggregate config-read budgets (`PS-KRS-002`), decoupled ZIP member checks so script extensions never mask explicit binary pickle headers and pickle prefixes never mask nested ZIPs or scripts, added bounded recursive nested ZIP/NPZ/Keras inspection (`PS-ZIP-009` at depth > 3, `PS-ZIP-008` on budget cap), isolated TAR per-member parsing failures (including nested `.keras` reopens) so accumulated findings are always preserved, expanded TAR inspection with early decompression-bomb abort, `.txt` sniffing, and honest over-budget/script-truncation tracking (`PS-TAR-004`), capped nested pickle and archive member findings (`MAX_NESTED_FINDINGS=32`, `MAX_ARCHIVE_MEMBER_FINDINGS=64`) while preserving highest omitted severity, and allowed `str` paths in `scan_local_target`.
- **Non-technical usability & Hugging Face URL polish:** Allowed omitting the `scan` subcommand (`patriot-shield https://huggingface.co/...` or `patriot-shield ./model.gguf`), added a zero-argument Quick Start banner, clarified plain-English `LOW`-only `CAUTION` summaries, `[!!]` error notices (never `[OK]` when errors occurred), and `401`/`403`/`404` API hints, updated `parse_hf_target` to handle pasted browser URLs (`www.huggingface.co`, `?download=true`, `#files`, percent-encoded paths, and `/tree/main/<subfolder>`), reject credential-bearing `hf://user:pass@...` authorities, and handle malformed URLs without raising `ValueError`, restricted subfolder `Pin Cmd` to `--include "<prefix>/*"`, centralized end-of-scan generation requiring an immutable 40-hex commit SHA, zero errors, and full scope (rejecting control characters via `fullmatch`/`\Z`), safely double-quoted spaces, handled missing-size remote `.safetensors`/`.keras`/`.zip`/`.h5`/`.onnx`/pickle/NumPy and short remote text reads as errors + partial scope, normalized input once and stripped URL query/fragment/userinfo (replacing malformed URLs with `<scheme>://<malformed-url>`) on error, `[SCOPE]`, and offline report targets, aligned `docs/RULES.md` severities and descriptions (including prose-softened severities checked by `test_all_rule_ids_documented_in_rules_md`), and aligned README examples/branding with `PatriotOSS`.
- **HTTP redirect hardening (`net.py`):** Off-origin detection normalizes default HTTP/HTTPS ports, fails closed on malformed ports, resolves relative `Location` redirects with `urljoin`, and checks HTTPS downgrades and non-HTTP(S) schemes; strips `Authorization`, `Proxy-Authorization`, `Cookie`, `X-API-Key`, `API-Key`, `X-Goog-API-Key`, `X-Auth-Token`, and stale `Host` headers across origins; adds explicit `http_error_308` dispatch for Python 3.10, preserves method on `307`/`308` `GET`/`HEAD` and same-origin `POST` per RFC 9110, and raises `HTTPError` on cross-origin or HTTPS-downgrade `307`/`308` non-`GET`/`HEAD` redirects so private probe bodies are never replayed to another origin.

### Added
- **Newer upstream GGML tensor types:** Added `NVFP4` (`40`), `Q1_0` (`41`), `Q2_0` (`42`), `F8_E4M3` (`43`), and `PTQ1_0` (`143`) to `GGML_TYPES` (37 total), verified against upstream `ggml-org/llama.cpp` block definitions so modern quantized GGUFs verify layout and EOF cleanly without `PS-GGUF-012`/`PS-GGUF-013` false positives.
- **Agent setup guide & simpler docs:** Added [`AGENTS.md`](AGENTS.md) with zero-dependency install, JSON fields, exit codes, and pinning rules for AI coding agents, and simplified `README.md` with a plain-English overview and copy-paste agent setup prompt.

---

## [0.6.3] - 2026-12-18

### Added
- **Modular parser layout:** Split `artifact_parsers.py` into dedicated, auditable modules: `pickle_vm.py`, `safetensors_parser.py`, `archive_parsers.py`, and `config_parsers.py` (`artifact_parsers.py` re-exports all public scanner functions and constants).
- **Remote `.h5` / `.hdf5` & `.onnx` HTTP-Range prefix inspection + honest partial-scope findings:** Remote scans now inspect leading 4 MiB `.h5` prefixes (`PS-KRS-001`) and leading 8 MiB `.onnx` prefixes (`PS-ONNX-001`) over HTTP Range, and emit `PS-KRS-003` / `PS-ONNX-002` (`MEDIUM`) + partial-scope notices whenever a `.h5` (>4 MiB) or `.onnx` (>8 MiB) file exceeds the inspected prefix.
- **Protobuf-aware ONNX `external_data` path inspection:** Handles both protobuf field orders (key before value and value before key), 10-byte length prefixes (`0x0A`), POSIX absolute paths (`/proc/`, `/var/`, `/tmp/`, etc.), Windows drive/UNC paths, and `~/`.
- **Complete rule & probe reference (`docs/RULES.md`):** Documents all 127 identifiers (110 `PS-*`, 14 `BEH-*`, 3 `EXT-*`), enforced bidirectionally by CI (`test_all_rule_ids_documented_in_rules_md`).
- **Subprocess-isolated fuzz runner (`scripts/fuzz_isolated.py`) + weekly CI workflow (`.github/workflows/fuzz.yml`):** Enforces hard wall-clock timeouts, per-input latency limits, explicit `MemoryError` propagation, and Linux `RLIMIT_AS`/`RLIMIT_CPU` caps across 6 fuzz targets (including configs, raw HDF5, and `.npy`).
- **PyPI packaging & Trusted Publishing:** Added PEP 561 `patriot_shield/py.typed`, PEP 639 `license` metadata, `CHANGELOG.md`, tag-vs-version verification, and OIDC-based `.github/workflows/publish.yml`.

### Changed
- **GGUF zero-region scan optimization:** Replaced regex byte scan in `_first_nonzero` with C-level `lstrip(b"\x00")` (~3× faster on large zero-filled padding/tail regions) and guarded sample-extension reads so a follow-up error never discards a confirmed non-zero finding.
- **General HDF5 unicode-escape decoding:** `scan_keras_file` now decodes any `\uXXXX` JSON escape sequence in both the key and value of raw HDF5 `"class_name"` fields (e.g., `"\u0063lass_name": "\u004cambda"`).
- **HTTP transport hardening:** Added per-request `max_total_retry_wait` (default `4.0s`) in `net.urlopen`, stripped `Authorization`/`Cookie` on same-host `https -> http` scheme downgrades, and rejected short HTTP Range reads in `RemoteRangeFile._fetch`.

---

## [0.6.2] - 2026-12-18

### Security & Hardening
- **Bounded prefix reads for `.h5` and `.onnx`:** Fixed full-file `path.read_bytes()` allocation before slicing.
- **Decoy- and escape-resistant `.keras` inspection:** Remote `.keras` scans now run `scan_keras_file` using `zipfile.is_zipfile(fileobj)` (detecting prepended-byte ZIPs), inspect all `config.json` entries (root first, defeating decoy `assets/config.json`), walk decoded JSON for `class_name == "Lambda"`, and fail closed with `PS-KRS-002` (`HIGH`) on unreadable configs or nesting >64.
- **ZIP resilience & cross-platform Zip-Slip:** Normalized backslashes (`..\`) in ZIP member paths on all platforms, isolated per-member exceptions so one corrupt/encrypted entry cannot hide `data.pkl` after it (`PS-ZIP-000` `HIGH` on pickle-capable archives), and capped oversized script members with dedicated rule `PS-ZIP-008`.
- **Linear `O(N)` Jinja2 block scanner:** Replaced regex block matching with a cached linear tokenizer (`_iter_jinja_blocks`) immune to unclosed-`{{` ReDoS, with fail-closed `MAX_JINJA_BLOCKS` (`PS-TPL-014` `HIGH`).
- **Pickle VM & GGUF DoS caps:** Added `MAX_PICKLE_OPS` (fail-closed `HIGH` `PS-PKL-009`), `MAX_PICKLE_STACK` (trims stack while continuing opcode tracing so trailing payloads remain `CRITICAL`), cumulative GGUF nested-array skip cap (`MAX_TOTAL_SKIPPED_ELEMENTS`), and 4 MiB GGUF custom-string byte budget (`PS-GGUF-014` `HIGH`, closing 256-key dummy flooding).
- **Python AST hardening:** Added `PS-AST-000` (`MEDIUM`) on null bytes, `SyntaxError`, and `RecursionError`; added constant-string/bytes `eval`/`exec` analysis and fail-closed double-nested `exec` (`PS-AST-007` `HIGH`).
- **Remote scan honesty & resilience:** Remote `.tar*` and compressed archives now emit `PS-ARC-001`; partial whole-repo scans suppress `Pin Cmd` and print visible `[SCOPE]` notes; added bounded `GET`/`HEAD` retries on `429`/`502`/`503`/`504` and surfaced `/tree` API fallback warnings.
- **Public Beta framing & deterministic fuzz suite:** Added `v0.6.x` Public Beta notice to `README.md` and `tests/test_fuzz_parsers.py`.

### Notable Behavior Change
- `.py` files that fail `ast.parse` with `SyntaxError` (e.g., legacy Python 2 syntax or syntax newer than the running Python version) now emit `PS-AST-000` (`MEDIUM`) rather than silently returning zero AST findings.

---

## [0.6.1] - 2026-12-18

### Added
- `--all-ggufs` / `--max-ggufs 0` full-repository GGUF shard sweeping.
- 64 MiB remote GGUF header safety cap (stopping early at exact header end).
- 500+ GiB 64-bit `uint64` GGUF layout and EOF verification tests.

---

## [0.6.0] - 2026-12-18

### Added
- Initial public beta release of **Patriot Shield** (following private development through `v0.5`).
- Zero-dependency local and pre-download Hugging Face HTTP-Range security scanner for GGUF, SafeTensors, Pickle/PyTorch, Keras, ONNX, Ollama Modelfiles, ZIP/TAR archives, HF configs, shard indexes, LoRA adapters, requirements manifests, and companion scripts.
- MSAF v1.0 JSON, Markdown, and SARIF 2.1.0 reporting, upstream `chat_template` diffing, zero-execution behavioral probing (`probe`), and optional external scanner adapters (`--external`).
