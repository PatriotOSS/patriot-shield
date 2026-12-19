# Changelog

All notable changes to **Patriot Shield** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html) (`0.x` public beta until `1.0.0`).

> **Note:** Versions `0.6.0` through `0.6.3` were released rapidly during the initial public beta launch on `2026-12-18` (following private development through `v0.5`).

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
