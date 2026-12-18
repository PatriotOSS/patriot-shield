# Security Policy & Threat Model

## Core Design Principles

1. **Read-Only, Zero-Execution Inspection:** Patriot Shield never executes, imports, unpickles, extracts, or loads scanned weights into an inference runtime. All binary parsers (GGUF, SafeTensors, Pickle, ZIP) treat target files as hostile input with strict memory, nesting, string-length, and HTTP-Range byte caps.
2. **No False "100% Safe" Claims:** Passing static inspection yields `NO_FINDINGS_IN_TESTED_SCOPE` — never "safe" or "guaranteed clean". Static artifact analysis **cannot** prove the absence of covert neural-network weight backdoors or unknown sleeper triggers.
3. **Model Artifact vs. Package vs. Deployment:** Every report explicitly identifies what layer was audited, what checks actually ran, what checks were skipped or unavailable, and what limitations remain.
4. **No Paid Suppression:** Findings are evidence-backed, reproducible, and tied to immutable commit hashes / SHA-256 digests.

## Reporting a Vulnerability in Patriot Shield

If you discover a parser crash, resource-exhaustion (DoS) vector, bypass, or false-negative in Patriot Shield itself:

1. Do **not** open a public issue containing an active exploit payload.
2. Report privately via GitHub Security Advisories on `PatriotOSS/patriot-shield` (or contact `@PatriotOSS`).
3. Include a minimal reproduction fixture, expected vs. actual finding, and Patriot Shield version.

## Reporting Malicious Models Found on Hugging Face

If Patriot Shield flags a live malicious model repository on Hugging Face (e.g., an Agent Takeout chat-template hijack or appended binary payload):

- Verify the finding manually by inspecting the `evidence` and `template_diff` fields.
- Report the repository directly to Hugging Face Trust & Safety using the repository's "Report this model" link and include the immutable commit SHA and MSAF JSON report.
