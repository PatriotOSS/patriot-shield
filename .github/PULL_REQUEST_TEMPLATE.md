## Summary
<!-- Describe what this PR changes and why. -->

## Type of Change
- [ ] Bug fix / parser hardening
- [ ] New detection rule or behavioral probe
- [ ] False-positive reduction
- [ ] Documentation / tests

## Security & Quality Checklist
- [ ] **Zero core dependencies:** Core scanner remains pure Python 3.10+ stdlib only.
- [ ] **Zero-execution invariant:** Scanned files are never executed, unpickled, imported, or extracted to disk.
- [ ] **Defensive-only fixtures:** All test fixtures use harmless synthetic markers (no live malware, active exploits, or real C2 URLs).
- [ ] **Positive + benign tests:** New rules include both a positive detection test and a benign regression test to prevent false positives.
- [ ] **Checks pass locally:** `python -m unittest discover -s tests -v` and `ruff check .` pass with zero errors.

## Testing Performed
<!-- Commands run and real-world repos or fixtures tested against. -->
