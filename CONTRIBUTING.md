# Contributing to Patriot Shield

Thanks for helping make open-weight AI models safer to inspect and run locally.

Pull requests from the community are welcome. All PRs are reviewed and merged exclusively by the repository maintainer (`@PatriotOSS`), and CI workflows on external fork PRs require maintainer approval before running.

## Engineering Standards

Before opening a pull request, please make sure your changes follow these core invariants:

1. **Zero Mandatory Dependencies:** The core `patriot_shield` package must run on **Python 3.10+ standard library only** across Linux, macOS, and Windows.
2. **Read-Only, Zero-Execution Inspection:** Never `exec`, `eval`, `import`, `pickle.loads`, `torch.load`, or extract untrusted model files. Treat all scanned inputs as hostile and bound memory, recursion depth, string lengths, and HTTP-Range byte budgets.
3. **Zero False Positives on Legitimate Models:** Every new detection rule must be paired with both:
   - a positive synthetic test fixture proving the attack class is caught, and
   - a benign regression test ensuring official Hugging Face models do not trigger false alarms.
4. **Defensive-Only Test Fixtures:** Never commit live malware, weaponized exploit payloads, or active C2 URLs. Build minimal, harmless synthetic fixtures inside `tests/`.
5. **Honest Verdicts:** Never claim a model is "100% safe" or "guaranteed clean". Findings and coverage limits must remain explicit and reproducible.

## Development Workflow

1. **Fork** `PatriotOSS/patriot-shield` and create a feature branch off `main`:
   ```bash
   git checkout -b fix/your-short-description
   ```
2. **Install editable (zero core deps):**
   ```bash
   python -m pip install --no-deps -e .
   ```
3. **Run the full test suite and linter:**
   ```bash
   python -m unittest discover -s tests -v
   ruff check .
   ```
4. **Open a Pull Request** against `main` using the PR template and wait for maintainer review and CI approval.

## Reporting Security Vulnerabilities

If you find a parser crash, denial-of-service vector, or scanner bypass in Patriot Shield itself, please **do not** open a public issue or PR containing a live exploit. Follow [SECURITY.md](SECURITY.md) to report it privately.

## License

By contributing to Patriot Shield, you agree that your contributions will be licensed under the repository's [Apache 2.0 License](LICENSE).
