## AI-use Declaration

While completing Lab 08 (`shoplearn` inventory Q-learning package), I used Claude (Anthropic) as a technical support tool for debugging, workflow and documentation help. It did not replace my own understanding or verification.

AI was used for:
- **Debugging environment and import issues:** diagnosing `ModuleNotFoundError` when running `pytest -q` versus `python -m pytest -q`, and `No module named 'lab08_core'` in tests and in GitHub Actions. The fix was adding a root-level `conftest.py` so the repository root is importable.
- **Git, PowerShell and CI workflow:** understanding push rejections and `git pull --rebase`, why `&&` does not work in Windows PowerShell 5.1, structuring commit messages, and reading the failed `CI / test (push)` log.
- **Documentation formatting:** organizing `Setup`, `Usage` and `Running Tests` in `README.md`.

All training, evaluation and test runs were executed in my own environment, and I checked the CI result on GitHub Actions after pushing. Every number or metric quoted in this repository comes from output printed by my own runs. I only cite principles that I can explain myself: the tabular Q-learning update, policy evaluation, regret relative to the optimum, and Python import path resolution. All AI suggestions were reviewed and tested manually before being kept.
