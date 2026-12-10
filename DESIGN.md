# Design notes

## 1. What the program remembers, and what it recomputes

| Information | Saved in the checkpoint, or recomputed? | Why |
|---|---|---|
| `q` table (`11 x 11`) | Saved in the checkpoint | Holds learned action values updated incrementally across sessions |
| `visits` count table (`11 x 11`) | Saved in the checkpoint | Preserves per-pair decayed step size `alpha / (1 + n / half_life)` |
| `days_trained` | Saved in the checkpoint | Tracks total trained days across sessions |
| `fee`, `seed`, `alpha`, `half_life`, `epsilon` | Saved in the checkpoint | Validates `--resume` settings and hyperparameters |
| `env_state` and `agent_rng_state` | Saved in the checkpoint | Keeps exact shop day/stock, demand stream, and exploration RNG state |
| `legal_mask`, `transition_model`, `optimum`, `regret` | Recomputed | Deterministic functions of `ShopParams` (`fee`) and `GAMMA = 0.95` |

Replaying earlier days from `--fee`, `--seed`, and total days would repeat environment steps and waste time on every resumed run, and could diverge if a checkpoint is resumed across different step splits.

## 2. Tools and storage

- **Checkpoint format**: JSON (`json` in Python standard library). Considered `.npz`, which is binary; JSON keeps metadata, RNG state, and tables readable in one file with atomic temp-file replacement.
- **Command line library**: `argparse` from the standard library. Considered `click`, which adds an external dependency; `argparse` covers `train`, `evaluate`, and `compare` cleanly.
- **Test tool**: `pytest`. Considered `unittest`; `pytest` provides concise output, `tmp_path`, and standard CI integration.
- **Dependency pinning**: `requirements.txt` with exact `==` versions and `-e .` alongside `pyproject.toml`. Considered `uv.lock` alone; `requirements.txt` works directly with `venv` and `pip` on Python 3.12.
- **CI**: GitHub Actions (`.github/workflows/ci.yml`) running `pytest -q` on Python 3.12 on every push. Considered local-only runs, which do not verify a fresh CI runner automatically.

## 3. Failure behaviour

| Failure | What the program does | Which test covers it |
|---|---|---|
| Missing or damaged checkpoint file | Prints short error to `stderr`, exits non-zero with no traceback, does not write `--out` | `test_errors_print_short_message_without_traceback_and_do_not_write_out` |
| Mismatched `--fee` or `--seed` on `--resume` | Prints short error to `stderr`, exits non-zero with no traceback, does not write `--out` | `test_errors_print_short_message_without_traceback_and_do_not_write_out` |
| Invalid CLI argument | Prints short error to `stderr`, exits non-zero with no traceback, does not write `--out` | `test_errors_print_short_message_without_traceback_and_do_not_write_out` |

**Unhandled failure**: A syntactically valid JSON checkpoint containing `NaN` or `Inf` inside `q` or `visits` is not explicitly rejected on load. Handling it would require checking `np.isfinite` on legal entries when loading a checkpoint.

## AI-use declaration

AI tools were used to help draft code structure, CLI handling, tests, and initial markdown drafts for `README.md` and `DESIGN.md`. All code and test runs were reviewed and checked locally in Python 3.12.
