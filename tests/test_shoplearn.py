from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from shoplearn.learners import bellman_backup, epsilon_greedy, q_update


def _run_cli(*args: str, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "shoplearn", *args],
        cwd=str(cwd) if cwd else None,
        text=True,
        capture_output=True,
    )


def test_learners_self_checks() -> None:
    import lab08_core

    lab08_core.check_bellman_backup(bellman_backup)
    lab08_core.check_q_learning(epsilon_greedy, q_update)


def test_resume_matches_single_run_bit_for_bit(tmp_path: Path) -> None:
    one_shot = tmp_path / "one_shot.json"
    part_a = tmp_path / "part_a.json"
    part_b = tmp_path / "part_b.json"

    assert _run_cli("train", "--fee", "100", "--days", "150", "--seed", "7", "--out", str(one_shot)).returncode == 0
    assert _run_cli("train", "--fee", "100", "--days", "60", "--seed", "7", "--out", str(part_a)).returncode == 0
    assert (
        _run_cli(
            "train",
            "--fee",
            "100",
            "--days",
            "90",
            "--seed",
            "7",
            "--resume",
            str(part_a),
            "--out",
            str(part_b),
        ).returncode
        == 0
    )

    eval_one = _run_cli("evaluate", str(one_shot))
    eval_resumed = _run_cli("evaluate", str(part_b))
    assert eval_one.returncode == 0
    assert eval_resumed.returncode == 0

    data_one = json.loads(eval_one.stdout)
    data_resumed = json.loads(eval_resumed.stdout)
    assert data_one["days_trained"] == 150
    assert data_resumed["days_trained"] == 150
    assert data_one["q_sha256"] == data_resumed["q_sha256"]
    assert data_one["policy"] == data_resumed["policy"]


def test_errors_print_short_message_without_traceback_and_do_not_write_out(tmp_path: Path) -> None:
    bad_out = tmp_path / "should_not_exist.json"
    missing_ckpt = tmp_path / "missing.json"

    res_missing = _run_cli(
        "train", "--fee", "0", "--days", "10", "--seed", "1", "--resume", str(missing_ckpt), "--out", str(bad_out)
    )
    assert res_missing.returncode != 0
    assert "Traceback" not in res_missing.stderr
    assert not bad_out.exists()

    corrupt_ckpt = tmp_path / "corrupt.json"
    corrupt_ckpt.write_text("{not valid json", encoding="utf-8")
    res_corrupt = _run_cli("evaluate", str(corrupt_ckpt))
    assert res_corrupt.returncode != 0
    assert "Traceback" not in res_corrupt.stderr

    ckpt_ok = tmp_path / "ok.json"
    assert _run_cli("train", "--fee", "50", "--days", "20", "--seed", "3", "--out", str(ckpt_ok)).returncode == 0
    res_mismatch = _run_cli(
        "train", "--fee", "999", "--days", "10", "--seed", "3", "--resume", str(ckpt_ok), "--out", str(bad_out)
    )
    assert res_mismatch.returncode != 0
    assert "Traceback" not in res_mismatch.stderr
    assert not bad_out.exists()

    res_bad_arg = _run_cli("train", "--fee", "-1", "--days", "10", "--seed", "1", "--out", str(bad_out))
    assert res_bad_arg.returncode != 0
    assert "Traceback" not in res_bad_arg.stderr
    assert not bad_out.exists()


def test_compare_outputs_json() -> None:
    res = _run_cli("compare", "--fee", "200", "--days", "1200", "--n-seeds", "2")
    assert res.returncode == 0
    payload = json.loads(res.stdout)
    assert payload["fee"] == 200
    assert payload["days"] == 1200
    assert payload["n_seeds"] == 2
    assert isinstance(payload["optimum"], float)
    assert len(payload["routes"]) == 3
