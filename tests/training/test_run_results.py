"""Tests of training/run_results.py: the tracked tables of the sweep are what the command line writes from the stored metrics."""

from __future__ import annotations

import hashlib
import shutil
from collections.abc import Callable
from pathlib import Path

import pytest

from training import run_results
from training.evaluation import read_rows, write_rows
from training.run_results import DEFAULT_OUT, main
from training.train import METRICS_COLUMNS

# sha256 of src/training/results/sweep/final_step_metrics.csv as stored (tests/training/test_sweep.py says where the
# file comes from); it guards the stored data against an accidental rewrite.
STORED_SHA256 = "c88c633521fad427e530d74a7ab3f17652410fbe0251ca73de2640436079713f"


def write_run(runs: Path, run: str, step: int, exact: float) -> None:
    """A run folder as ``run_train.py`` leaves it, with one evaluation of five evaluation sets at ``step``."""
    rows = [{"step": step, "subset": subset, "frame_id": "F006", "offset": offset, "n": 2, "exact_match": exact, "token_accuracy": exact}
            for subset in ("dev", "subj0_obj1_report", "subj1_obj0_report", "subj1_obj1_report", "subj2_obj0_report") for offset in (0, 50, 99)]
    write_rows(runs / run / "metrics.csv", rows, METRICS_COLUMNS)


def test_documented_command_runs_as_a_script(run_script: Callable) -> None:
    command = "uv run python src/training/run_results.py"
    assert run_results.__doc__.splitlines()[2].strip().startswith(command)
    done = run_script("run_results.py", "--help")
    assert done.returncode == 0, done.stderr
    assert command in done.stdout and "--runs" in done.stdout and "--out" in done.stdout


def test_stored_metrics_are_unchanged() -> None:
    assert DEFAULT_OUT == Path(__file__).resolve().parents[2] / "src" / "training" / "results" / "sweep"
    assert sorted(path.name for path in DEFAULT_OUT.iterdir()) == ["final_step_metrics.csv", "per_run.csv", "sweep.md"]
    assert hashlib.sha256((DEFAULT_OUT / "final_step_metrics.csv").read_bytes()).hexdigest() == STORED_SHA256


def test_tracked_tables_are_regenerated_byte_for_byte(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """``--out`` alone: the stored metrics are read where they are, the tables go to the folder named."""
    main(["--out", str(tmp_path / "out")])
    assert sorted(path.name for path in (tmp_path / "out").iterdir()) == ["per_run.csv", "sweep.md"]
    for name in ("sweep.md", "per_run.csv"):
        assert (tmp_path / "out" / name).read_bytes() == (DEFAULT_OUT / name).read_bytes(), name
    out = capsys.readouterr().out
    assert "50 runs, last step 75000." in out
    assert "Seed with the highest held-out mean for the paper's mixture and architecture (gpt2-4l2h256d): 42." in out


def test_tables_can_be_rebuilt_from_training_runs(tmp_path: Path) -> None:
    """``--runs``: the layout ``run_train.py`` writes, here two finished runs and one that stopped early."""
    write_run(tmp_path / "runs", "00_02_12_21_22/gpt2-4l2h256d-s42", 75_000, 1.0)
    write_run(tmp_path / "runs", "00_02_12_21_22/gpt2-4l2h256d-s43", 75_000, 0.5)
    write_run(tmp_path / "runs", "00_02_12_21_22/gpt2-4l2h256d-s44", 20, 0.0)
    main(["--runs", str(tmp_path / "runs"), "--out", str(tmp_path / "out")])
    assert len(read_rows(tmp_path / "out" / "final_step_metrics.csv")) == 2 * 5 * 3
    assert len(read_rows(tmp_path / "out" / "per_run.csv")) == 2
    text = (tmp_path / "out" / "sweep.md").read_text()
    assert "2 runs, last step 75000." in text
    assert "| {(0,0), (0,2), (1,2), (2,1), (2,2)} | gpt2-4l2h256d | 2 | 75.0 | trained | 75.0 | trained | 75.0 | 75.0 |" in text
    assert "| gpt2-4l2h256d | 43 | 50.00 | 50.00 | 50.00 | 50.00 | 50.00 | 50.00 | 50.00 |" in text
    assert text.rstrip().endswith("(gpt2-4l2h256d): 42.")


def test_runs_without_a_finished_run_write_nothing(tmp_path: Path) -> None:
    """A folder of short runs must not empty an existing ``final_step_metrics.csv``."""
    write_run(tmp_path / "runs", "00_02_12_21_22/gpt2-4l2h256d-s42", 20, 1.0)
    out = tmp_path / "out"
    shutil.copytree(DEFAULT_OUT, out)
    before = {path.name: path.read_bytes() for path in out.iterdir()}
    for runs in (tmp_path / "runs", tmp_path / "no_such_folder"):
        with pytest.raises(SystemExit, match="reached step 75000; nothing written"):
            main(["--runs", str(runs), "--out", str(out)])
        assert {path.name: path.read_bytes() for path in out.iterdir()} == before


def test_runs_need_an_explicit_output_folder(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """Without ``--out`` the stored results of the paper's runs would be replaced by the user's runs."""
    write_run(tmp_path / "runs", "00_02_12_21_22/gpt2-4l2h256d-s42", 75_000, 1.0)
    with pytest.raises(SystemExit) as error:
        main(["--runs", str(tmp_path / "runs")])
    assert error.value.code == 2 and "--runs needs --out" in capsys.readouterr().err
    assert hashlib.sha256((DEFAULT_OUT / "final_step_metrics.csv").read_bytes()).hexdigest() == STORED_SHA256
