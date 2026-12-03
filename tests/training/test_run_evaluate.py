"""Tests of training/run_evaluate.py: the command line evaluates a checkpoint and writes the table and the per-frame rows."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from training import run_evaluate
from training.evaluation import EvaluationData, exact_match_report, exact_match_table, read_rows
from training.run_evaluate import DEFAULT_OUT, main


def test_documented_command_runs_as_a_script(run_script: Callable) -> None:
    command = "uv run python src/training/run_evaluate.py"
    assert run_evaluate.__doc__.splitlines()[2].strip().startswith(command)
    done = run_script("run_evaluate.py", "--help")
    assert done.returncode == 0, done.stderr
    assert command in done.stdout and "--checkpoint" in done.stdout and "--out" in done.stdout


def test_default_folder() -> None:
    assert DEFAULT_OUT == Path(__file__).resolve().parents[2] / "src" / "training" / "results" / "evaluation"
    assert sorted(path.name for path in DEFAULT_OUT.iterdir()) == ["exact_match.md", "exact_match_by_frame.csv"]


def test_missing_checkpoint_folder_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        main(["--checkpoint", str(tmp_path), "--out", str(tmp_path / "out")])
    assert not (tmp_path / "out").exists()


@pytest.mark.checkpoint
def test_evaluating_the_paper_checkpoint_writes_both_files(checkpoint_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                         small_evaluation: EvaluationData, capsys: pytest.CaptureFixture) -> None:
    """On twelve sentences; the full evaluation is ``test_evaluation.py`` (slow) and the tracked files."""
    monkeypatch.setattr(run_evaluate, "encode_evaluation_sets", lambda: small_evaluation)
    main(["--checkpoint", str(checkpoint_dir), "--out", str(tmp_path)])
    rows = read_rows(tmp_path / "exact_match_by_frame.csv")
    assert tuple(rows[0]) == ("subset", "frame_id", "offset", "n", "exact_match", "token_accuracy") and len(rows) == 9
    assert {row["exact_match"] for row in rows} == {"1.0"}               # the model translates these twelve at every offset
    text = (tmp_path / "exact_match.md").read_text()
    assert text.splitlines()[0] == "# Exact match of `artifacts/checkpoints/gpt2-4l2h256d-s42/step075000`"
    assert text == exact_match_report(rows, checkpoint_dir) and exact_match_table(rows) in capsys.readouterr().out
    stored = {(row["subset"], row["frame_id"], row["offset"]) for row in read_rows(DEFAULT_OUT / "exact_match_by_frame.csv")}
    assert {(row["subset"], row["frame_id"], row["offset"]) for row in rows} <= stored
