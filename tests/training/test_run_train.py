"""Tests of training/run_train.py: the command line trains the run it names into the documented folder."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest

from training import run_train
from training import train as train_module
from training.evaluation import EvaluationData, read_rows
from training.run_train import main


def test_documented_command_runs_as_a_script(run_script: Callable) -> None:
    command = "uv run python src/training/run_train.py"
    assert run_train.__doc__.splitlines()[2].strip().startswith(command)
    done = run_script("run_train.py", "--help")
    assert done.returncode == 0, done.stderr
    # the launcher takes the script and its arguments and runs them with `uv run --no-sync python`
    assert command in done.stdout and "    sbatch slurm/run_gpu.sbatch src/training/run_train.py\n" in done.stdout
    assert "sbatch slurm/run_gpu.sbatch uv" not in done.stdout
    for option in ("--mixture", "--architecture", "--seed", "--steps", "--out", "--device", "--workers", "--wandb", "--resume"):
        assert option in done.stdout


def test_defaults_are_the_paper_model(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    calls = []
    monkeypatch.setattr(run_train, "train", lambda *args: calls.append(args) or tmp_path)
    main([])
    (mixture, architecture, seed, out, steps, device, workers, use_wandb, resume), = calls
    assert mixture == frozenset({(0, 0), (0, 2), (1, 2), (2, 1), (2, 2)})
    assert (architecture.name, seed, steps, device, workers, use_wandb, resume) == ("gpt2-4l2h256d", 42, 75_000, None, 4, False, False)
    assert out == Path(__file__).resolve().parents[2] / "artifacts" / "training"
    assert capsys.readouterr().out.strip() == str(tmp_path)
    main(["--mixture", "00_22", "--architecture", "gpt2-4l4h256d", "--seed", "46", "--wandb", "--resume"])
    assert (calls[1][0], calls[1][1].name, calls[1][2], calls[1][7], calls[1][8]) == (frozenset({(0, 0), (2, 2)}), "gpt2-4l4h256d", 46, True, True)


@pytest.mark.parametrize("arguments", [["--mixture", "00_11"], ["--architecture", "gpt2-2l2h256d"]])
def test_only_mixtures_and_architectures_of_the_sweep_are_accepted(arguments: list[str]) -> None:
    with pytest.raises(SystemExit):
        main(arguments)


@pytest.mark.slow
def test_one_step_of_the_paper_run_on_a_cpu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, small_evaluation: EvaluationData,
                                            capsys: pytest.CaptureFixture) -> None:
    """The smoke test of the docstring, cut to one step and twelve evaluation sentences: about 10 seconds."""
    monkeypatch.setattr(train_module, "encode_evaluation_sets", lambda mixture: small_evaluation)
    main(["--steps", "1", "--device", "cpu", "--workers", "0", "--out", str(tmp_path)])
    run_dir = tmp_path / "00_02_12_21_22" / "gpt2-4l2h256d-s42"
    out = capsys.readouterr().out
    assert out.strip().endswith(str(run_dir)) and "step       1" in out and "loss=5.6426" in out      # the research code's first loss
    assert json.loads((run_dir / "run_config.json").read_text())["steps"] == 1
    assert (run_dir / "checkpoints" / "step000001" / "model.safetensors").stat().st_size == 13_391_944
    assert {row["step"] for row in read_rows(run_dir / "metrics.csv")} == {"1"}
