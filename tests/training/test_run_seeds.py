"""Tests of training/run_seeds.py: seed parsing, the finished test, skipping and resuming."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

from training import run_seeds
from training import train as train_module
from training.evaluation import EvaluationData, read_rows
from training.model import Architecture
from training.run_seeds import is_finished, main, parse_seeds, train_seeds
from training.train import RESUME_FILE, train


@pytest.fixture()
def short_run(monkeypatch: pytest.MonkeyPatch, small_evaluation: EvaluationData) -> None:
    monkeypatch.setattr(train_module, "EVAL_EVERY", 2)
    monkeypatch.setattr(train_module, "CHECKPOINT_EVERY", 4)
    monkeypatch.setattr(train_module, "DECAY_START_STEP", 3)
    monkeypatch.setattr(train_module, "RESUME_EVERY", 2)
    monkeypatch.setattr(train_module, "encode_evaluation_sets", lambda mixture: small_evaluation)


def test_parse_seeds() -> None:
    assert parse_seeds(["47-56"]) == list(range(47, 57))
    assert parse_seeds(["47", "49-51", "47"]) == [47, 49, 50, 51]
    with pytest.raises(ValueError):
        parse_seeds(["50-47"])
    with pytest.raises(ValueError):
        parse_seeds(["x"])


def test_documented_command_runs_as_a_script(run_script: Callable) -> None:
    done = run_script("run_seeds.py", "--help")
    assert done.returncode == 0, done.stderr
    assert run_seeds.__doc__.splitlines()[2].strip().startswith("uv run python src/training/run_seeds.py --seeds 47-56")
    for option in ("--seeds", "--mixture", "--architecture", "--steps", "--out", "--device", "--workers"):
        assert option in done.stdout


def test_finished_skipped_unfinished_trained(tmp_path: Path, tiny: Architecture, short_run: None, capsys: pytest.CaptureFixture) -> None:
    done = train(architecture=tiny, seed=1, out_dir=tmp_path, steps=5, device="cpu", workers=0)
    assert is_finished(done, 5) and not is_finished(done, 3) and not is_finished(tmp_path / "absent", 5)   # step 3: checkpoint, no evaluation
    before = (done / "checkpoints" / "step000005" / "model.safetensors").stat().st_mtime_ns
    folders = train_seeds([1, 2], architecture=tiny, out_dir=tmp_path, steps=5, device="cpu", workers=0)
    assert folders == [done, tmp_path / "00_02_12_21_22" / "gpt2-1l2h16d-s2"]
    assert (done / "checkpoints" / "step000005" / "model.safetensors").stat().st_mtime_ns == before      # not retrained
    assert is_finished(folders[1], 5)
    out = capsys.readouterr().out
    assert "seed 1: finished, skipped" in out and "seed 2: training" in out and "seed 2: done" in out


def test_interrupted_run_is_resumed_not_restarted(tmp_path: Path, tiny: Architecture, short_run: None, monkeypatch: pytest.MonkeyPatch) -> None:
    """A run killed after step 3 (state at step 2) continues from step 3 and ends with the weights of an uninterrupted run."""
    reference = train(architecture=tiny, seed=1, out_dir=tmp_path / "ref", steps=5, device="cpu", workers=0)
    run_dir = tmp_path / "00_02_12_21_22" / "gpt2-1l2h16d-s1"
    original_step = train_module.training_step

    def failing_step(model, optimizer, scheduler, ids, offsets):
        if run_dir.joinpath(RESUME_FILE).is_file() and torch.load(run_dir / RESUME_FILE, weights_only=True)["step"] == 2:
            raise KeyboardInterrupt
        return original_step(model, optimizer, scheduler, ids, offsets)

    monkeypatch.setattr(train_module, "training_step", failing_step)
    with pytest.raises(KeyboardInterrupt):
        train_seeds([1], architecture=tiny, out_dir=tmp_path, steps=5, device="cpu", workers=0)
    assert not is_finished(run_dir, 5) and (run_dir / RESUME_FILE).is_file()
    monkeypatch.setattr(train_module, "training_step", original_step)
    train_seeds([1], architecture=tiny, out_dir=tmp_path, steps=5, device="cpu", workers=0)
    assert is_finished(run_dir, 5) and not (run_dir / RESUME_FILE).exists()
    a = load_file(reference / "checkpoints" / "step000005" / "model.safetensors")
    b = load_file(run_dir / "checkpoints" / "step000005" / "model.safetensors")
    assert all(torch.allclose(a[key], b[key], atol=1e-6) for key in a)
    assert sorted({int(row["step"]) for row in read_rows(run_dir / "metrics.csv")}) == [2, 4, 5]


def test_main_parses_ranges_and_calls_train_seeds(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    calls = []
    monkeypatch.setattr(run_seeds, "train_seeds", lambda seeds, *args: calls.append((seeds, args)) or [tmp_path / f"s{s}" for s in seeds])
    main(["--seeds", "47-49", "--device", "cpu", "--out", str(tmp_path)])
    (seeds, (mixture, architecture, out, steps, device, workers)), = calls
    assert seeds == [47, 48, 49] and architecture.name == "gpt2-4l2h256d" and (steps, device, workers) == (75_000, "cpu", 4)
    assert mixture == frozenset({(0, 0), (0, 2), (1, 2), (2, 1), (2, 2)}) and out == tmp_path
    assert capsys.readouterr().out.strip().splitlines() == [str(tmp_path / f"s{s}") for s in (47, 48, 49)]
    with pytest.raises(SystemExit):
        main(["--seeds", "50-47"])
