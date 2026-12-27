"""Tests of training/train.py: the optimiser step, the files of a run, determinism, optional Weights & Biases logging."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file

from grammar.constructions import PAPER_MIXTURE, SWEEP_MIXTURES
from training import train as train_module
from training.batches import training_batch
from training.evaluation import EvaluationData, read_rows
from training.model import PAPER_ARCHITECTURE, Architecture, build_model
from training.optim import build_optimizer, build_scheduler, learning_rate
from training.train import (
    DEFAULT_OUT, METRICS_COLUMNS, RESUME_FILE, load_resume_state, progress_line, run_config, run_name, save_resume_state, train,
    training_step,
)

# Loss of the first five optimiser steps of the paper's run (4 layers, 2 heads, seed 42, batch 256) computed on a CPU
# by the research code's own functions (`forward_losses`, `weighted_loss`, clip, AdamW, scheduler) in its order.
# This repository's code gave bit-identical losses for 20 steps, and bit-identical weights after them, on the same
# machine; the test allows for other hardware.
RESEARCH_LOSSES = (5.642621994018555, 5.641732692718506, 5.632373332977295, 5.626265048980713, 5.60178279876709)


@pytest.fixture()
def short_run(monkeypatch: pytest.MonkeyPatch, small_evaluation: EvaluationData) -> None:
    """Shrink the cadence so that a five-step run shows it: evaluations at steps 2, 4 and 5 (the last), checkpoints
    at 3 (in place of the decay start), 4 and 5; and evaluate on twelve sentences."""
    monkeypatch.setattr(train_module, "EVAL_EVERY", 2)
    monkeypatch.setattr(train_module, "CHECKPOINT_EVERY", 4)
    monkeypatch.setattr(train_module, "DECAY_START_STEP", 3)
    monkeypatch.setattr(train_module, "RESUME_EVERY", 2)
    monkeypatch.setattr(train_module, "encode_evaluation_sets", lambda mixture: small_evaluation)


def weights(run_dir: Path, step: int) -> dict[str, torch.Tensor]:
    return load_file(run_dir / "checkpoints" / f"step{step:06d}" / "model.safetensors")


def test_names() -> None:
    assert run_name() == "gpt2-4l2h256d-s42"
    assert run_name(Architecture(4, 4), 46) == "gpt2-4l4h256d-s46"
    assert DEFAULT_OUT == Path(__file__).resolve().parents[2] / "artifacts" / "training"
    assert METRICS_COLUMNS == ("step", "subset", "frame_id", "offset", "n", "exact_match", "token_accuracy")


def test_run_config_records_every_constant() -> None:
    record = run_config(PAPER_MIXTURE, PAPER_ARCHITECTURE, 42, 75_000, "cuda")
    assert json.loads(json.dumps(record)) == record
    expected = {
        "run": "gpt2-4l2h256d-s42", "mixture": "00_02_12_21_22", "constructions": [[0, 0], [0, 2], [1, 2], [2, 1], [2, 2]],
        "architecture": "gpt2-4l2h256d", "n_layer": 4, "n_head": 2, "d_model": 256, "d_mlp": 1024, "dropout": 0.0,
        "tie_embeddings": False, "n_positions": 189, "max_sequence_length": 90, "seed": 42, "data_seed": 0,
        "steps": 75_000, "total_steps": 75_000, "batch_size": 256, "learning_rate": 1e-3, "adam_betas": [0.9, 0.95],
        "weight_decay": 0.0, "grad_clip": 1.0, "warmup_steps": 1_000, "decay_start_step": 50_000,
        "train_max_offset": 123, "eval_every": 2_500, "eval_offsets": [0, 50, 99], "checkpoint_every": 5_000, "device": "cuda",
    }
    assert {key: record[key] for key in expected} == expected
    assert record["stream_weights"] == {"subj0_obj0": 0.18, "subj0_obj2": 0.18, "subj1_obj2": 0.18, "subj2_obj1": 0.18,
                                        "subj2_obj2": 0.18, "intransitive": 0.1}
    assert set(record) == set(expected) | {"stream_weights", "torch", "transformers"}
    assert not any(str(value).startswith("/") for value in record.values())           # no absolute path


def test_progress_line() -> None:
    line = progress_line(75_000, {"time/seconds": 4969.0, "train/lr": 0.0, "train/loss": 1.6527, "eval/dev/exact_match": 1.0,
                                  "eval/subj0_obj1_select/exact_match": 0.9508, "eval/subj0_obj1_report/exact_match": 0.9574,
                                  "eval/subj0_obj1_report/exact_match@0": 0.9242})
    assert line == "step   75000  t=   4969s  lr=0.00e+00  loss=1.6527  |  dev=1.000  subj0_obj1=0.957"


def test_training_step_updates_with_the_scheduled_rate_and_clips(tiny: Architecture, monkeypatch: pytest.MonkeyPatch) -> None:
    model = build_model(tiny, seed=0).train()
    optimizer = build_optimizer(model)
    scheduler = build_scheduler(optimizer)
    clipped: list[float] = []
    clip = torch.nn.utils.clip_grad_norm_
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", lambda parameters, max_norm: clipped.append(max_norm) or clip(parameters, max_norm))
    before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
    batch = training_batch(1, batch_size=8)
    losses = training_step(model, optimizer, scheduler, batch.ids, batch.offsets)
    assert clipped == [1.0]
    assert sorted(losses) == ["loss", "loss_head_final", "loss_head_initial"]
    assert min(losses["loss_head_initial"], losses["loss_head_final"]) <= losses["loss"] <= max(losses["loss_head_initial"], losses["loss_head_final"])
    # the first Adam update moves every weight that has a gradient by the learning rate of step 0; the biases start
    # at zero, so for them the move is that rate itself and not a float32 rounding of weight - rate
    moved = {name: float((parameter.detach() - before[name]).abs().max()) for name, parameter in model.named_parameters()}
    biases = [name for name, value in before.items() if name.endswith(".bias") and not value.any()]
    assert len(biases) >= 4 and max(moved[name] for name in biases) == pytest.approx(learning_rate(0), rel=1e-5)
    assert max(moved.values()) == pytest.approx(learning_rate(0), rel=0.05)
    assert optimizer.param_groups[0]["lr"] == learning_rate(1)            # the schedule advanced


@pytest.mark.slow
def test_first_losses_equal_the_research_code() -> None:
    """Five steps of the paper's run on a CPU, about 20 seconds."""
    model = build_model(PAPER_ARCHITECTURE, seed=42).train()
    optimizer = build_optimizer(model)
    scheduler = build_scheduler(optimizer)
    losses = []
    for step in range(1, 6):
        batch = training_batch(step)
        losses.append(training_step(model, optimizer, scheduler, batch.ids, batch.offsets)["loss"])
    assert losses == pytest.approx(RESEARCH_LOSSES, rel=1e-5)


def test_run_writes_the_documented_files(tmp_path: Path, tiny: Architecture, short_run: None) -> None:
    run_dir = train(architecture=tiny, seed=1, out_dir=tmp_path, steps=5, device="cpu", workers=0)
    assert run_dir == tmp_path / "00_02_12_21_22" / "gpt2-1l2h16d-s1"
    assert sorted(path.name for path in run_dir.iterdir()) == ["checkpoints", "metrics.csv", "run_config.json"]
    assert sorted(path.name for path in (run_dir / "checkpoints").iterdir()) == ["step000003", "step000004", "step000005"]
    assert sorted(path.name for path in (run_dir / "checkpoints" / "step000005").iterdir()) == [
        "config.json", "generation_config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"]
    record = json.loads((run_dir / "run_config.json").read_text())
    assert (record["run"], record["steps"], record["total_steps"], record["device"]) == ("gpt2-1l2h16d-s1", 5, 75_000, "cpu")
    rows = read_rows(run_dir / "metrics.csv")
    assert tuple(rows[0]) == METRICS_COLUMNS
    assert sorted({int(row["step"]) for row in rows}) == [2, 4, 5]
    one_evaluation = [row for row in rows if row["step"] == "5"]
    # per evaluation: (evaluation set, frame, offset); the twelve sentences are four of one frame in each of three sets
    assert [(row["subset"], row["offset"], row["n"]) for row in one_evaluation] == [
        (subset, offset, "4") for subset in ("dev", "subj1_obj0_select", "subj1_obj0_report") for offset in ("0", "50", "99")]
    assert (run_dir / "metrics.csv").read_bytes().count(b"\r\n") == len(rows) + 1


def test_run_is_deterministic_and_independent_of_the_loader_processes(tmp_path: Path, tiny: Architecture, short_run: None) -> None:
    first = train(architecture=tiny, seed=1, out_dir=tmp_path / "a", steps=5, device="cpu", workers=0)
    again = train(architecture=tiny, seed=1, out_dir=tmp_path / "b", steps=5, device="cpu", workers=2)
    other = train(architecture=tiny, seed=2, out_dir=tmp_path / "a", steps=5, device="cpu", workers=0)
    for step in (3, 4, 5):
        a, b = weights(first, step), weights(again, step)
        assert all(torch.equal(a[key], b[key]) for key in a)
    assert (first / "metrics.csv").read_bytes() == (again / "metrics.csv").read_bytes()
    assert not all(torch.equal(value, weights(other, 5)[key]) for key, value in weights(first, 5).items())
    start = build_model(tiny, seed=1).state_dict()
    assert not all(torch.equal(start[key], value) for key, value in weights(first, 5).items())       # it trained


def test_a_shortened_run_is_the_beginning_of_the_longer_run(tmp_path: Path, tiny: Architecture, short_run: None) -> None:
    long = train(architecture=tiny, seed=1, out_dir=tmp_path / "long", steps=5, device="cpu", workers=0)
    short = train(architecture=tiny, seed=1, out_dir=tmp_path / "short", steps=3, device="cpu", workers=0)
    a, b = weights(long, 3), weights(short, 3)
    assert all(torch.equal(a[key], b[key]) for key in a)
    assert sorted({int(row["step"]) for row in read_rows(short / "metrics.csv")}) == [2, 3]          # the last step is evaluated


def test_rerun_replaces_the_metrics_of_the_previous_run(tmp_path: Path, tiny: Architecture, short_run: None) -> None:
    first = train(architecture=tiny, seed=1, out_dir=tmp_path, steps=2, device="cpu", workers=0)
    n_rows = len(read_rows(first / "metrics.csv"))
    train(architecture=tiny, seed=1, out_dir=tmp_path, steps=2, device="cpu", workers=0)
    assert len(read_rows(first / "metrics.csv")) == n_rows


def test_the_mixture_names_the_folder_and_selects_the_stream(tmp_path: Path, tiny: Architecture, short_run: None) -> None:
    run_dir = train(SWEEP_MIXTURES["00_22"], tiny, 1, tmp_path, steps=1, device="cpu", workers=0)
    assert run_dir == tmp_path / "00_22" / "gpt2-1l2h16d-s1"
    record = json.loads((run_dir / "run_config.json").read_text())
    assert record["constructions"] == [[0, 0], [2, 2]] and record["stream_weights"] == {"subj0_obj0": 0.45, "subj2_obj2": 0.45, "intransitive": 0.1}


def test_wandb_is_not_imported_unless_asked_for(tmp_path: Path, tiny: Architecture, short_run: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "wandb", None)                      # `import wandb` now raises ImportError
    train(architecture=tiny, seed=1, out_dir=tmp_path / "off", steps=2, device="cpu", workers=0)
    with pytest.raises(ImportError):
        train(architecture=tiny, seed=1, out_dir=tmp_path / "on", steps=2, device="cpu", workers=0, use_wandb=True)


def test_wandb_logging_when_asked_for(tmp_path: Path, tiny: Architecture, short_run: None, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: dict[str, list] = {"init": [], "log": [], "finish": []}
    logger = SimpleNamespace(log=lambda values, step: calls["log"].append((step, values)), finish=lambda: calls["finish"].append(True))
    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(init=lambda **kwargs: calls["init"].append(kwargs) or logger))
    run_dir = train(architecture=tiny, seed=1, out_dir=tmp_path, steps=5, device="cpu", workers=0, use_wandb=True)
    (init,) = calls["init"]
    assert (init["project"], init["group"], init["job_type"], init["name"]) == (
        "heads-behind-headedness-00_02_12_21_22", "gpt2-1l2h16d", "seed1", "gpt2-1l2h16d-s1")
    assert init["dir"] == str(run_dir) and init["config"]["seed"] == 1
    assert [step for step, _ in calls["log"]] == [2, 4, 5] and calls["finish"] == [True]
    values = calls["log"][-1][1]
    assert {"time/seconds", "train/lr", "train/loss", "train/loss_head_initial", "train/loss_head_final",
            "eval/dev/exact_match", "eval/subj1_obj0_report/exact_match", "eval/subj1_obj0_report/exact_match@99"} <= set(values)
    assert values["train/lr"] == learning_rate(5)


def test_resume_state_round_trips(tmp_path: Path, tiny: Architecture) -> None:
    model = build_model(tiny, seed=1).train()
    optimizer, batch = build_optimizer(model), training_batch(1, batch_size=8)
    scheduler = build_scheduler(optimizer)
    for step in (1, 2):
        training_step(model, optimizer, scheduler, batch.ids, batch.offsets)
    path = save_resume_state(tmp_path / RESUME_FILE, model, optimizer, scheduler, 2, 3.5)
    assert path == tmp_path / RESUME_FILE and sorted(p.name for p in tmp_path.iterdir()) == [RESUME_FILE]   # no .tmp left behind
    other = build_model(tiny, seed=2).train()
    other_optimizer = build_optimizer(other)
    other_scheduler = build_scheduler(other_optimizer)
    assert load_resume_state(path, other, other_optimizer, other_scheduler) == (2, 3.5)
    assert all(torch.equal(a, b) for a, b in zip(model.state_dict().values(), other.state_dict().values()))
    assert other_scheduler.last_epoch == 2 and other_optimizer.param_groups[0]["lr"] == learning_rate(2)
    # the two continue identically
    next_batch = training_batch(3, batch_size=8)
    assert training_step(model, optimizer, scheduler, next_batch.ids, next_batch.offsets)["loss"] == \
        training_step(other, other_optimizer, other_scheduler, next_batch.ids, next_batch.offsets)["loss"]


def test_resumed_run_equals_the_uninterrupted_run(tmp_path: Path, tiny: Architecture, short_run: None) -> None:
    """Steps 1..3 (state saved at 2, checkpoint at 3), then resume to 5: same weights and metrics as one run of 5."""
    whole = train(architecture=tiny, seed=1, out_dir=tmp_path / "whole", steps=5, device="cpu", workers=0)
    part = train(architecture=tiny, seed=1, out_dir=tmp_path / "part", steps=3, device="cpu", workers=0)
    assert not (part / RESUME_FILE).exists()                                                  # a finished run leaves no state
    # the state of step 2 is what an interruption during step 3 would leave; re-create it
    model, optimizer = build_model(tiny, seed=1).train(), None
    optimizer = build_optimizer(model)
    scheduler = build_scheduler(optimizer)
    for step in (1, 2):
        batch = training_batch(step)
        training_step(model, optimizer, scheduler, batch.ids, batch.offsets)
    save_resume_state(part / RESUME_FILE, model, optimizer, scheduler, 2, 1.0)
    resumed = train(architecture=tiny, seed=1, out_dir=tmp_path / "part", steps=5, device="cpu", workers=0, resume=True)
    assert resumed == part and not (part / RESUME_FILE).exists()
    for step in (3, 4, 5):
        a, b = weights(whole, step), weights(resumed, step)
        assert all(torch.allclose(a[key], b[key], atol=1e-6) for key in a), step
    assert sorted({int(row["step"]) for row in read_rows(resumed / "metrics.csv")}) == [2, 4, 5]
    assert len(read_rows(resumed / "metrics.csv")) == len(read_rows(whole / "metrics.csv"))         # step 2 kept once, 3 (the old last) dropped


def test_resume_flag_without_a_state_starts_over_and_a_state_beyond_steps_does_nothing(tmp_path: Path, tiny: Architecture, short_run: None) -> None:
    first = train(architecture=tiny, seed=1, out_dir=tmp_path, steps=5, device="cpu", workers=0, resume=True)
    assert sorted(path.name for path in first.iterdir()) == ["checkpoints", "metrics.csv", "run_config.json"]
    model = build_model(tiny, seed=1)
    optimizer = build_optimizer(model)
    save_resume_state(first / RESUME_FILE, model, optimizer, build_scheduler(optimizer), 5, 1.0)
    before = (first / "metrics.csv").read_bytes()
    assert train(architecture=tiny, seed=1, out_dir=tmp_path, steps=4, device="cpu", workers=0, resume=True) == first
    assert (first / "metrics.csv").read_bytes() == before and (first / RESUME_FILE).is_file()
    train(architecture=tiny, seed=1, out_dir=tmp_path, steps=2, device="cpu", workers=0)         # no resume: the stale state goes
    assert not (first / RESUME_FILE).exists()
