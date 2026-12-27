"""Tests of Experiment 6's training code: same data as the paper's, same recipe, correct branching, resuming and scheduling."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

from experiments.exp6 import batchcache, onerun, run_gate
from experiments.exp6.config import EVALUATION_STEPS, HELD_OUT_SETS, REPOSITORY
from experiments.exp6.run_submit import CACHE_JOB, STAGES, Run, submit_stage
from experiments.exp6.vocabulary import DISJOINT_VOCAB, convert
from grammar.vocab import VOCAB
from training import train as paper_train
from training.batches import training_batch
from training.evaluation import EvaluationData, encode_evaluation_sets, read_rows
from training.model import PAPER_ARCHITECTURE, Architecture
from training.model import build_model as paper_model

TINY = Architecture(n_layer=1, n_head=2, d_model=16, d_mlp=32)
MARKS = (0, 2, 3)


@pytest.fixture(scope="module")
def cache(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return batchcache.build(tmp_path_factory.mktemp("cache") / "batches", steps=6, workers=2)


@pytest.fixture(scope="module")
def evaluation() -> EvaluationData:
    data = encode_evaluation_sets()
    keep = [i for subset in ("dev", *HELD_OUT_SETS) for i in [j for j, name in enumerate(data.subsets) if name == subset][:4]]
    return EvaluationData(tuple(data.subsets[i] for i in keep), tuple(data.frame_ids[i] for i in keep), data.ids[torch.tensor(keep)])


def run(out: Path, cache: Path, evaluation: EvaluationData, vocabulary: str = "disjoint", schedule: str = "decay", steps: int = 5) -> Path:
    return onerun.train(vocabulary, 1, schedule, out, cache, "cpu", steps, TINY, evaluation, MARKS, branch_step=3)


def weights(folder: Path, step: int) -> dict[str, torch.Tensor]:
    return load_file(folder / "checkpoints" / f"step{step:06d}" / "model.safetensors")


def test_disjoint_sequences_are_the_paper_sequences_with_a_side_mark() -> None:
    ids = training_batch(1).ids
    disjoint = convert(ids, "disjoint")
    for row, new in zip(ids.tolist(), disjoint.tolist()):
        words, marked = VOCAB.decode(row), DISJOINT_VOCAB.decode(new)
        separator = words.index("<sep>")
        for i, (word, token) in enumerate(zip(words, marked)):
            special = word.startswith("<")
            assert token == (word if special else word + ("_en" if i < separator else "_zp"))
    source = set(disjoint[(ids == 2).cumsum(1) == 0].tolist())
    target = set(disjoint[(ids == 2).cumsum(1) > 0].tolist())
    assert source & target == set()                                  # <bos> is only before, <sep> and <pad> only after
    with pytest.raises(ValueError):
        convert(torch.tensor([[1, next(i for i, w in enumerate(VOCAB.tokens) if i > 2 and w + "_en" not in DISJOINT_VOCAB.tokens)]]), "disjoint")


def test_cache_holds_the_paper_batches(cache: Path) -> None:
    for step, ids, offsets in batchcache.batches(cache, 2, 6, torch.device("cpu")):
        batch = training_batch(step)
        assert torch.equal(ids, batch.ids[:, :66]) and not batch.ids[:, 66:].any() and torch.equal(offsets, batch.offsets)
    assert batchcache.is_complete(cache, 6) and not batchcache.is_complete(cache, 7)


def test_shared_initial_weights_are_the_paper_ones() -> None:
    ours, theirs = onerun.build_model("shared", 42).state_dict(), paper_model(PAPER_ARCHITECTURE, 42).state_dict()
    assert all(torch.equal(ours[key], theirs[key]) for key in theirs)


def test_shared_run_equals_the_paper_training_loop(tmp_path: Path, cache: Path, evaluation: EvaluationData, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(paper_train, "encode_evaluation_sets", lambda mixture: evaluation)
    theirs = paper_train.train(architecture=TINY, seed=1, out_dir=tmp_path / "paper", steps=5, device="cpu", workers=0)
    ours = run(tmp_path, cache, evaluation, "shared")
    a, b = weights(theirs, 5), weights(ours, 5)
    assert all(torch.allclose(a[key], b[key], atol=1e-6) for key in a)
    last = [row for row in read_rows(ours / "metrics.csv") if row["step"] == "5"]
    reference = [row for row in read_rows(theirs / "metrics.csv") if row["step"] == "5"]
    assert [(r["subset"], r["frame_id"], r["offset"], r["exact_match"]) for r in last] == [
        (r["subset"], r["frame_id"], r["offset"], r["exact_match"]) for r in reference]


def test_files_of_a_run_and_the_constant_continuation(tmp_path: Path, cache: Path, evaluation: EvaluationData) -> None:
    with pytest.raises(FileNotFoundError):
        run(tmp_path, cache, evaluation, schedule="constant")
    decay = run(tmp_path, cache, evaluation)
    assert sorted(p.name for p in decay.iterdir()) == ["DONE", "checkpoints", "losses.csv", "metrics.csv", "run_config.json", "state_step000003.pt"]
    assert [row["step"] for row in read_rows(decay / "losses.csv")] == ["0", "2", "3", "5"]
    assert json.loads((decay / "run_config.json").read_text())["vocab_size"] == 433
    constant = run(tmp_path, cache, evaluation, schedule="constant")
    assert [row["step"] for row in read_rows(constant / "losses.csv")] == ["5"] and constant != decay
    # both schedules are still in the warm-up here, so the continuation must reproduce the decay run
    a, b = weights(decay, 5), weights(constant, 5)
    assert all(torch.allclose(a[key], b[key], atol=1e-6) for key in a)


def test_schedules() -> None:
    def rate(schedule: str, step: int) -> float:
        optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1e-3)
        return 1e-3 * onerun.build_scheduler(optimizer, schedule).lr_lambdas[0](step)
    assert [rate("decay", step) for step in (49_999, 50_000, 62_500, 75_000)] == pytest.approx([1e-3, 1e-3, 5e-4, 0.0])
    assert [rate("constant", step) for step in (500, 50_000, 62_500, 75_000)] == pytest.approx([5.01e-4, 1e-3, 1e-3, 1e-3])


def test_interrupted_run_resumes_to_the_same_result(tmp_path: Path, cache: Path, evaluation: EvaluationData, monkeypatch: pytest.MonkeyPatch) -> None:
    whole = run(tmp_path / "whole", cache, evaluation)
    step_function, calls = onerun.training_step, []

    def interrupted(*args):
        calls.append(1)
        if len(calls) == 5:
            raise KeyboardInterrupt
        return step_function(*args)

    monkeypatch.setattr(onerun, "training_step", interrupted)
    with pytest.raises(KeyboardInterrupt):
        run(tmp_path / "part", cache, evaluation)
    monkeypatch.setattr(onerun, "training_step", step_function)
    part = run(tmp_path / "part", cache, evaluation)
    assert (part / "metrics.csv").read_bytes() == (whole / "metrics.csv").read_bytes()
    a, b = weights(whole, 5), weights(part, 5)
    assert all(torch.allclose(a[key], b[key], atol=1e-6) for key in a)
    before = (part / "metrics.csv").stat().st_mtime_ns
    assert run(tmp_path / "part", cache, evaluation) == part and (part / "metrics.csv").stat().st_mtime_ns == before


def test_a_short_trial_run_does_not_count_as_finished(tmp_path: Path, cache: Path, evaluation: EvaluationData) -> None:
    trial = run(tmp_path, cache, evaluation, steps=2)
    assert onerun.is_finished(trial, 2) and not onerun.is_finished(trial)
    assert Run("disjoint", 1).job in submit_stage((Run("disjoint", 1),), tmp_path, {CACHE_JOB: "7"}, lambda command: "8")
    whole = run(tmp_path, cache, evaluation, steps=5)
    assert whole == trial and [row["step"] for row in read_rows(whole / "losses.csv")] == ["0", "2", "3", "5"]


def test_stages() -> None:
    assert len(STAGES["pilot"]) == 10 and len(STAGES["main"]) == 20 and len(set(STAGES["pilot"] + STAGES["main"])) == 30
    assert len(EVALUATION_STEPS) == 38 and EVALUATION_STEPS[-1] == 75_000 and 50_000 in EVALUATION_STEPS


def test_submission_waits_skips_and_resubmits(tmp_path: Path) -> None:
    commands: list[list[str]] = []

    def submit(command: list[str]) -> str:
        commands.append(command)
        return str(100 + len(commands))

    def after(name: str) -> str | None:
        command = next(command for command in commands if f"--job-name={name}" in command)
        return next((word.removeprefix("--dependency=afterok:") for word in command if word.startswith("--dependency")), None)

    pilot = STAGES["pilot"]
    first = submit_stage(pilot, tmp_path, {}, submit)
    assert len(first) == 11 and list(first)[0] == CACHE_JOB and after(CACHE_JOB) is None
    assert after(Run("disjoint", 42).job) == first[CACHE_JOB]
    assert after(Run("disjoint", 42, "constant").job) == first[Run("disjoint", 42).job]
    assert submit_stage(pilot, tmp_path, first, submit) == {}                       # everything is in the queue

    # later: seed 42 is finished, nothing is queued any more (the other jobs failed), the cache exists
    folder = onerun.run_dir(tmp_path, "disjoint", 42)
    folder.mkdir(parents=True)
    (folder / "DONE").write_text("75000\n")
    (tmp_path / "batches").mkdir()
    (tmp_path / "batches" / "meta.json").write_text(json.dumps(batchcache.expected_meta(75_000)))
    commands.clear()
    again = submit_stage(pilot, tmp_path, {}, submit)
    assert len(again) == 9 and CACHE_JOB not in again and Run("disjoint", 42).job not in again
    assert after(Run("disjoint", 42, "constant").job) is None and after(Run("disjoint", 43).job) is None
    assert after(Run("disjoint", 43, "constant").job) == again[Run("disjoint", 43).job]


@pytest.mark.parametrize("script", ["run_cache", "run_train", "run_submit", "run_gate"])
def test_scripts_start_from_the_command_line(script: str) -> None:
    """Python puts the script's own folder first on the path, so no module here may be named like a package of src/."""
    result = subprocess.run([sys.executable, f"experiments/exp6/{script}.py", "--help"], cwd=REPOSITORY, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_gate() -> None:
    good = {"dev": 0.99, **dict.fromkeys(HELD_OUT_SETS, 0.95)}
    weak = {"dev": 0.99, **dict.fromkeys(HELD_OUT_SETS, 0.40)}
    assert run_gate.passes([good, weak, weak]) and not run_gate.passes([weak, weak])
    assert not run_gate.passes([good, {**good, "dev": 0.97}])
