"""Shared fixtures of the training tests.

Reference values in these tests were computed once from the research repository: by its own training code
(initial weights, batches, losses, learning rates), and from the files of its runs (``metrics.csv`` and
checkpoint files of the paper's run, ``gpt2-4l2h256d-s42`` of the five-construction mixture, trained on
2026-11-08). The comment next to each value says how. The tests themselves read nothing outside this
repository.
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
from collections.abc import Callable, Mapping
from pathlib import Path

import pytest
import torch
from torch import Tensor

from training.evaluation import EvaluationData, encode_evaluation_sets
from training.model import Architecture

REPOSITORY = Path(__file__).resolve().parents[2]
CHECKPOINT = REPOSITORY / "artifacts" / "checkpoints" / "gpt2-4l2h256d-s42" / "step075000"


@pytest.fixture(scope="session")
def repository() -> Path:
    """Root of the repository."""
    return REPOSITORY


@pytest.fixture(scope="session")
def checkpoint_dir() -> Path:
    """Folder of the trained seed-42 checkpoint; the test is skipped when it is not on disk."""
    if not (CHECKPOINT / "model.safetensors").is_file():
        pytest.skip(f"checkpoint not found at {CHECKPOINT.relative_to(REPOSITORY)}")
    return CHECKPOINT


@pytest.fixture(scope="session")
def state_digest() -> Callable[[Mapping[str, Tensor]], str]:
    """sha256 over a state dict: for every key in sorted order, the key's bytes then the tensor's bytes."""
    def digest(state: Mapping[str, Tensor]) -> str:
        sha = hashlib.sha256()
        for key in sorted(state):
            sha.update(key.encode())
            sha.update(state[key].detach().cpu().numpy().tobytes())
        return sha.hexdigest()
    return digest


@pytest.fixture(scope="session")
def sha256_file() -> Callable[[Path], str]:
    """sha256 of the bytes of a file."""
    return lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture(scope="session")
def tiny() -> Architecture:
    """A one-layer model of width 16: the code paths of the paper's model at a fraction of the cost."""
    return Architecture(n_layer=1, n_head=2, d_model=16, d_mlp=32)


@pytest.fixture(scope="session")
def evaluation_data() -> EvaluationData:
    """The 20,016 encoded evaluation sentences of the paper's mixture."""
    return encode_evaluation_sets()


@pytest.fixture(scope="session")
def small_evaluation(evaluation_data: EvaluationData) -> EvaluationData:
    """Four sentences from each of three evaluation sets: enough to exercise an evaluation inside a training run."""
    keep = [i for subset in ("dev", "subj1_obj0_select", "subj1_obj0_report")
            for i in [j for j, name in enumerate(evaluation_data.subsets) if name == subset][:4]]
    return EvaluationData(tuple(evaluation_data.subsets[i] for i in keep), tuple(evaluation_data.frame_ids[i] for i in keep),
                          evaluation_data.ids[torch.tensor(keep)])


@pytest.fixture(scope="session")
def run_script() -> Callable[..., subprocess.CompletedProcess]:
    """Run a file of ``src/training`` as a script from the repository root, the way its docstring documents it.

    Run this way, Python puts ``src/training`` first on the import path, so a module there must not hide a
    package the script needs.
    """
    def run(name: str, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, "-B", f"src/training/{name}", *args], cwd=REPOSITORY,
                              capture_output=True, text=True)
    return run
