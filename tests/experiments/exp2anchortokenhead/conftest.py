"""Shared fixtures of the tests of Experiment 2, the Anchor Token Head (Sec 5): Fig 7, the attention to the anchor
tokens and the three interventions.

``bridge`` is the paper's trained checkpoint; tests that use it are marked ``checkpoint`` and are skipped when it
is not on disk. ``bank_path`` is the full donor bank of the two replacement experiments, built once per test run
by ``run_donor_bank.py`` into a temporary folder (about 20 seconds).

Reference values in these tests come from the research repository: digests of the sentences its sampler draws,
and the counts in the results it stored for seed 42. The comment next to each value says which. The tests read
nothing outside this repository.
"""

from __future__ import annotations

import doctest
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import pytest

from experiments.exp2anchortokenhead import run_donor_bank
from experiments.exp2anchortokenhead.config import BANK_FILE
from residualpatching.model import LOCAL_CHECKPOINT, load_bridge


@pytest.fixture(scope="session")
def checkpoint() -> Path:
    """Folder of the paper's checkpoint; the test is skipped when it is not on disk."""
    if not (LOCAL_CHECKPOINT / "model.safetensors").is_file():
        pytest.skip(f"checkpoint not found at {LOCAL_CHECKPOINT}")
    return LOCAL_CHECKPOINT


@pytest.fixture(scope="session")
def bridge(checkpoint: Path):
    """The paper's model as a bridge."""
    return load_bridge(checkpoint)


@pytest.fixture(scope="session")
def bank_path(checkpoint: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The donor bank of all 110 frames, written by the runner into a temporary folder."""
    folder = tmp_path_factory.mktemp("donor_bank")
    run_donor_bank.main(["--checkpoint", str(checkpoint), "--out", str(folder)])
    return folder / BANK_FILE


@pytest.fixture(scope="session")
def run_skipped_examples() -> Callable[[ModuleType], tuple[int, int]]:
    """Run the docstring examples of a module that are marked ``+SKIP`` because they need the checkpoint.

    Returns ``(failed, attempted)`` over the examples of every docstring that has at least one skipped example.
    """
    def run(module: ModuleType) -> tuple[int, int]:
        runner = doctest.DocTestRunner(optionflags=doctest.NORMALIZE_WHITESPACE)
        for test in doctest.DocTestFinder().find(module, module.__name__):
            if not any(example.options.get(doctest.SKIP) for example in test.examples):
                continue
            for example in test.examples:
                example.options.pop(doctest.SKIP, None)
            runner.run(test)
        return runner.failures, runner.tries
    return run
