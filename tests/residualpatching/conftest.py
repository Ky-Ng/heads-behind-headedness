"""Shared fixtures of the tests of the toy-model patching library (``residualpatching.{model, counterfactuals, sites, patch, heads, metrics}``).

Two models are used. ``tiny_bridge`` is a random two-layer GPT-2 over the paper's vocabulary, built in a temporary folder;
it needs nothing on disk and carries the tests of the hook mechanics. ``bridge`` is the paper's trained checkpoint;
tests that use it are marked ``checkpoint`` and are skipped when it is not on disk.

Reference numbers in these tests come from the research repository: digests computed from its own functions and
values computed by its own metric code from the results it stored for seed 42. The comment next to each value says
which. The tests read nothing outside this repository.
"""

from __future__ import annotations

import doctest
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import pytest
import torch

from residualpatching.counterfactuals import pairs_for_frame
from residualpatching.heads import HeadPatchResult, patch_heads
from residualpatching.model import LOCAL_CHECKPOINT, load_bridge, load_hf
from residualpatching.patch import ResidualPatchResult, patch_grid

N_PAIRS = 32
"""Pairs per frame in the paper (Sec 4.1)."""


@pytest.fixture(scope="session")
def tiny_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Folder of a random 2-layer, 2-head GPT-2 with the vocabulary and position table of the paper's model."""
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.manual_seed(0)
    config = GPT2Config(vocab_size=271, n_positions=189, n_embd=32, n_layer=2, n_head=2, n_inner=64, resid_pdrop=0.0,
                        embd_pdrop=0.0, attn_pdrop=0.0, tie_word_embeddings=False)
    folder = tmp_path_factory.mktemp("tiny") / "step000001"
    GPT2LMHeadModel(config).eval().save_pretrained(folder)
    return folder


@pytest.fixture(scope="session")
def tiny_bridge(tiny_dir: Path):
    """The random model as a bridge."""
    return load_bridge(tiny_dir)


@pytest.fixture(scope="session")
def tiny_hf(tiny_dir: Path):
    """The random model as a plain Hugging Face model."""
    return load_hf(tiny_dir)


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
def residual_grids(bridge) -> dict[str, ResidualPatchResult]:
    """Residual-stream grids of the two frames of Fig 4, 32 pairs each, determiner skeleton."""
    return {frame_id: patch_grid(bridge, pairs_for_frame(frame_id, "det", N_PAIRS)) for frame_id in ("F002", "F006")}


@pytest.fixture(scope="session")
def heads_f007(bridge) -> HeadPatchResult:
    """Single-head patching of the frame of Fig 6, 32 pairs, determiner skeleton."""
    return patch_heads(bridge, pairs_for_frame("F007", "det", N_PAIRS))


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
