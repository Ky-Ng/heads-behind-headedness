"""Shared fixtures of the tests of ``attentionvis``.

Two models are used. ``tiny_model`` is a random two-layer GPT-2 over the paper's vocabulary, saved to a temporary
folder and loaded with ``attentionvis.patterns.load_eager``; it needs nothing on disk. ``model`` is the paper's
trained checkpoint; tests that use it are marked ``checkpoint`` and are skipped when it is not on disk.
"""

from __future__ import annotations

import doctest
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import pytest
import torch

from attentionvis.patterns import load_eager
from residualpatching.model import LOCAL_CHECKPOINT


@pytest.fixture(scope="session")
def tiny_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Folder of a random 2-layer, 2-head GPT-2 with the vocabulary and position table of the paper's model."""
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.manual_seed(0)
    config = GPT2Config(vocab_size=271, n_positions=189, n_embd=32, n_layer=2, n_head=2, n_inner=64, resid_pdrop=0.0,
                        embd_pdrop=0.0, attn_pdrop=0.0, bos_token_id=None, eos_token_id=None, tie_word_embeddings=False)
    folder = tmp_path_factory.mktemp("tiny") / "step000001"
    GPT2LMHeadModel(config).eval().save_pretrained(folder)
    return folder


@pytest.fixture(scope="session")
def tiny_model(tiny_dir: Path):
    """The random model with eager attention."""
    return load_eager(tiny_dir)


@pytest.fixture(scope="session")
def checkpoint() -> Path:
    """Folder of the paper's checkpoint; the test is skipped when it is not on disk."""
    if not (LOCAL_CHECKPOINT / "model.safetensors").is_file():
        pytest.skip(f"checkpoint not found at {LOCAL_CHECKPOINT}")
    return LOCAL_CHECKPOINT


@pytest.fixture(scope="session")
def model(checkpoint: Path):
    """The paper's model with eager attention."""
    return load_eager(checkpoint)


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
