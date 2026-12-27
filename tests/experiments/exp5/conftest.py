"""Shared fixtures of the tests of Experiment 5: which clause does a verb close?

``bridge`` is the paper's trained checkpoint (seed 42); tests that use it are marked ``checkpoint`` and are skipped
when it is not on disk. ``plain_model`` is the same checkpoint without hooks. ``tiny_bridge`` and ``tiny_hf`` are a
random two-layer GPT-2 over the paper's vocabulary, built in a temporary folder (as in ``tests/residualpatching``):
they need nothing on disk and carry the tests of where and from which pair a cell is patched. The tests read nothing
outside this repository.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from residualpatching.model import LOCAL_CHECKPOINT, load_bridge, load_hf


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
    """The random model as a plain Hugging Face model, with no hooks of the bridge."""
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
def plain_model(checkpoint: Path):
    """The paper's model as a plain Hugging Face model, with no hooks: the reference the grids are compared with."""
    return load_hf(checkpoint)
