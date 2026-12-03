"""Tests of training/model.py: the architecture of Sec 3.2, initial weights equal to the research code's, checkpoint files."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest
import torch
from transformers import GPT2LMHeadModel

from grammar.vocab import VOCAB
from training.model import ARCHITECTURES, PAPER_ARCHITECTURE, Architecture, build_model, build_tokenizer, gpt2_config, save_checkpoint

# Digests (conftest.state_digest) of the state dict the research code's `build_model` returned for a run
# (seed python, numpy and torch with the run seed, then GPT2LMHeadModel(config)), printed by that code.
INIT_DIGESTS = {
    ("gpt2-4l2h256d", 42): "1f6ffe549dacca671754f5ef9dfd547779274b2235e27a5fe698d115b567574f",
    ("gpt2-4l4h256d", 42): "1f6ffe549dacca671754f5ef9dfd547779274b2235e27a5fe698d115b567574f",
    ("gpt2-4l2h256d", 43): "211b3dc0f9329024382c09fe33bf84e6315183151274b4bf4e5287aefe2fae70",
    ("gpt2-4l4h256d", 46): "cc2bfb665a781e80d40eee5ee72f225ce26675a4fb053f71299b6b905df0f419",
}

# sha256 of the files of the research run's checkpoint gpt2-4l2h256d-s42/checkpoints/step075000 (transformers 5.20.2,
# tokenizers 0.23.3). model.safetensors there has 13,391,944 bytes.
CHECKPOINT_FILES = {
    "config.json": "c43226f3977e16fc12ee0604a7404ce1b07b415632f7551159b963359130b6b3",
    "generation_config.json": "1a00f417d2531e0138778b4a6aa39eea3946f7ebf39a37fc18dd31c54ffc79d0",
    "tokenizer.json": "0b24d258b9f2c64e282e6fd0338adde06aa945901d753301a859749717e0e72c",
    "tokenizer_config.json": "e9db99eddd9e9c1863f341fbcf232256c70551581d4fa9467defe7951c71ade9",
}
SAFETENSORS_BYTES = 13_391_944


def test_architectures() -> None:
    assert PAPER_ARCHITECTURE == Architecture(n_layer=4, n_head=2, d_model=256, d_mlp=1024)
    assert PAPER_ARCHITECTURE.name == "gpt2-4l2h256d"
    assert dict(ARCHITECTURES) == {"gpt2-4l2h256d": Architecture(4, 2), "gpt2-4l4h256d": Architecture(4, 4)}
    with pytest.raises(TypeError):
        ARCHITECTURES["gpt2-2l2h256d"] = Architecture(2, 2)          # a read-only mapping


def test_config_of_the_paper_model() -> None:
    config = gpt2_config()
    assert (config.n_layer, config.n_head, config.n_embd, config.n_inner) == (4, 2, 256, 1024)
    assert (config.vocab_size, config.n_positions) == (271, 189)
    assert (config.resid_pdrop, config.embd_pdrop, config.attn_pdrop) == (0.0, 0.0, 0.0)
    assert config.tie_word_embeddings is False
    assert (config.pad_token_id, config.bos_token_id, config.eos_token_id) == (0, 1, None)
    assert (config.activation_function, config.initializer_range, config.layer_norm_epsilon) == ("gelu_new", 0.02, 1e-5)
    assert gpt2_config(ARCHITECTURES["gpt2-4l4h256d"]).n_head == 4


def test_model_shape() -> None:
    model = build_model()
    assert sum(p.numel() for p in model.parameters()) == 3_346_688
    assert tuple(model.transformer.wte.weight.shape) == (271, 256)
    assert tuple(model.transformer.wpe.weight.shape) == (189, 256)
    assert tuple(model.lm_head.weight.shape) == (271, 256) and model.lm_head.bias is None
    assert model.lm_head.weight is not model.transformer.wte.weight                  # untied
    assert not torch.equal(model.lm_head.weight, model.transformer.wte.weight)
    assert all(module.p == 0.0 for module in model.modules() if isinstance(module, torch.nn.Dropout))


@pytest.mark.parametrize(("architecture", "seed"), list(INIT_DIGESTS))
def test_initial_weights_equal_the_research_code(architecture: str, seed: int, state_digest: Callable) -> None:
    assert state_digest(build_model(ARCHITECTURES[architecture], seed).state_dict()) == INIT_DIGESTS[architecture, seed]


def test_the_seed_sets_the_initial_weights(state_digest: Callable) -> None:
    first, again, other = (state_digest(build_model(seed=seed).state_dict()) for seed in (42, 42, 43))
    assert first == again != other
    # both architectures of the sweep have the same parameter shapes, hence the same initial weights
    two_heads, four_heads = (build_model(ARCHITECTURES[name], 44).state_dict() for name in ARCHITECTURES)
    assert all(torch.equal(two_heads[key], four_heads[key]) for key in two_heads)


def test_checkpoint_files_equal_the_research_checkpoint(tmp_path: Path, sha256_file: Callable) -> None:
    folder = save_checkpoint(build_model(), tmp_path / "step000000")
    assert sorted(path.name for path in folder.iterdir()) == sorted([*CHECKPOINT_FILES, "model.safetensors"])
    assert {name: sha256_file(folder / name) for name in CHECKPOINT_FILES} == CHECKPOINT_FILES
    assert (folder / "model.safetensors").stat().st_size == SAFETENSORS_BYTES


def test_checkpoint_loads_back(tmp_path: Path, tiny: Architecture) -> None:
    model = build_model(tiny, seed=7)
    loaded = GPT2LMHeadModel.from_pretrained(save_checkpoint(model, tmp_path / "checkpoint"))
    state = model.state_dict()
    assert all(torch.equal(state[key], value) for key, value in loaded.state_dict().items())


def test_tokenizer() -> None:
    tokenizer = build_tokenizer()
    assert tokenizer.get_vocab() == {token: i for i, token in enumerate(VOCAB.tokens)}
    assert tokenizer("the dog which admires birds chases this cat")["input_ids"] == VOCAB.encode(
        "the dog which admires birds chases this cat".split())                    # no <bos>, no <sep> added
    assert (tokenizer.pad_token, tokenizer.bos_token, tokenizer.sep_token, tokenizer.eos_token) == ("<pad>", "<bos>", "<sep>", None)
    assert tokenizer.model_max_length == 189


def test_tokenizer_file_names_an_unknown_token_that_is_not_in_the_vocabulary(tmp_path: Path) -> None:
    build_tokenizer().save_pretrained(tmp_path)
    saved = json.loads((tmp_path / "tokenizer.json").read_text())
    assert saved["model"]["unk_token"] == "<unk>" and "<unk>" not in saved["model"]["vocab"]
    assert len(saved["model"]["vocab"]) == 271
    with pytest.raises(Exception):
        build_tokenizer()("the unicorn")


@pytest.mark.checkpoint
def test_paper_checkpoint_has_this_architecture_and_these_files(checkpoint_dir: Path, sha256_file: Callable) -> None:
    assert {name: sha256_file(checkpoint_dir / name) for name in CHECKPOINT_FILES} == CHECKPOINT_FILES
    assert (checkpoint_dir / "model.safetensors").stat().st_size == SAFETENSORS_BYTES
    trained = GPT2LMHeadModel.from_pretrained(checkpoint_dir).state_dict()
    fresh = build_model().state_dict()
    assert {key: value.shape for key, value in trained.items()} == {key: value.shape for key, value in fresh.items()}
