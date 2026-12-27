"""Loading the checkpoint as a bridge (``residualpatching.model``): where it is looked for, and that the bridge is the model."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from grammar.datasets import EVAL_OFFSETS
from grammar.vocab import VOCAB
from residualpatching import model
from residualpatching.counterfactuals import pairs_for_frame
from residualpatching.model import (
    HUB_REPO, HUB_SUBFOLDER, LOCAL_CHECKPOINT, MAX_LOGIT_GAP, PROBE, checkpoint_dir, hf_logits, hub_checkpoint, load_bridge,
    load_hf, logit_gap, position_ids, word_level_tokenizer,
)
from residualpatching.patch import pair_fields

REPOSITORY = Path(__file__).resolve().parents[2]


def test_constants():
    assert HUB_REPO == "kylelovesllms/translation-syntax-rc_ladder_who_00_22_21_12_02-75000"
    assert HUB_SUBFOLDER == "gpt2-4l2h256d-s42/checkpoints/step075000"
    assert LOCAL_CHECKPOINT == REPOSITORY / "artifacts" / "checkpoints" / "gpt2-4l2h256d-s42" / "step075000"
    assert PROBE == ("<bos>", "the", "dog", "chases", "this", "cat", "<sep>", "the", "dog", "this", "cat", "chases")
    assert MAX_LOGIT_GAP == 1e-3
    assert EVAL_OFFSETS == (0, 50, 99)  # the offsets load_bridge checks


def test_explicit_checkpoint_folder(tmp_path):
    with pytest.raises(FileNotFoundError, match="no config.json"):
        checkpoint_dir(tmp_path)
    (tmp_path / "config.json").write_text("{}")
    assert checkpoint_dir(tmp_path) == tmp_path


def test_local_checkpoint_is_preferred_to_the_hub(tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text("{}")
    monkeypatch.setattr(model, "LOCAL_CHECKPOINT", tmp_path)
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda *args, **kwargs: pytest.fail("the Hub was asked"))
    assert checkpoint_dir() == tmp_path


def test_hub_fallback_asks_for_the_checkpoint_folder_only(tmp_path, monkeypatch):
    """Without a local copy the checkpoint's folder is requested from the Hub (the request itself is replaced here)."""
    calls = []

    def fake_download(repo_id, allow_patterns):
        calls.append((repo_id, allow_patterns))
        return str(tmp_path / "snapshot")

    monkeypatch.setattr(model, "LOCAL_CHECKPOINT", tmp_path / "absent")
    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_download)
    assert checkpoint_dir() == tmp_path / "snapshot" / HUB_SUBFOLDER
    assert calls == [(HUB_REPO, [f"{HUB_SUBFOLDER}/*"])]


def test_hub_checkpoint_asks_for_one_run_and_step(tmp_path, monkeypatch):
    calls = []

    def fake_download(repo_id, allow_patterns):
        calls.append((repo_id, allow_patterns))
        return str(tmp_path)

    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_download)
    assert hub_checkpoint(43, 5_000) == tmp_path / "gpt2-4l2h256d-s43" / "checkpoints" / "step005000"
    assert hub_checkpoint(46, architecture="gpt2-4l4h256d") == tmp_path / "gpt2-4l4h256d-s46" / "checkpoints" / "step075000"
    assert calls == [(HUB_REPO, ["gpt2-4l2h256d-s43/checkpoints/step005000/*"]), (HUB_REPO, ["gpt2-4l4h256d-s46/checkpoints/step075000/*"])]
    assert hub_checkpoint(42) == tmp_path / HUB_SUBFOLDER                  # the paper's checkpoint is the same folder


def test_tokenizer_is_the_vocabulary():
    tokenizer = word_level_tokenizer("toy")
    assert tokenizer.encode(" ".join(VOCAB.tokens)) == list(range(len(VOCAB)))  # every token maps to its own id, no <bos> added
    assert tokenizer.init_kwargs["name_or_path"] == "toy" and tokenizer.pad_token == "<pad>" and tokenizer.bos_token == "<bos>"


def test_position_ids():
    ids = torch.zeros(2, 4, dtype=torch.long)
    assert position_ids(ids, 0) == {}
    assert position_ids(ids, 99)["position_ids"].tolist() == [[99, 100, 101, 102]] * 2


def test_load_hf_passes_the_attention_kernel_only_when_asked(tiny_dir, tiny_hf):
    """The default leaves the kernel to the library (scaled dot product); ``attentionvis.patterns.load_eager`` asks for ``"eager"``."""
    ids = torch.tensor([VOCAB.encode(PROBE)])
    eager = load_hf(tiny_dir, attn_implementation="eager")
    assert tiny_hf.config._attn_implementation == "sdpa" and eager.config._attn_implementation == "eager"
    assert not tiny_hf.training and not eager.training
    with torch.no_grad():
        assert tiny_hf(ids, output_attentions=False).attentions is None
        attentions = eager(ids, output_attentions=True).attentions
    assert len(attentions) == 2 and attentions[0].shape == (1, 2, 12, 12)
    assert torch.allclose(hf_logits(eager, ids), hf_logits(tiny_hf, ids), atol=1e-5)  # the same model, another kernel


def test_bridge_of_a_random_model_matches_hugging_face(tiny_bridge, tiny_hf):
    ids = torch.tensor([VOCAB.encode(PROBE)])
    for offset in EVAL_OFFSETS:
        assert logit_gap(tiny_bridge, tiny_hf, ids, offset) < 1e-5
    assert not torch.allclose(hf_logits(tiny_hf, ids), hf_logits(tiny_hf, ids, 50), atol=1e-3)  # the offset reaches the position table
    assert torch.allclose(tiny_bridge(ids, **position_ids(ids, 50)), hf_logits(tiny_hf, ids, 50), atol=1e-5)
    with torch.no_grad():
        _, cache = tiny_bridge.run_with_cache(ids)
    assert torch.equal(cache["blocks.0.hook_resid_post"], cache["blocks.1.hook_resid_pre"])
    assert cache["blocks.1.attn.hook_z"].shape == (1, 12, 2, 16)  # [batch, position, head, d_head]


def test_load_bridge_refuses_a_bridge_that_is_not_the_model(tiny_dir, monkeypatch):
    monkeypatch.setattr(model, "MAX_LOGIT_GAP", -1.0)  # no bridge can pass
    with pytest.raises(RuntimeError, match="bridge and Hugging Face logits differ"):
        load_bridge(tiny_dir)


@pytest.mark.checkpoint
def test_checkpoint_is_the_model_of_the_paper(checkpoint):
    config = load_hf(checkpoint).config
    assert (config.n_layer, config.n_head, config.n_embd, config.n_inner) == (4, 2, 256, 1024)  # Sec 3.2
    assert (config.vocab_size, config.n_positions, config.tie_word_embeddings) == (271, 189, False)
    assert (config.resid_pdrop, config.embd_pdrop, config.attn_pdrop) == (0.0, 0.0, 0.0)
    assert checkpoint_dir() == checkpoint


@pytest.mark.checkpoint
def test_bridge_of_the_checkpoint_matches_hugging_face(bridge, checkpoint):
    assert (bridge.cfg.n_layers, bridge.cfg.n_heads, bridge.cfg.d_model, bridge.cfg.d_vocab) == (4, 2, 256, 271)
    for name in ("blocks.0.hook_resid_pre", "blocks.3.hook_resid_post", "blocks.3.attn.hook_z"):
        assert name in bridge.hook_dict
    reference = load_hf(checkpoint)
    ids = torch.tensor(pair_fields(pairs_for_frame("F006", "det", 32))["ids_original"])
    for offset in EVAL_OFFSETS:
        assert logit_gap(bridge, reference, ids, offset) < 5e-4  # float32 noise of two attention implementations, about 1e-4
    probe = torch.tensor([VOCAB.encode(PROBE)])
    assert VOCAB.decode(bridge(probe)[0, 6:11].argmax(-1).tolist()) == list(PROBE[7:])  # the model translates Fig 3's sentence


@pytest.mark.checkpoint
def test_examples_that_need_the_checkpoint(run_skipped_examples, checkpoint):
    failed, attempted = run_skipped_examples(model)
    assert attempted > 0 and failed == 0
