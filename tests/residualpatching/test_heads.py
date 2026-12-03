"""Single-head patching (``residualpatching.heads``): the hook, the grid, and the values of Fig 6."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from residualpatching import heads
from residualpatching.counterfactuals import CounterfactualPair, pairs_for_frame
from residualpatching.heads import HEAD_SETS, HeadPatchResult, patch_heads, run_head_patched
from residualpatching.metrics import head_positions, logit_dif
from residualpatching.patch import pair_fields, run_patched


def test_constants():
    assert dict(HEAD_SETS) == {"h0": (0,), "h1": (1,), "both": (0, 1)}
    assert list(HEAD_SETS) == ["h0", "h1", "both"]  # the order of the head-set axis: Head 0, Head 1, Both (Table 2)


def check_head_mechanics(bridge, frame_id: str, n_pairs: int) -> HeadPatchResult:
    """Properties of single-head patching that hold for any two-head model; returns the result."""
    pairs = pairs_for_frame(frame_id, "det", n_pairs)
    result = patch_heads(bridge, pairs)
    n_layers, n_predictions = bridge.cfg.n_layers, len(result.prediction_positions)
    assert result.head_sets == ("h0", "h1", "both")
    assert result.logits.shape == (n_pairs, n_layers, 3, n_predictions, 271) and result.logits.dtype == np.float32
    assert not np.isnan(result.logits).any()

    # a head patched with the original's own z is the unpatched run: LogitDif 0
    same = patch_heads(bridge, [CounterfactualPair(pair.frame_id, pair.original, pair.original) for pair in pairs])
    expected = same.original_logits[:, same.prediction_positions]
    np.testing.assert_allclose(same.logits, np.broadcast_to(expected[:, None, None], same.logits.shape), atol=1e-4)

    # both heads of a layer at position p = the layer's whole attention output at p, and nothing else
    ids_original, ids_counterfactual = torch.tensor(result.ids_original), torch.tensor(result.ids_counterfactual)
    for layer in range(n_layers):
        name = f"blocks.{layer}.hook_attn_out"
        with torch.no_grad():
            _, cache = bridge.run_with_cache(ids_counterfactual, names_filter=name)
        for k, position in enumerate(result.prediction_positions):
            positions = torch.full((n_pairs,), position)
            attention_output = run_patched(bridge, ids_original, name, positions, cache[name][:, position])
            np.testing.assert_allclose(attention_output[:, position].numpy(), result.logits[:, layer, 2, k], atol=1e-4)
    return result


def test_head_patching_on_a_random_model(tiny_bridge):
    result = check_head_mechanics(tiny_bridge, "F002", 3)
    assert result.parts_of_speech == ("determiner", "noun", "determiner", "noun", "verb")


def test_run_head_patched_touches_the_chosen_heads_only(tiny_bridge):
    """Patching head 0 and then, separately, head 1 with zeros gives different logits; unchosen heads of ``z`` are ignored."""
    ids = torch.tensor(pair_fields(pairs_for_frame("F002", "det", 1))["ids_original"])
    position = torch.tensor([8])
    zeros, noise = torch.zeros(1, 2, 16), torch.randn(1, 2, 16, generator=torch.Generator().manual_seed(0))
    head_0 = run_head_patched(tiny_bridge, ids, 1, (0,), position, zeros)
    head_1 = run_head_patched(tiny_bridge, ids, 1, (1,), position, zeros)
    assert not torch.allclose(head_0[0, 8], head_1[0, 8], atol=1e-5)
    mixed = torch.stack([zeros[0, 0], noise[0, 1]])[None]  # head 1's entry is noise, but only head 0 is patched
    assert torch.allclose(run_head_patched(tiny_bridge, ids, 1, (0,), position, mixed), head_0)
    assert torch.allclose(head_0[0, :8], tiny_bridge(ids)[0, :8])  # earlier positions are untouched


def test_batches_do_not_change_the_result(tiny_bridge, monkeypatch):
    pairs = pairs_for_frame("F002", "det", 3)
    whole = patch_heads(tiny_bridge, pairs)
    monkeypatch.setattr(heads, "BATCH_SIZE", 4)  # 15 patched runs per layer and head set in batches of 4
    np.testing.assert_allclose(patch_heads(tiny_bridge, pairs).logits, whole.logits, atol=1e-5)


@pytest.mark.checkpoint
def test_head_mechanics_on_the_checkpoint(bridge):
    check_head_mechanics(bridge, "F002", 4)


FIG_6 = {
    # layer -> per head-final token 11 .. 19 of F007: (part of speech, (mean, std) of LogitDif for Head 0, Head 1, both heads).
    # Values: the research code's head_rows(result, layer, whole_sentence=True) (ld_<set>, ld_std_<set>) on the result it
    # stored for seed 42 (subj1_obj0_F007/F007_heads.npz, the data of Fig 6), rounded to three decimals.
    3: (("determiner", (0.896, 0.098), (0.160, 0.119), (1.000, 0.001)),
        ("determiner", (0.863, 0.032), (0.140, 0.053), (1.006, 0.010)),
        ("noun", (-0.073, 0.012), (0.266, 0.029), (0.083, 0.027)),
        ("verb", (-0.005, 0.002), (0.206, 0.034), (0.196, 0.033)),
        ("relativizer", (-0.001, 0.001), (-0.000, 0.001), (-0.001, 0.002)),
        ("noun", (-0.001, 0.000), (0.174, 0.032), (0.173, 0.032)),
        ("determiner", (0.884, 0.051), (0.109, 0.057), (0.999, 0.012)),
        ("noun", (-0.069, 0.017), (0.284, 0.044), (0.103, 0.038)),
        ("verb", (-0.017, 0.008), (0.146, 0.030), (0.111, 0.032))),
    2: (("determiner", (0.000, 0.001), (-0.001, 0.002), (-0.001, 0.002)),
        ("determiner", (-0.003, 0.004), (-0.002, 0.005), (0.000, 0.008)),
        ("noun", (0.282, 0.032), (0.461, 0.048), (0.861, 0.035)),
        ("verb", (0.227, 0.040), (0.379, 0.045), (0.800, 0.030)),
        ("relativizer", (0.001, 0.002), (1.000, 0.002), (1.000, 0.001)),
        ("noun", (0.282, 0.039), (0.395, 0.042), (0.833, 0.029)),
        ("determiner", (-0.006, 0.008), (-0.005, 0.006), (-0.005, 0.012)),
        ("noun", (0.202, 0.031), (0.340, 0.047), (0.705, 0.059)),
        ("verb", (0.251, 0.040), (0.413, 0.049), (0.850, 0.032))),
}


@pytest.mark.checkpoint
@pytest.mark.parametrize("layer", FIG_6)
def test_fig_6_values(heads_f007, layer):
    assert heads_f007.logits.shape == (32, 4, 3, 9, 271)
    assert heads_f007.prediction_positions == tuple(range(10, 19))  # they predict the head-final tokens 11 .. 19
    rows = head_positions(heads_f007, layer)
    assert [row.part_of_speech for row in rows] == [expected[0] for expected in FIG_6[layer]]
    for row, (_, *expected) in zip(rows, FIG_6[layer]):
        assert row.n_pairs == 32
        for name, (mean, std) in zip(HEAD_SETS, expected):
            assert row.logit_dif[name] == pytest.approx(mean, abs=6e-4), (row.predicts, name)
            assert row.logit_dif_std[name] == pytest.approx(std, abs=6e-4), (row.predicts, name)


@pytest.mark.checkpoint
def test_layers_0_and_1_move_nothing(heads_f007):
    """The layers below the Migration Heads are controls: no head set has an effect there."""
    values = logit_dif(heads_f007).mean(0)  # [layer, head_set, prediction]
    assert np.abs(values[:2]).max() < 0.1 and values[2:].max() > 0.99


@pytest.mark.checkpoint
def test_examples_that_need_the_checkpoint(run_skipped_examples, checkpoint):
    failed, attempted = run_skipped_examples(heads)
    assert attempted > 0 and failed == 0
