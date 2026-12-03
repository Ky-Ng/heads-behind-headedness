"""Residual-stream patching (``residualpatching.patch``): the hook, the grid, and the grids of Fig 4."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from grammar.vocab import VOCAB
from residualpatching import patch
from residualpatching.counterfactuals import CounterfactualPair, pairs_for_frame
from residualpatching.metrics import gold_tokens, logit_dif, mean_std_over_pairs, normalized_logit_difference, sentence_correct
from residualpatching.patch import BATCH_SIZE, PatchResult, ResidualPatchResult, pair_fields, patch_grid, run_patched
from residualpatching.sites import residual_sites


def test_constants():
    assert BATCH_SIZE == 512


def test_pair_fields():
    pairs = pairs_for_frame("F006", "det", 3)
    described = pair_fields(pairs)
    assert set(described) == {"frame_id", "tokens_original", "ids_original", "ids_counterfactual", "prediction_positions",
                              "source_positions", "parts_of_speech"}
    assert set(described) | {"original_logits", "counterfactual_logits", "logits"} == set(PatchResult.__dataclass_fields__)
    assert described["frame_id"] == "F006" and described["ids_original"].shape == described["ids_counterfactual"].shape == (3, 16)
    assert described["tokens_original"][0] == ("<bos>", "every", "owl", "who", "dances", "warns", "this", "elephant", "<sep>",
                                               "every", "dances", "who", "owl", "this", "elephant", "warns")
    assert described["ids_original"][0, 0] == 1 and described["ids_original"][0, 8] == 2  # <bos>, <sep>
    assert VOCAB.decode(described["ids_original"][0].tolist()) == list(described["tokens_original"][0])
    # the counterfactual has the same layout and another word at every position but <bos> and <sep>
    same = described["ids_original"] == described["ids_counterfactual"]
    assert same[:, [0, 8]].all() and not np.delete(same, [0, 8], axis=1).any()
    assert described["prediction_positions"] == (8, 9, 10, 11, 12, 13, 14)
    with pytest.raises(ValueError, match="different sequence layouts"):
        pair_fields(pairs + pairs_for_frame("F006", "full", 1))


def test_run_patched_changes_only_later_positions(tiny_bridge):
    ids = torch.tensor(pair_fields(pairs_for_frame("F002", "det", 2))["ids_original"])
    clean = tiny_bridge(ids)
    patched = run_patched(tiny_bridge, ids, "blocks.0.hook_resid_post", torch.tensor([3, 7]), torch.zeros(2, 32))
    assert torch.allclose(patched[0, :3], clean[0, :3]) and not torch.allclose(patched[0, 3:], clean[0, 3:])
    assert torch.allclose(patched[1, :7], clean[1, :7]) and not torch.allclose(patched[1, 7:], clean[1, 7:])
    assert torch.allclose(tiny_bridge(ids), clean)  # the hook is gone after the run


def check_grid_mechanics(bridge, frame_id: str, n_pairs: int) -> ResidualPatchResult:
    """Properties of a grid that hold for any model; returns the grid."""
    pairs = pairs_for_frame(frame_id, "det", n_pairs)
    result = patch_grid(bridge, pairs)
    n_sites, seq_len, n_predictions = bridge.cfg.n_layers + 1, result.ids_original.shape[1], len(result.prediction_positions)
    assert result.sites == residual_sites(bridge.cfg.n_layers)
    assert result.logits.shape == (n_pairs, n_sites, seq_len, n_predictions, 271) and result.logits.dtype == np.float32
    assert result.original_logits.shape == result.counterfactual_logits.shape == (n_pairs, seq_len, 271)
    for k, position in enumerate(result.prediction_positions):  # NaN exactly after the prediction position
        assert np.isnan(result.logits[:, :, position + 1:, k]).all() and not np.isnan(result.logits[:, :, :position + 1, k]).any()
    # <bos> is the same token at the same position in both runs: patching the embedding there changes nothing
    np.testing.assert_allclose(result.logits[:, 0, 0], result.original_logits[:, result.prediction_positions], atol=1e-4)
    # the last site at the prediction position is all the model reads there: the counterfactual's logits
    for k, position in enumerate(result.prediction_positions):
        np.testing.assert_allclose(result.logits[:, -1, position, k], result.counterfactual_logits[:, position], atol=1e-4)
    values = logit_dif(result)
    last = np.array([values[:, -1, position, k] for k, position in enumerate(result.prediction_positions)])
    np.testing.assert_allclose(last, 1.0, atol=1e-4)
    np.testing.assert_allclose(values[:, 0, 0], 0.0, atol=1e-4)
    return result


def check_extremes(bridge, frame_id: str, n_pairs: int) -> None:
    """Patching in the original's own activations changes nothing (LogitDif 0); replacing the whole layer-0 input by the
    counterfactual's reproduces the counterfactual run (LogitDif 1)."""
    pairs = pairs_for_frame(frame_id, "det", n_pairs)
    same = patch_grid(bridge, [CounterfactualPair(pair.frame_id, pair.original, pair.original) for pair in pairs])
    for k, position in enumerate(same.prediction_positions):
        expected = np.broadcast_to(same.original_logits[:, None, None, position], same.logits[:, :, :position + 1, k].shape)
        np.testing.assert_allclose(same.logits[:, :, :position + 1, k], expected, atol=1e-4)

    result = patch_grid(bridge, pairs)
    ids_original, ids_counterfactual = torch.tensor(result.ids_original), torch.tensor(result.ids_counterfactual)
    with torch.no_grad():
        _, cache = bridge.run_with_cache(ids_counterfactual, names_filter="blocks.0.hook_resid_pre")
        everywhere = bridge.run_with_hooks(ids_original, fwd_hooks=[("blocks.0.hook_resid_pre", lambda stream, hook: cache["blocks.0.hook_resid_pre"])])
        nowhere = bridge.run_with_hooks(ids_original, fwd_hooks=[("blocks.0.hook_resid_pre", lambda stream, hook: stream)])
    np.testing.assert_allclose(everywhere.numpy(), result.counterfactual_logits, atol=1e-4)
    np.testing.assert_allclose(nowhere.numpy(), result.original_logits, atol=1e-4)
    gold_original, gold_counterfactual = gold_tokens(result)
    positions = list(result.prediction_positions)

    def extreme(logits: torch.Tensor) -> np.ndarray:
        return normalized_logit_difference(logits.numpy()[:, positions], gold_original, gold_counterfactual, result.original_logits,
                                           result.counterfactual_logits, result.prediction_positions)

    np.testing.assert_allclose(extreme(everywhere), 1.0, atol=1e-4)
    np.testing.assert_allclose(extreme(nowhere), 0.0, atol=1e-4)


def test_grid_on_a_random_model(tiny_bridge):
    check_grid_mechanics(tiny_bridge, "F002", 3)
    check_extremes(tiny_bridge, "F003", 2)


def test_grid_does_not_depend_on_the_batch_size(tiny_bridge, monkeypatch):
    pairs = pairs_for_frame("F002", "det", 3)
    whole = patch_grid(tiny_bridge, pairs)
    monkeypatch.setattr(patch, "BATCH_SIZE", 7)  # 36 patched runs per site in batches of 7
    np.testing.assert_allclose(patch_grid(tiny_bridge, pairs).logits, whole.logits, atol=1e-5)


@pytest.mark.checkpoint
def test_grid_mechanics_on_the_checkpoint(bridge):
    result = check_grid_mechanics(bridge, "F002", 4)
    assert result.logits.shape == (4, 5, 12, 5, 271)
    check_extremes(bridge, "F002", 4)


FIG_4 = {
    # panel -> (frame, prediction position, source position,
    #           mean LogitDif patched at the prediction position, Embedding .. Layer 3; its std over the 32 pairs;
    #           mean LogitDif patched at the source position; its std)
    # Values: the research code's scaled_logit_diff_pairs with np.nanmean / np.nanstd over the 32 pairs, on the grids it
    # stored for seed 42 (F002.npz, F006.npz), at the five sites kept here, rounded to four decimals.
    "4a determiner": ("F002", 8, 4, (0.0001, 0.0003, 0.0003, 0.0016, 1.0), (0.0008, 0.0013, 0.0011, 0.0098, 0.0),
                      (0.9994, 1.0003, 1.0002, 0.9998, 0.0), (0.0081, 0.0089, 0.0085, 0.0084, 0.0)),
    "4b relativizer": ("F006", 10, 3, (-0.0002, -0.0003, -0.0003, 0.9941, 1.0), (0.0025, 0.0031, 0.0030, 0.0036, 0.0),
                       (1.0010, 1.0012, 1.0015, 0.0, 0.0), (0.0041, 0.0037, 0.0036, 0.0, 0.0)),
    "4c verb": ("F002", 10, 3, (0.0003, 0.0013, 0.0006, 0.8251, 1.0), (0.0025, 0.0036, 0.0034, 0.0337, 0.0),
                (0.9998, 0.9992, 0.9993, 0.1676, 0.0), (0.0054, 0.0041, 0.0038, 0.0306, 0.0)),
    "4d noun": ("F002", 9, 5, (-0.0002, -0.0011, -0.0006, 0.7809, 1.0), (0.0025, 0.0046, 0.0034, 0.0346, 0.0),
                (1.0024, 1.0028, 1.0025, 0.2251, 0.0), (0.0157, 0.0142, 0.0151, 0.0404, 0.0)),
}

PAPER_FIG_4 = {"4a determiner": (4, "1.00", None), "4b relativizer": (3, "0.99", None), "4c verb": (3, "0.83", "0.03"),
               "4d noun": (3, "0.78", "0.03")}
"""Panel -> (row, LogitDif, ±) as quoted in Sec 4.1 and the caption of Fig 4: "LOGITDIF of 1.0" at layer 3 (4a), "0.99" at
layer 2 (4b), "0.83 ± 0.03" (4c), "0.78 ± 0.03" (4d)."""


@pytest.mark.checkpoint
@pytest.mark.parametrize("panel", FIG_4)
def test_fig_4_grids(residual_grids, panel):
    frame_id, position, source, own_mean, own_std, source_mean, source_std = FIG_4[panel]
    result = residual_grids[frame_id]
    assert result.logits.shape[:2] == (32, 5) and sentence_correct(result).all()
    k = result.prediction_positions.index(position)
    assert result.source_positions[k] == source
    mean, std = mean_std_over_pairs(logit_dif(result))
    np.testing.assert_allclose(mean[:, position, k], own_mean, atol=1e-4)
    np.testing.assert_allclose(std[:, position, k], own_std, atol=1e-4)
    np.testing.assert_allclose(mean[:, source, k], source_mean, atol=1e-4)
    np.testing.assert_allclose(std[:, source, k], source_std, atol=1e-4)
    row, value, spread = PAPER_FIG_4[panel]
    assert f"{mean[row, position, k]:.2f}" == value
    assert spread is None or f"{std[row, position, k]:.2f}" == spread
    # the same statistics through the other route: all pairs are kept, so masking changes nothing beyond float32 rounding
    masked_mean, masked_std = mean_std_over_pairs(logit_dif(result), sentence_correct(result))
    np.testing.assert_allclose(masked_mean, mean, atol=1e-6, equal_nan=True)
    np.testing.assert_allclose(masked_std, std, atol=1e-6, equal_nan=True)


@pytest.mark.checkpoint
def test_too_early_and_too_late_patches_do_nothing(residual_grids):
    """Sec 4.1 on Fig 4b: (l = 2, t = 3) is after the relativizer's depth budget, (l = 1, t = 10) is too early."""
    result = residual_grids["F006"]
    mean, _ = mean_std_over_pairs(logit_dif(result))
    k = result.prediction_positions.index(10)
    assert abs(mean[3, 3, k]) < 0.005 and abs(mean[2, 10, k]) < 0.005  # site 3 is Layer 2, site 2 is Layer 1


@pytest.mark.checkpoint
def test_examples_that_need_the_checkpoint(run_skipped_examples, checkpoint):
    failed, attempted = run_skipped_examples(patch)
    assert attempted > 0 and failed == 0

