"""LogitDif and the summary quantities (``residualpatching.metrics``): hand-built logits, then the numbers of Sec 4."""

from __future__ import annotations

import numpy as np
import pytest

from residualpatching import metrics
from residualpatching.heads import HEAD_SETS, HeadPatchResult
from residualpatching.metrics import (
    LABELS, MIN_PAIRS, THRESHOLD, HeadPosition, by_part_of_speech, first_site, gold_tokens, head_label, head_positions, iia,
    logit_dif, mean_std_over_pairs, normalized_logit_difference, others_intact, residual_positions, sentence_correct,
    top_tokens,
)
from residualpatching.patch import ResidualPatchResult

VOCAB_SIZE = 4
TOKENS = ("<bos>", "a", "<sep>", "a")  # one word per side: position 2 (<sep>) predicts position 3, whose source is position 1


def test_constants():
    assert THRESHOLD == 0.5 and MIN_PAIRS == 16
    assert LABELS == ("h0", "h1", "either", "joint", "none")


def one_hot(token: int, scale: float = 5.0) -> np.ndarray:
    row = np.zeros(VOCAB_SIZE, dtype=np.float32)
    row[token] = scale
    return row


def hand_grid() -> ResidualPatchResult:
    """Two pairs, two sites, sequences ``<bos> x <sep> x``; the word is token 2 in the originals and token 3 in the counterfactuals.

    Site 0: patching the source (position 1) gives the counterfactual's token, patching ``<sep>`` nothing.
    Site 1: the word has moved, so patching the source does nothing and patching ``<sep>`` gives the counterfactual's token.
    Patching ``<bos>`` never does anything, except for pair 0 at site 0, where it moves the logits halfway.
    """
    ids_original, ids_counterfactual = np.array([[1, 2, 0, 2]] * 2), np.array([[1, 3, 0, 3]] * 2)
    unpatched = np.zeros((2, 4, VOCAB_SIZE), dtype=np.float32)
    original, counterfactual = unpatched.copy(), unpatched.copy()
    original[:, 2], counterfactual[:, 2] = one_hot(2), one_hot(3)
    logits = np.full((2, 2, 4, 1, VOCAB_SIZE), np.nan, dtype=np.float32)  # [pair, site, position, prediction, vocab]
    logits[:, :, 0, 0] = one_hot(2)
    logits[0, 0, 0, 0] = one_hot(2, 2.5) + one_hot(3, 2.5)
    logits[:, 0, 1, 0], logits[:, 0, 2, 0] = one_hot(3), one_hot(2)
    logits[:, 1, 1, 0], logits[:, 1, 2, 0] = one_hot(2), one_hot(3)
    return ResidualPatchResult("F", (TOKENS, TOKENS), ids_original, ids_counterfactual, (2,), (1,), ("noun",), original,
                               counterfactual, logits, sites=("blocks.0.hook_resid_pre", "blocks.0.hook_resid_post"))


def test_gold_tokens_and_top_tokens():
    result = hand_grid()
    gold_original, gold_counterfactual = gold_tokens(result)
    assert gold_original.tolist() == [[2], [2]] and gold_counterfactual.tolist() == [[3], [3]]
    assert top_tokens(result.logits)[:, 0, :, 0].tolist() == [[2, 3, 2, 0], [2, 3, 2, 0]]  # 0 where the logits are NaN


def test_logit_dif_is_0_for_the_original_and_1_for_the_counterfactual():
    """LogitDif = (d_patched - d_original) / (d_counterfactual - d_original) with d = logit[y_cf] - logit[y_og]."""
    result = hand_grid()
    values = logit_dif(result)
    assert values.shape == (2, 2, 4, 1)
    assert values[:, 0, :3, 0].tolist() == [[0.5, 1.0, 0.0], [0.0, 1.0, 0.0]]
    assert values[:, 1, :3, 0].tolist() == [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]
    assert np.isnan(values[:, :, 3]).all()  # after the prediction position
    # by hand for pair 0, site 0, <bos>: d_patched = 2.5 - 2.5 = 0, d_original = 0 - 5, d_counterfactual = 5 - 0
    assert (0.0 - -5.0) / (5.0 - -5.0) == values[0, 0, 0, 0]


def test_logit_dif_uses_the_two_gold_tokens_not_the_top_logit():
    """A third token with the largest logit in the patched run does not enter the metric."""
    gold_original, gold_counterfactual = np.array([[1]]), np.array([[2]])
    original, counterfactual = np.zeros((1, 1, VOCAB_SIZE)), np.zeros((1, 1, VOCAB_SIZE))
    original[0, 0], counterfactual[0, 0] = (0.0, 4.0, 0.0, 0.0), (0.0, 0.0, 4.0, 0.0)
    patched = np.array([[[0.0, 1.0, 3.0, 9.0]]])  # token 3 is on top; d = 3 - 1 = 2
    value = normalized_logit_difference(patched, gold_original, gold_counterfactual, original, counterfactual, (0,))
    assert value.tolist() == [[(2.0 - -4.0) / (4.0 - -4.0)]] == [[0.75]]


def test_mean_std_over_pairs():
    values = np.array([[[0.0, 1.0]], [[1.0, 1.0]], [[5.0, np.nan]]])  # [pair, patch, prediction]
    mean, std = mean_std_over_pairs(values)
    assert mean.tolist() == [[2.0, 1.0]] and std[0, 1] == 0.0
    assert std[0, 0] == pytest.approx(np.sqrt(14 / 3))  # population standard deviation, not sqrt(14 / 2) and not divided by sqrt(n)
    mean, std = mean_std_over_pairs(values, np.array([True, True, False]))
    assert mean.tolist() == [[0.5, 1.0]] and std.tolist() == [[0.5, 0.0]]
    mean, std = mean_std_over_pairs(values, np.array([False, False, False]))
    assert np.isnan(mean).all() and np.isnan(std).all()


def test_sentence_correct():
    result = hand_grid()
    assert sentence_correct(result).tolist() == [True, True]
    wrong = result.counterfactual_logits.copy()
    wrong[1, 2] = one_hot(1)  # pair 1's counterfactual is mistranslated at <sep>
    broken = ResidualPatchResult(**{**vars(result), "counterfactual_logits": wrong})
    assert sentence_correct(broken).tolist() == [True, False]


def test_iia_and_first_site():
    flips = iia(hand_grid())
    assert flips.shape == (2, 4, 1)
    assert flips[:, :3, 0].tolist() == [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] and np.isnan(flips[:, 3, 0]).all()
    assert first_site(flips[:, 2, 0], above=True) == 1 and first_site(flips[:, 1, 0], above=False) == 1
    assert first_site(np.array([0.1, 0.49]), above=True) is None and first_site(np.array([0.5]), above=True) == 0
    assert first_site(np.array([np.nan, 0.9]), above=False) is None


def test_residual_positions_on_hand_built_logits():
    result = hand_grid()
    (row,) = residual_positions(result)
    assert (row.prediction_position, row.predicts, row.part_of_speech, row.source_position, row.source_token) == (2, "3_a", "noun", 1, "1_a")
    assert (row.migration_site, row.source_release_site, row.stored_copy, row.n_copies) == ("Layer 0", "Layer 0", "no", 0)
    # make <bos> flip the prediction at the embedding for both pairs: a third position that holds the word
    logits = result.logits.copy()
    logits[:, 0, 0, 0] = one_hot(3)
    (row,) = residual_positions(ResidualPatchResult(**{**vars(result), "logits": logits}))
    assert row.stored_copy == "0_<bos> at Embedding (IIA 1.00)" and row.n_copies == 1
    # a site that never moves the word
    logits = result.logits.copy()
    logits[:, 1, 1, 0], logits[:, 1, 2, 0] = one_hot(3), one_hot(2)
    (row,) = residual_positions(ResidualPatchResult(**{**vars(result), "logits": logits}))
    assert (row.migration_site, row.source_release_site) == ("none", "never")


def test_others_intact_on_hand_built_logits():
    """Two prediction positions; a patch at position 0 breaks the other position's prediction in one of two pairs at one of two sites."""
    tokens = ("<bos>", "a", "b", "<sep>", "a", "b")  # positions 3 and 4 predict; their sources are 1 and 2
    ids = np.array([[1, 2, 3, 0, 2, 3]] * 2)
    unpatched = np.zeros((2, 6, VOCAB_SIZE), dtype=np.float32)
    unpatched[:, 3], unpatched[:, 4] = one_hot(2), one_hot(3)
    logits = np.full((2, 2, 6, 2, VOCAB_SIZE), np.nan, dtype=np.float32)
    logits[:, :, :4, 0], logits[:, :, :5, 1] = one_hot(2), one_hot(3)
    logits[0, 0, 0, 1] = one_hot(1)  # patching <bos> at site 0 breaks the second prediction of pair 0
    result = ResidualPatchResult("F", (tokens, tokens), ids, ids, (3, 4), (1, 2), ("noun", "noun"), unpatched, unpatched, logits,
                                 sites=("blocks.0.hook_resid_pre", "blocks.0.hook_resid_post"))
    intact = others_intact(result)
    # for k = 0 the other position is j = 1: cells reachable by both are positions 0 .. 3, without j's own positions 4 and 2:
    # positions 0, 1, 3 at 2 sites for 2 pairs = 12 cells, one of them broken
    assert intact.tolist() == pytest.approx([11 / 12, 1.0])


def test_head_label():
    assert [head_label(*rates) for rates in [(1.0, 0.0, 1.0), (0.0, 1.0, 1.0), (1.0, 1.0, 1.0), (0.3, 0.4, 1.0), (0.9, 0.0, 0.2)]] == \
        ["h0", "h1", "either", "joint", "none"]
    assert head_label(0.5, 0.49, 0.5) == "h0" and head_label(0.0, 0.0, float("nan")) == "none"


def hand_heads(correct: tuple[bool, bool] = (True, True)) -> HeadPatchResult:
    """Two pairs, one layer, ``<bos> x <sep> x``: head 0 moves the logits a quarter (pair 0) or half (pair 1) of the way, head 1
    moves nothing, both heads move them all the way."""
    ids_original, ids_counterfactual = np.array([[1, 2, 0, 2]] * 2), np.array([[1, 3, 0, 3]] * 2)
    original, counterfactual = np.zeros((2, 4, VOCAB_SIZE), np.float32), np.zeros((2, 4, VOCAB_SIZE), np.float32)
    original[:, 2], counterfactual[:, 2] = one_hot(2, 4.0), one_hot(3, 4.0)
    for pair, right in enumerate(correct):
        if not right:
            original[pair, 2] = one_hot(1, 4.0)
    logits = np.zeros((2, 1, 3, 1, VOCAB_SIZE), np.float32)  # [pair, layer, head_set, prediction, vocab]
    logits[0, 0, 0, 0], logits[1, 0, 0, 0] = one_hot(2, 3.0) + one_hot(3, 1.0), one_hot(2, 2.0) + one_hot(3, 2.0)
    logits[:, 0, 1, 0], logits[:, 0, 2, 0] = one_hot(2, 4.0), one_hot(3, 4.0)
    return HeadPatchResult("F", (TOKENS, TOKENS), ids_original, ids_counterfactual, (2,), (1,), ("noun",), original,
                           counterfactual, logits, head_sets=tuple(HEAD_SETS))


def test_head_positions_on_hand_built_logits():
    (row,) = head_positions(hand_heads(), 0)
    assert (row.prediction_position, row.predicts, row.part_of_speech, row.source_position, row.source_token, row.n_pairs) == \
        (2, "3_a", "noun", 1, "1_a", 2)
    assert row.logit_dif == {"h0": 0.375, "h1": 0.0, "both": 1.0}  # mean of 0.25 and 0.5
    assert row.logit_dif_std == {"h0": 0.125, "h1": 0.0, "both": 0.0}  # population std of 0.25 and 0.5
    assert row.iia == {"h0": 0.0, "h1": 0.0, "both": 1.0} and row.label == "joint"  # equal logits: argmax is the original's token


def test_head_positions_use_correctly_translated_pairs_only():
    (row,) = head_positions(hand_heads(correct=(False, True)), 0)
    assert row.n_pairs == 1 and row.logit_dif["h0"] == 0.5 and row.logit_dif_std["h0"] == 0.0
    (row,) = head_positions(hand_heads(correct=(False, False)), 0)
    assert row.n_pairs == 0 and row.label == "n/a" and np.isnan(row.logit_dif["both"])


def test_by_part_of_speech():
    def position(part: str, h1: float, n_pairs: int = 32, label: str = "h1") -> HeadPosition:
        return HeadPosition(8, "9_x", part, 2, "2_x", n_pairs, {"h0": 0.0, "h1": h1, "both": 1.0}, {}, {}, label)
    pooled = by_part_of_speech([position("noun", 1.0), position("verb", 0.2, label="joint"), position("noun", 0.8),
                                position("noun", 0.0, n_pairs=15), position("adverb", 0.3, n_pairs=15)])
    assert list(pooled) == ["noun", "verb", "adverb"]
    noun = pooled["noun"]
    assert (noun.n_positions, noun.n_dropped) == (2, 1)  # the position with 15 < MIN_PAIRS pairs is left out
    assert noun.logit_dif["h1"] == pytest.approx(0.9) and noun.logit_dif_std["h1"] == pytest.approx(0.1)  # over positions, ddof 0
    assert noun.labels == {"h0": 0, "h1": 2, "either": 0, "joint": 0, "none": 0}
    assert pooled["verb"].labels["joint"] == 1 and pooled["verb"].logit_dif_std["h1"] == 0.0
    assert pooled["adverb"].n_positions == 0 and np.isnan(pooled["adverb"].logit_dif["h1"])


# ---------------------------------------------------------------------------------------------------------------------
# The paper's checkpoint
# ---------------------------------------------------------------------------------------------------------------------

RESIDUAL_ROWS = {
    # frame -> per prediction position (predicted token of pair 0, part of speech, migration site, source release site).
    # From the summaries the research code wrote for seed 42, determiner skeleton (analysis/summary_gpt2-4l2h256d-s42.md):
    # there the sites also include each layer's attention output, and "L2 mid" / "L3 mid" (after the attention of layer 2 / 3)
    # are the values of both site columns. With the layer outputs alone the first site is the output of that layer.
    # In all rows the research summary has "stored copy: no" and "other positions intact: 100.0%".
    "F002": (("7_this", "determiner", "Layer 3", "Layer 3"), ("8_cat", "noun", "Layer 2", "Layer 2"),
             ("9_every", "determiner", "Layer 3", "Layer 3"), ("10_vulture", "noun", "Layer 2", "Layer 2"),
             ("11_rescues", "verb", "Layer 2", "Layer 2")),
    "F006": (("9_every", "determiner", "Layer 3", "Layer 3"), ("10_dances", "verb", "Layer 2", "Layer 2"),
             ("11_who", "relativizer", "Layer 2", "Layer 2"), ("12_owl", "noun", "Layer 2", "Layer 2"),
             ("13_this", "determiner", "Layer 3", "Layer 3"), ("14_elephant", "noun", "Layer 2", "Layer 2"),
             ("15_warns", "verb", "Layer 2", "Layer 2")),
}


@pytest.mark.checkpoint
@pytest.mark.parametrize("frame_id", RESIDUAL_ROWS)
def test_depth_budget_and_no_backup_positions(residual_grids, frame_id):
    """Sec 4.1: determiners migrate at layer 3, relativizers and content words by layer 2; no other position holds a copy."""
    rows = residual_positions(residual_grids[frame_id])
    assert tuple((row.predicts, row.part_of_speech, row.migration_site, row.source_release_site) for row in rows) == RESIDUAL_ROWS[frame_id]
    assert all(row.stored_copy == "no" and row.n_copies == 0 and row.others_intact == 1.0 for row in rows)


@pytest.mark.checkpoint
def test_iia_follows_the_handoff(residual_grids):
    result = residual_grids["F002"]
    flips = iia(result)
    k = result.prediction_positions.index(8)  # predicts the object's determiner; its source is position 4
    assert flips[:, 8, k].tolist() == [0.0, 0.0, 0.0, 0.0, 1.0] and flips[:, 4, k].tolist() == [1.0, 1.0, 1.0, 1.0, 0.0]
    assert others_intact(result).tolist() == [1.0] * 5


@pytest.mark.checkpoint
def test_examples_that_need_the_checkpoint(run_skipped_examples, checkpoint):
    failed, attempted = run_skipped_examples(metrics)
    assert attempted > 0 and failed == 0
