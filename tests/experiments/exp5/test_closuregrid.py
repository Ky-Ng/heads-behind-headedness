"""Tests of the grid of Experiment 5 (``closuregrid``).

The first part scores hand-made logits and needs no model. The second part runs the patch itself (``patch_runs``) on
a random two-layer model that needs no checkpoint, against a plain Hugging Face model with forward hooks written
here. The third part, marked ``checkpoint``, runs small grids (8 pairs) on the paper's model and checks them against
what is known by construction and against a plain Hugging Face model with no hooks.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from experiments.exp5 import closuregrid
from experiments.exp5.closuregrid import (
    NOMINAL_IDS, READ_NAMES, VERB_IDS, ClosureGrid, PatchedRuns, blank_grid, class_log_odds, closure_grid, encode, logit_difference,
    normalized, other_tags, patch_pairs, patch_runs, read_positions, score, token_ids, translated, unpatched, verdict,
)
from experiments.exp5.config import (
    ADJ_INTO_VERB, CONTRAST_NAMES, DIRECTIONS, M1_CONTRASTS, OTHER_TAGS, ROLES, SITE_LABELS, VARIANTS, VERB_INTO_ADJ,
)
from experiments.exp5.pairs import sample_pairs
from grammar.vocab import VOCAB
from residualpatching.model import hf_logits
from residualpatching.sites import residual_sites

VOCAB_SIZE = len(VOCAB.tokens)
SITES = residual_sites(4)

N_SMALL = 8
"""Pairs per grid in the model tests, so that they run in a few seconds."""

SMALL_GRIDS = (("C1", "bare", "verb_into_adj", 0), ("C1", "bare", "adj_into_verb", 0), ("C4", "det", "verb_into_adj", 50),
               ("C4", "det", "adj_into_verb", 50), ("C1-trained", "det", "adj_into_verb", 99), ("C5", "bare", "verb_into_adj", 0))
"""(contrast, variant, direction, offset) of the grids of the model tests: equal and unequal sentence lengths, both
directions, every offset, with and without M1."""

OTHER = {VERB_INTO_ADJ: ADJ_INTO_VERB, ADJ_INTO_VERB: VERB_INTO_ADJ}
"""A direction -> the direction whose original is this one's counterfactual."""

LD_MEASUREMENTS = ("m2", "m0", "mrel")
"""The three measurements that are a normalized logit difference: fields of ``ClosureGrid``."""


@pytest.fixture(scope="module")
def small_grids(bridge) -> dict[tuple[str, str, str, int], ClosureGrid]:
    """The grids of :data:`SMALL_GRIDS`, 8 pairs each, reported from one kept pair on."""
    return {key: closure_grid(bridge, *key, n_pairs=N_SMALL, min_kept=1) for key in SMALL_GRIDS}


# ---------------------------------------------------------------------------------------------------------------------
# without a model
# ---------------------------------------------------------------------------------------------------------------------

def one_hot(ids: np.ndarray, scale: float = 10.0) -> np.ndarray:
    """Logits of a model that translates perfectly: at every position, ``scale`` on the next token of the sequence."""
    logits = np.zeros((*ids.shape, VOCAB_SIZE), np.float32)
    rows, positions = np.meshgrid(np.arange(ids.shape[0]), np.arange(ids.shape[1] - 1), indexing="ij")
    logits[rows, positions, ids[:, 1:]] = scale
    return logits


def synthetic(name: str, variant: str, direction: str, t: float = 0.0, n_pairs: int = 20, wrong: tuple[int, ...] = (),
              counterfactual_at_its_own: bool = True, **kwargs) -> ClosureGrid:
    """A grid whose two unpatched runs translate perfectly and whose every patched run has, at each reading position,
    the logits ``(1 - t) * original + t * counterfactual``, the counterfactual read at its own positions (or, with
    ``counterfactual_at_its_own`` False, at the original's positions, which is not what a patch gives). The pairs in
    ``wrong`` have a mistranslated counterfactual."""
    pairs = sample_pairs(name, variant, n_pairs)
    at, reads = pairs[0].layout, read_positions(pairs, direction)
    original = one_hot(encode([pair.original(direction) for pair in pairs]))
    counterfactual = one_hot(encode([pair.counterfactual(direction) for pair in pairs]))
    reads_counterfactual = read_positions(pairs, OTHER[direction]) if counterfactual_at_its_own else reads
    mixed = (1 - t) * original[:, list(reads)] + t * counterfactual[:, list(reads_counterfactual)]  # [pair, read, vocab]
    logits = np.broadcast_to(mixed[:, None, None], (n_pairs, len(SITES), at.verb, len(reads), VOCAB_SIZE)).copy()
    for i in wrong:
        counterfactual[i, -2] = 0.0  # the last prediction of the counterfactual is no longer the gold word
    return score(pairs, direction, PatchedRuns(SITES, tuple(range(1, at.verb + 1)), reads, original, counterfactual, logits), **kwargs)


def test_class_ids():
    assert len(VERB_IDS) == 104 == len(set(VERB_IDS)) and len(NOMINAL_IDS) == 52 + 26 + 5 == len(set(NOMINAL_IDS))
    assert not set(VERB_IDS) & set(NOMINAL_IDS)
    decoded = set(VOCAB.decode(list(NOMINAL_IDS)))
    assert {"the", "this", "every", "these", "those", "cat", "cats", "angry"} <= decoded and "which" not in decoded and "angrily" not in decoded
    assert {"chases", "chase", "naps", "nap"} <= set(VOCAB.decode(list(VERB_IDS)))


def test_class_log_odds_is_the_log_ratio_of_summed_probabilities():
    logits = np.random.default_rng(0).normal(size=(3, 4, VOCAB_SIZE)) * 5
    probabilities = np.exp(logits - logits.max(-1, keepdims=True))
    probabilities /= probabilities.sum(-1, keepdims=True)
    expected = np.log(probabilities[..., list(VERB_IDS)].sum(-1)) - np.log(probabilities[..., list(NOMINAL_IDS)].sum(-1))
    assert np.allclose(class_log_odds(logits), expected) and class_log_odds(logits).shape == (3, 4)
    assert np.allclose(class_log_odds(logits + 1000.0), expected)  # no overflow, and the softmax normaliser cancels


def test_normalized_and_verdict():
    assert normalized(np.array([[[2.0, 5.0], [8.0, 11.0]]]), np.array([2.0]), np.array([8.0])).tolist() == [[[0.0, 0.5], [1.0, 1.5]]]
    assert [verdict(x) for x in (1.2, 0.5, 0.4999, 0.2, 0.1999, 0.0, -1.0, np.nan)] == ["carries", "carries", "partial", "partial", "none", "none",
                                                                                         "none", "not reported"]


def test_translated_checks_sep_and_every_head_final_position_but_the_last():
    ids = encode([pair.verb for pair in sample_pairs("C1", n_pairs=3)])
    logits = one_hot(ids)
    n = 6
    assert translated(logits, ids, n).tolist() == [True, True, True]
    logits[0, n + 1] = 0.0          # <sep> predicts the wrong first word
    logits[1, ids.shape[1] - 2] = 0.0  # the last prediction is wrong
    logits[2, 3] = 0.0              # a head-initial prediction is wrong: not part of the check
    logits[2, ids.shape[1] - 1] = 0.0  # nor is what follows the last word
    assert translated(logits, ids, n).tolist() == [False, False, True]


def test_logit_difference_takes_each_pairs_own_tokens():
    logits = np.random.default_rng(2).normal(size=(3, 5, 4, VOCAB_SIZE))
    plus, minus = np.array([10, 20, 30]), np.array([11, 21, 31])
    found = logit_difference(logits, plus, minus)
    assert found.shape == (3, 5, 4) and found.dtype == np.float64
    for i in range(3):
        assert np.allclose(found[i], logits[i, :, :, plus[i]] - logits[i, :, :, minus[i]])
    assert np.allclose(logit_difference(logits[:, 0, 0], plus, minus), found[:, 0, 0])  # no cell axes


def test_token_ids_are_the_words_of_the_layout():
    pairs = sample_pairs("C5", "det", 5)
    ids = token_ids(pairs)
    for name, values in (("shared_verb", ids.shared), ("swapped_verb", ids.swapped), ("noun", ids.noun), ("adjective", ids.adjective),
                         ("relativizer", ids.relativizer)):
        assert VOCAB.decode(values.tolist()) == [getattr(pair.layout, name) for pair in pairs], name
    assert VOCAB.decode(ids.shared.tolist()) == [pair.words["vb"] for pair in pairs] and VOCAB.decode(ids.noun.tolist()) == [p.words["n4"] for p in pairs]


READS = {
    # (contrast, variant): the M2, M0 and relativizer positions of (adjective sentence, verb sentence), counted by hand in
    # pair 0, whose two sentences are in the comments (`|` is where M2 is read: the noun is the last word of the input).
    # <bos> is position 0, the head-initial words are 1 to n, <sep> is n + 1 and head-final word k is n + 2 + k.
    #
    # iguana who zany dog touches waits <sep> zany dog | touches ...          n = 6: dog is 9, <sep> is 7
    # iguana who kicks dog touches tiger <sep> dog | kicks who ...            n = 6: dog is 8, <sep> is 7, kicks is 9
    ("C1", "bare"): ((9, 8), (7, 7), (9, 9)),
    # this iguana who zany dog touches waits <sep> this zany dog | touches ...            n = 7: dog is 11, this is 9
    # this iguana who kicks dog touches this tiger <sep> this dog | kicks who ...         n = 8: dog is 11, this is 10, kicks is 12
    ("C1", "det"): ((11, 11), (9, 10), (11, 12)),
    # iguana who dog which zany tiger touches admires waits <sep> zany tiger | touches ...   n = 9: tiger is 12, <sep> is 10
    # iguana who dog which kicks tiger touches waits <sep> tiger | kicks which ...           n = 8: tiger is 10, <sep> is 9, kicks is 11
    ("C4", "bare"): ((12, 10), (10, 9), (12, 11)),
    # this iguana lifts the dog who this tiger which zany jaguar touches admires <sep> this iguana the this zany jaguar | touches ...
    #                                                                         n = 13: jaguar is 20, the second this is 18
    # this iguana lifts the dog who this tiger which kicks jaguar touches <sep> this iguana the this jaguar | kicks which ...
    #                                                                         n = 12: jaguar is 18, the second this is 17, kicks is 19
    ("C5", "det"): ((20, 18), (18, 17), (20, 19)),
    # this iguana who zany dog which pauses touches watches this tiger who waits <sep> this pauses which zany dog | touches ...
    #                                                                         n = 13: dog is 19, which is 17
    # this iguana who kicks dog which pauses touches this tiger who waits <sep> this pauses which dog | kicks who ...
    #                                                                         n = 12: dog is 17, which is 16, kicks is 18
    ("C2-trained", "det"): ((19, 17), (17, 16), (19, 18)),
}

PAIR_0 = {
    ("C1", "bare"): ("iguana who zany dog touches waits", "iguana who kicks dog touches tiger"),
    ("C1", "det"): ("this iguana who zany dog touches waits", "this iguana who kicks dog touches this tiger"),
    ("C4", "bare"): ("iguana who dog which zany tiger touches admires waits", "iguana who dog which kicks tiger touches waits"),
    ("C5", "det"): ("this iguana lifts the dog who this tiger which zany jaguar touches admires",
                    "this iguana lifts the dog who this tiger which kicks jaguar touches"),
    ("C2-trained", "det"): ("this iguana who zany dog which pauses touches watches this tiger who waits",
                            "this iguana who kicks dog which pauses touches this tiger who waits"),
}
"""The head-initial words of pair 0, from which the positions of ``READS`` were counted."""


@pytest.mark.parametrize("key", list(READS))
@pytest.mark.parametrize("direction", DIRECTIONS)
def test_reading_positions_are_the_hand_derived_ones(key, direction):
    """M2 is read where the relative clause's noun has just been written, in each sentence; the original is read in the
    patched runs and the counterfactual at its own position."""
    name, variant = key
    (m2_adjective, m2_verb), (m0_adjective, m0_verb), (rel_adjective, rel_verb) = READS[key]
    grid, at = blank_grid(name, variant, direction, n_pairs=2), sample_pairs(name, variant, 1)[0].layout
    assert (grid.pairs[0].adjective.strings()[0], grid.pairs[0].verb.strings()[0]) == PAIR_0[key]  # the sentences the counting was done on
    expected = (m2_adjective, m2_verb, m0_adjective, m0_verb, rel_adjective, rel_verb)
    assert (at.m2_adjective, at.m2_verb, at.m0_adjective, at.m0_verb, at.rel_adjective, at.rel_verb) == expected
    found = (grid.read, grid.read_counterfactual, grid.read_m0, grid.read_m0_counterfactual, grid.read_rel, grid.read_rel_counterfactual)
    if direction == VERB_INTO_ADJ:
        assert found == expected
        assert read_positions(grid.pairs, direction) == (m2_adjective, at.verb, m0_adjective, rel_adjective)
    else:
        assert found == (m2_verb, m2_adjective, m0_verb, m0_adjective, rel_verb, rel_adjective)
        assert read_positions(grid.pairs, direction) == (m2_verb, at.verb, m0_verb, rel_verb)
    assert READ_NAMES == ("m2", "m1", "m0", "rel")
    for pair in grid.pairs:  # at both M2 positions the last word of the input is the noun, and each sentence's own verb comes next
        original, counterfactual = pair.tokens(direction)
        assert original[grid.read] == counterfactual[grid.read_counterfactual] == pair.layout.noun
        assert {original[grid.read + 1], counterfactual[grid.read_counterfactual + 1]} == {pair.layout.shared_verb, pair.layout.swapped_verb}
        assert pair.adjective.head_final[grid.j] == pair.layout.shared_verb and pair.verb.head_final[grid.j - 1] == pair.layout.swapped_verb


@pytest.mark.parametrize("name", CONTRAST_NAMES)
@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("direction", DIRECTIONS)
def test_every_measurement_is_0_at_the_original_and_1_at_the_counterfactual_read_at_its_own_position(name, variant, direction):
    """M2 is 1 when the patched logits are the counterfactual's logits re-read at the counterfactual's own position, which
    differs from the original's (by one or two for M2 without determiners). So are M0 and the relativizer measurement."""
    for t, expected in ((0.0, 0.0), (1.0, 1.0), (0.25, 0.25)):
        grid = synthetic(name, variant, direction, t)
        assert grid.reported and grid.n_kept == 20
        for measurement in LD_MEASUREMENTS:
            values = getattr(grid, measurement)
            assert np.allclose(values, expected, atol=1e-6) and values.shape == (20, 5, grid.verb), measurement
            assert np.allclose(getattr(grid, f"{measurement}_mean"), expected, atol=1e-6) and np.allclose(getattr(grid, f"{measurement}_std"), 0, atol=1e-6)
        assert grid.m2_mean.shape == (5, grid.verb) == grid.m2_verdict.shape == grid.m0_mean.shape == grid.mrel_mean.shape
        assert set(grid.m2_verdict.ravel()) == {{0.0: "none", 1.0: "carries", 0.25: "partial"}[t]}
        assert not hasattr(grid, "m0_verdict") and not hasattr(grid, "mrel_verdict")  # only M2 and M1 have verdicts
        if t in (0.0, 1.0) and name in M1_CONTRASTS:
            assert np.allclose(grid.m1, expected, atol=1e-6) and set(grid.m1_verdict.ravel()) == {"none" if t == 0 else "carries"}


@pytest.mark.parametrize("direction", DIRECTIONS)
def test_m2_is_not_1_when_the_counterfactual_is_read_at_the_originals_position(direction):
    """In C1 without determiners the two sentences have one length and the M2 positions still differ by one. At the
    original's position the counterfactual predicts another word (the relativizer or the noun), so neither verb has
    a logit there and M2 stops half-way."""
    grid = synthetic("C1", "bare", direction, 1.0, counterfactual_at_its_own=False)
    assert abs(grid.read - grid.read_counterfactual) == 1 and np.allclose(grid.m2, 0.5, atol=1e-6)
    assert np.allclose(synthetic("C1", "bare", direction, 1.0).m2, 1.0, atol=1e-6)


@pytest.mark.parametrize("direction", DIRECTIONS)
def test_ld_sign_raw_difference_and_roles(direction):
    """LD = logit(swapped verb) - logit(shared verb) in both directions; the raw difference is in the original's favour;
    the top prediction is the original's gold word before the patch and the counterfactual's after a full patch."""
    before, after = synthetic("C4", "det", direction, 0.0), synthetic("C4", "det", direction, 1.0)
    forward = direction == VERB_INTO_ADJ
    # one-hot logits of scale 10: the due word has 10, the other 0; the shared verb is due in the adjective sentence
    assert np.allclose(before.ld_original, -10 if forward else 10) and np.allclose(before.ld_counterfactual, 10 if forward else -10)
    assert np.allclose(before.raw_before, 10) and np.allclose(before.raw_after, 10) and np.allclose(after.raw_after, -10)
    assert before.raw_before_mean_std == (10.0, 0.0) and np.allclose(after.raw_after_mean, -10) and np.allclose(after.raw_after_std, 0)
    assert np.allclose(after.ld, after.ld_counterfactual[:, None, None])
    assert (before.role_before == 0).all() and (before.role_after == 0).all() and (after.role_after == 1).all()
    assert before.role_rates.shape == (len(ROLES), 5, before.verb) and np.allclose(before.role_rates.sum(0), 1)
    assert np.allclose(before.flip_rate, 0) and np.allclose(after.flip_rate, 1) and before.role_rates_before.tolist() == [1, 0, 0]
    assert (before.read, before.read_counterfactual) == ((16, 14) if forward else (14, 16))
    # the top prediction itself: the original's gold word unpatched, the counterfactual's after the full patch
    gold = ("shared_verb", "swapped_verb") if forward else ("swapped_verb", "shared_verb")
    assert VOCAB.decode(before.top_before.tolist()) == [getattr(pair.layout, gold[0]) for pair in before.pairs]
    assert VOCAB.decode(after.top_after[:, 2, 3].tolist()) == [getattr(pair.layout, gold[1]) for pair in after.pairs]
    assert before.top_after.shape == (20, 5, before.verb) and (before.top_after == before.top_before[:, None, None]).all()
    assert (after.tag_after == -1).all() and np.allclose(after.tag_rates, 0) and after.tag_rates.shape == (len(OTHER_TAGS), 5, after.verb)


def test_top_prediction_roles_and_other_words_are_told_apart():
    pairs = sample_pairs("C1", n_pairs=4)
    at, reads = pairs[0].layout, read_positions(pairs, VERB_INTO_ADJ)
    original, counterfactual = one_hot(encode([p.adjective for p in pairs])), one_hot(encode([p.verb for p in pairs]))
    logits = np.zeros((4, 5, at.verb, len(reads), VOCAB_SIZE), np.float32)
    ids = token_ids(pairs)
    tops = [ids.shared[0], ids.swapped[1], ids.relativizer[2], VOCAB.id("<sep>")]  # pair i's top prediction at the M2 position
    for i, top in enumerate(tops):
        logits[i, :, :, READ_NAMES.index("m2"), top] = 5.0
    grid = score(pairs, VERB_INTO_ADJ, PatchedRuns(SITES, tuple(range(1, at.verb + 1)), reads, original, counterfactual, logits), min_kept=1)
    assert ROLES == ("original", "counterfactual", "other") and grid.role_after[:, 0, 0].tolist() == [0, 1, 2, 2]
    assert grid.top_after[:, 3, 1].tolist() == [int(top) for top in tops]
    assert np.allclose(grid.role_rates[:, 2, 3], [0.25, 0.25, 0.5]) and np.allclose(grid.flip_rate, 0.25)
    # what the two other words are in their pairs: the relativizer of pair 2, and <sep>, a word of the original without a role
    assert grid.tag_after[:, 0, 0].tolist() == [-1, -1, OTHER_TAGS.index("relativizer"), OTHER_TAGS.index("no_role")]
    assert np.allclose(grid.tag_rates[:, 4, 4], [0.25, 0, 0, 0, 0, 0.25]) and np.allclose(grid.tag_rates.sum(0), grid.role_rates[2])
    assert grid.other_words[1][2] == [("<sep>", 0.25, "no_role"), (pairs[2].layout.relativizer, 0.25, "relativizer")]
    assert len(grid.other_words) == 5 and len(grid.other_words[0]) == at.verb
    # in adj_into_verb the roles of the two verbs are exchanged
    reverse = score(pairs, ADJ_INTO_VERB, PatchedRuns(SITES, tuple(range(1, at.verb + 1)), read_positions(pairs, ADJ_INTO_VERB), counterfactual, original,
                                                     logits), min_kept=1)
    assert reverse.role_after[:, 0, 0].tolist() == [1, 0, 2, 2]


def test_other_tags_take_the_first_tag_that_applies():
    """Pair 0 of C3: ``iguana who lifts dog which zany tiger touches waits`` against ``... kicks tiger touches jaguar``."""
    pairs = sample_pairs("C3", n_pairs=3)
    pair = pairs[0]
    assert pair.adjective.strings()[0] == "iguana who lifts dog which zany tiger touches waits" and pair.layout.noun == "tiger"
    assert pair.verb.strings()[0] == "iguana who lifts dog which kicks tiger touches jaguar" and pair.layout.relativizer == "which"

    def tags(direction: str, words: tuple[str, ...]) -> list[str]:
        found = other_tags(pairs, direction)
        assert found.shape == (3, VOCAB_SIZE)
        return [OTHER_TAGS[found[0, VOCAB.id(word)]] for word in words]

    words = ("which", "who", "tiger", "dog", "zany", "lifts", "waits", "jaguar", "pauses", "<sep>", "<pad>")
    # both relativizers of the original are relativizers: `which` is the one of the relativizer measurement, `who` the outer clause's
    assert tags(VERB_INTO_ADJ, words) == ["relativizer", "relativizer", "noun", "no_role", "adjective", "other_verb", "other_verb", "absent", "absent",
                                        "no_role", "absent"]
    # the verb sentence has neither the adjective nor the adjective sentence's matrix verb, and it has the matrix object
    assert tags(ADJ_INTO_VERB, words) == ["relativizer", "relativizer", "noun", "no_role", "adjective", "other_verb", "absent", "no_role", "absent",
                                        "no_role", "absent"]
    # a relativizer the original does not have is a word absent from the original: pair 0 of C1 has `who` only
    single = sample_pairs("C1", n_pairs=1)
    assert "which" not in single[0].tokens(VERB_INTO_ADJ)[0] and "which" not in single[0].tokens(ADJ_INTO_VERB)[0]
    for direction in DIRECTIONS:
        found = other_tags(single, direction)[0]
        assert [OTHER_TAGS[found[VOCAB.id(word)]] for word in ("who", "which")] == ["relativizer", "absent"], direction


def test_other_words_are_named_from_5_percent_of_the_kept_pairs_and_at_most_three():
    """40 pairs whose patched top prediction at the M2 position is: a word absent from the original for 1 pair in one
    cell (2.5%, not named) and for 2 pairs in another (5%, named); and four different words in a third cell (three named)."""
    pairs = sample_pairs("C1", n_pairs=40)
    at, reads = pairs[0].layout, read_positions(pairs, VERB_INTO_ADJ)
    original, counterfactual = one_hot(encode([p.adjective for p in pairs])), one_hot(encode([p.verb for p in pairs]))
    logits = np.broadcast_to(original[:, None, None, list(reads)], (40, 5, at.verb, len(reads), VOCAB_SIZE)).copy()
    m2, absent = READ_NAMES.index("m2"), VOCAB.id("<pad>")
    logits[0, 0, 0, m2, absent] = 50.0                      # cell (0, 0): one pair
    logits[:2, 1, 0, m2, absent] = 50.0                     # cell (1, 0): two pairs
    for i, word in enumerate(["who"] * 4 + ["<sep>"] * 3 + ["<bos>"] * 3 + ["<pad>"] * 2):  # cell (2, 0): 4 + 3 + 3 + 2 pairs
        logits[i, 2, 0, m2, VOCAB.id(word)] = 50.0
    grid = score(pairs, VERB_INTO_ADJ, PatchedRuns(SITES, tuple(range(1, at.verb + 1)), reads, original, counterfactual, logits))
    assert grid.reported and np.allclose(grid.role_rates[2, :3, 0], [0.025, 0.05, 0.3])
    assert grid.other_words[0][0] == [] and grid.other_words[1][0] == [("<pad>", 0.05, "absent")]
    named = grid.other_words[2][0]
    assert [word for word, _, _ in named] == ["who", "<bos>", "<sep>"] and [share for _, share, _ in named] == [0.1, 0.075, 0.075]
    # a word's tag is the one it has in most of its pairs: `who` is the relativizer of pair 0 and absent from pairs 1 to 3
    assert [pair.layout.relativizer for pair in pairs[:4]] == ["who", "which", "which", "which"]
    assert named[1][2] == named[2][2] == "no_role" and named[0][2] == "absent"
    # the rates by tag count each pair with its own tag: in the third cell 2 pairs with `<pad>` and 3 with a `who` they do not have
    assert grid.other_words[3][0] == [] and np.allclose(grid.tag_rates[OTHER_TAGS.index("absent"), :3, 0], [0.025, 0.05, 0.125])
    assert np.allclose(grid.tag_rates[OTHER_TAGS.index("relativizer"), :3, 0], [0, 0, 0.025])


def test_m0_and_the_relativizer_measurement_have_their_own_tokens_and_positions():
    forward, reverse = synthetic("C2", "bare", VERB_INTO_ADJ, 1.0), synthetic("C2", "bare", ADJ_INTO_VERB, 0.0)
    at = forward.pairs[0].layout
    assert (forward.read_m0, forward.read_m0_counterfactual, forward.read_rel, forward.read_rel_counterfactual) == (
        at.m0_adjective, at.m0_verb, at.rel_adjective, at.rel_verb) == (reverse.read_m0_counterfactual, reverse.read_m0, reverse.read_rel_counterfactual,
                                                                        reverse.read_rel)
    # one-hot logits of scale 10. M0 = logit(noun) - logit(adjective): the adjective is due in the adjective sentence, the noun in the verb sentence
    assert np.allclose(forward.ld0_original, -10) and np.allclose(forward.ld0_counterfactual, 10) and np.allclose(forward.ld0, 10)
    assert np.allclose(reverse.ld0_original, 10) and np.allclose(reverse.ld0_counterfactual, -10) and np.allclose(reverse.ld0, 10)
    # the relativizer measurement = logit(relativizer) - logit(shared verb): the shared verb is due in the adjective sentence
    assert np.allclose(forward.ldrel_original, -10) and np.allclose(forward.ldrel_counterfactual, 10) and np.allclose(forward.ldrel, 10)
    assert np.allclose(reverse.ldrel_original, 10) and np.allclose(reverse.ldrel, 10) and np.allclose(reverse.mrel, 0)
    for pair in forward.pairs:  # the word each position predicts
        adjective, verb = pair.tokens(VERB_INTO_ADJ)
        assert (adjective[at.m0_adjective + 1], verb[at.m0_verb + 1]) == (pair.layout.adjective, pair.layout.noun)
        assert (adjective[at.rel_adjective + 1], verb[at.rel_verb + 1]) == (pair.layout.shared_verb, pair.layout.relativizer)
    assert not hasattr(forward, "second_after") and not hasattr(forward, "read_second")  # the second number of the first design is gone


@pytest.mark.parametrize("direction", DIRECTIONS)
def test_every_value_is_of_the_pairs_own_tokens_and_normalized_by_the_pairs_own_unpatched_values(direction):
    """Dense random logits, so that a value taken with another pair's tokens, or normalized by another pair's unpatched
    values, is another number. Everything is written out here pair by pair, with the positions counted from the
    sentences: n + 1 + j and n + j for M2, n + j - 1 for M0, n + 1 + j for the relativizer measurement."""
    pairs = sample_pairs("C4", "det", 6)
    at, reads = pairs[0].layout, read_positions(pairs, direction)
    forward = direction == VERB_INTO_ADJ
    rng = np.random.default_rng(11)
    lengths = [2 * len(pairs[0].original(direction).head_initial) + 2, 2 * len(pairs[0].counterfactual(direction).head_initial) + 2]
    original, counterfactual = (rng.normal(size=(6, length, VOCAB_SIZE)).astype(np.float32) * 3 for length in lengths)
    logits = rng.normal(size=(6, 5, at.verb, len(reads), VOCAB_SIZE)).astype(np.float32) * 3
    grid = score(pairs, direction, PatchedRuns(SITES, tuple(range(1, at.verb + 1)), reads, original, counterfactual, logits))
    assert not grid.keep.any() and not np.isnan(grid.m2).any()  # random logits translate nothing; the per-pair values are still there
    for i, pair in enumerate(pairs):
        shared, swapped, noun, adjective, relativizer = (VOCAB.id(word) for word in (
            pair.words["vb"], pair.words["vx"], pair.words["n3"], pair.words["adj"], pair.adjective.head_final[pair.adjective.head_final.index(pair.words["vb"]) + 1]))
        n_adjective, n_verb = len(pair.adjective.head_initial), len(pair.verb.head_initial)
        j = pair.adjective.head_final.index(pair.words["vb"])
        positions = {"m2": (n_adjective + 1 + j, n_verb + j), "m0": (n_adjective + j - 1, n_verb + j - 1), "mrel": (n_adjective + 1 + j, n_verb + 1 + j)}
        tokens = {"m2": (swapped, shared), "m0": (noun, adjective), "mrel": (relativizer, shared)}
        fields = {"m2": ("ld", 0), "m0": ("ld0", 2), "mrel": ("ldrel", 3)}  # the field of the patched LD and the index of its reading position
        for name in LD_MEASUREMENTS:
            (plus, minus), (field, read) = tokens[name], fields[name]
            at_original, at_counterfactual = positions[name] if forward else positions[name][::-1]
            ld_original = float(original[i, at_original, plus]) - float(original[i, at_original, minus])
            ld_counterfactual = float(counterfactual[i, at_counterfactual, plus]) - float(counterfactual[i, at_counterfactual, minus])
            ld = logits[i, :, :, read, plus].astype(np.float64) - logits[i, :, :, read, minus]
            assert getattr(grid, f"{field}_original")[i] == pytest.approx(ld_original, abs=1e-5), (name, i)
            assert getattr(grid, f"{field}_counterfactual")[i] == pytest.approx(ld_counterfactual, abs=1e-5), (name, i)
            assert np.allclose(getattr(grid, field)[i], ld, atol=1e-5), (name, i)
            assert np.allclose(getattr(grid, name)[i], (ld - ld_original) / (ld_counterfactual - ld_original), rtol=1e-5, atol=1e-6), (name, i)
            if name == "m2":  # the raw difference is in the original's favour: the shared verb is the adjective sentence's gold word
                sign = -1 if forward else 1
                assert grid.raw_before[i] == pytest.approx(sign * ld_original, abs=1e-5) and np.allclose(grid.raw_after[i], sign * ld, atol=1e-5)
                assert grid.top_before[i] == original[i, at_original].argmax() and (grid.top_after[i] == logits[i, :, :, 0].argmax(-1)).all()


def test_other_words_are_those_of_the_kept_pairs():
    """Three pairs that are not kept predict ``<pad>`` in a cell and two kept pairs predict ``<sep>``: only the second
    is named, with its share of the 17 kept pairs."""
    pairs = sample_pairs("C1", n_pairs=20)
    at, reads = pairs[0].layout, read_positions(pairs, VERB_INTO_ADJ)
    original, counterfactual = one_hot(encode([p.adjective for p in pairs])), one_hot(encode([p.verb for p in pairs]))
    counterfactual[:3, -2] = 0.0  # pairs 0 to 2: the counterfactual is mistranslated at its last word
    logits = np.broadcast_to(original[:, None, None, list(reads)], (20, 5, at.verb, len(reads), VOCAB_SIZE)).copy()
    m2 = READ_NAMES.index("m2")
    logits[:3, 1, 4, m2, VOCAB.id("<pad>")] = 50.0
    logits[3:5, 1, 4, m2, VOCAB.id("<sep>")] = 50.0
    grid = score(pairs, VERB_INTO_ADJ, PatchedRuns(SITES, tuple(range(1, at.verb + 1)), reads, original, counterfactual, logits))
    assert grid.keep.tolist() == [False] * 3 + [True] * 17 and (grid.role_after[:5, 1, 4] == 2).all()
    assert grid.other_words[1][4] == [("<sep>", 2 / 17, "no_role")]
    assert grid.role_rates[2, 1, 4] == pytest.approx(2 / 17) and grid.tag_rates[OTHER_TAGS.index("absent"), 1, 4] == 0
    assert sum(len(cell) for row in grid.other_words for cell in row) == 1


@pytest.mark.parametrize("name", CONTRAST_NAMES)
def test_m1_where_the_readme_defines_it(name):
    grid = synthetic(name, "bare", VERB_INTO_ADJ, 1.0)
    assert grid.m1_reported == (name in M1_CONTRASTS) == (name not in ("C4", "C5"))
    if grid.m1_reported:
        # after the shared verb a verb follows in the adjective sentence and a noun in the verb sentence
        assert (grid.d_original > 0).all() and (grid.d_counterfactual < 0).all() and np.allclose(grid.m1_mean, 1)
    else:
        assert np.isnan(grid.m1).all() and np.isnan(grid.d_original).all() and np.isnan(grid.m1_mean).all() and np.isnan(grid.m1_std).all()
        assert set(grid.m1_verdict.ravel()) == {"not reported"} and grid.reported and set(grid.m2_verdict.ravel()) == {"carries"}


def test_statistics_are_over_the_kept_pairs_only():
    pairs = sample_pairs("C1", n_pairs=20)
    at, reads = pairs[0].layout, read_positions(pairs, VERB_INTO_ADJ)
    ids_original, ids_counterfactual = encode([p.adjective for p in pairs]), encode([p.verb for p in pairs])
    original, counterfactual = one_hot(ids_original), one_hot(ids_counterfactual)
    original[[0, 1], at.n_adjective + 1] = 0.0   # pairs 0 and 1: the original is mistranslated at <sep>
    counterfactual[[1, 2], -2] = 0.0             # pairs 1 and 2: the counterfactual is mistranslated at its last word
    rng = np.random.default_rng(1)
    logits = rng.normal(size=(20, 5, at.verb, len(reads), VOCAB_SIZE)).astype(np.float32)
    grid = score(pairs, VERB_INTO_ADJ, PatchedRuns(SITES, tuple(range(1, at.verb + 1)), reads, original, counterfactual, logits))
    assert grid.translated_original.tolist() == [False, False] + [True] * 18
    assert grid.translated_counterfactual.tolist() == [True, False, False] + [True] * 17
    assert grid.keep.tolist() == [False] * 3 + [True] * 17 and (grid.n_kept, grid.n_pairs, grid.reported) == (17, 20, True)
    assert grid.kept_text == "17 of 20 pairs translated"
    assert np.allclose(grid.m2_mean, grid.m2[3:].mean(0)) and np.allclose(grid.m2_std, grid.m2[3:].std(0, ddof=0))
    assert np.allclose(grid.m1_mean, grid.m1[3:].mean(0)) and np.allclose(grid.raw_after_std, grid.raw_after[3:].std(0))
    assert np.allclose(grid.m0_mean, grid.m0[3:].mean(0)) and np.allclose(grid.m0_std, grid.m0[3:].std(0, ddof=0))
    assert np.allclose(grid.mrel_mean, grid.mrel[3:].mean(0)) and np.allclose(grid.mrel_std, grid.mrel[3:].std(0, ddof=0))
    assert np.allclose(grid.role_rates[2], (grid.role_after[3:] == 2).mean(0))
    assert np.allclose(grid.tag_rates.sum(0), grid.role_rates[2]) and np.allclose(grid.tag_rates[4], (grid.tag_after[3:] == 4).mean(0))
    shares = [sum(share for _, share, _ in cell) for row in grid.other_words for cell in row]
    assert max(shares) <= 1 and all(round(share * 17, 6) == round(share * 17) for share in shares)  # shares of the 17 kept pairs
    assert not np.isnan(grid.m2).any()  # the per-pair arrays hold every pair, kept or not


def test_a_grid_with_fewer_than_16_kept_pairs_is_not_reported_and_nothing_is_raised():
    grid = synthetic("C1", "bare", ADJ_INTO_VERB, 0.5, n_pairs=20, wrong=(0, 1, 2, 3, 4))
    assert grid.n_kept == 15 and not grid.reported and grid.kept_text == "15 of 20 pairs translated" and grid.min_kept == 16
    for statistic in (grid.m2_mean, grid.m2_std, grid.m1_mean, grid.m1_std, grid.m0_mean, grid.m0_std, grid.mrel_mean, grid.mrel_std,
                      grid.raw_after_mean, grid.raw_after_std, grid.role_rates, grid.flip_rate, grid.role_rates_before, grid.tag_rates):
        assert np.isnan(statistic).all()
    assert np.isnan(grid.raw_before_mean_std).all() and all(cell == [] for row in grid.other_words for cell in row)
    assert set(grid.m2_verdict.ravel()) == set(grid.m1_verdict.ravel()) == {"not reported"}
    assert grid.m2_mean.shape == (5, 5) and np.allclose(grid.m2[5:], 0.5)  # the shapes and the per-pair values are still there
    one_more = synthetic("C1", "bare", ADJ_INTO_VERB, 0.5, n_pairs=20, wrong=(0, 1, 2, 3))
    assert one_more.n_kept == 16 and one_more.reported and np.allclose(one_more.m2_mean, 0.5)
    assert synthetic("C1", "bare", ADJ_INTO_VERB, 0.5, n_pairs=20, wrong=(0, 1, 2, 3, 4), min_kept=15).reported


def test_blank_grid_and_arrays():
    grid = blank_grid("C3-trained", "det", ADJ_INTO_VERB, offset=50)
    assert (grid.contrast, grid.variant, grid.direction, grid.offset) == ("C3-trained", "det", ADJ_INTO_VERB, 50)
    assert (grid.n_kept, grid.n_pairs, grid.reported, grid.kept_text) == (0, 64, False, "0 of 64 pairs translated")
    assert grid.row_labels == SITE_LABELS and grid.sites == SITES and grid.positions == tuple(range(1, grid.verb + 1)) == tuple(range(1, 11))
    assert grid.cell("Layer 3", grid.verb) == (4, 9) and grid.cell("Embedding", 1) == (0, 0)
    assert len(grid.tokens_original) == 64 and grid.tokens_original[0][grid.read + 1] == grid.pairs[0].layout.swapped_verb
    assert grid.tokens_counterfactual[0][grid.read_counterfactual + 1] == grid.pairs[0].layout.shared_verb
    assert grid.tokens_original[0][grid.read] == grid.tokens_counterfactual[0][grid.read_counterfactual] == grid.pairs[0].layout.noun
    arrays = grid.arrays()
    assert arrays["positions"].tolist() == list(grid.positions) and arrays["m2"].shape == (64, 5, 10) and arrays["m2_mean"].shape == (5, 10)
    assert arrays["role_rates"].shape == (3, 5, 10) and arrays["keep"].dtype == bool and all(isinstance(a, np.ndarray) for a in arrays.values())
    assert arrays["tag_rates"].shape == (6, 5, 10) and arrays["top_after"].shape == arrays["tag_after"].shape == (64, 5, 10)
    assert arrays["m0"].shape == arrays["mrel"].shape == (64, 5, 10) and arrays["m0_mean"].shape == arrays["mrel_std"].shape == (5, 10)
    assert not [name for name in arrays if "second" in name]
    import io

    np.savez(io.BytesIO(), **arrays)  # every array is a plain numeric array


def test_score_rejects_runs_of_another_layout():
    pairs = sample_pairs("C1", n_pairs=2)
    runs = PatchedRuns(SITES, (1, 2, 3), read_positions(pairs, VERB_INTO_ADJ), np.zeros((2, 14, VOCAB_SIZE)), np.zeros((2, 14, VOCAB_SIZE)),
                       np.zeros((2, 5, 3, 4, VOCAB_SIZE)))
    with pytest.raises(AssertionError):
        score(pairs, VERB_INTO_ADJ, runs)  # the positions must be 1 .. shared verb
    with pytest.raises(AssertionError):
        score(pairs, "det_to_adj", runs)


def test_patch_pairs_asks_for_every_site_at_positions_1_to_the_shared_verb(monkeypatch):
    """``patch_pairs`` hands ``patch_runs`` the originals and counterfactuals of the direction, positions 1 to the shared
    verb (not from the swapped word on), the reading positions of the direction and the offset."""
    asked = []

    def fake(bridge, ids_original, ids_counterfactual, positions, read_positions, offset=0):
        asked.append((bridge, ids_original, ids_counterfactual, positions, read_positions, offset))
        return "the runs"

    monkeypatch.setattr(closuregrid, "patch_runs", fake)
    for name, variant, direction, offset in (("C1", "bare", VERB_INTO_ADJ, 0), ("C3", "det", ADJ_INTO_VERB, 50), ("C5", "det", VERB_INTO_ADJ, 99)):
        pairs = sample_pairs(name, variant, 3)
        at = pairs[0].layout
        assert patch_pairs("the model", pairs, direction, offset) == "the runs"
        bridge, ids_original, ids_counterfactual, positions, reads, used_offset = asked.pop()
        assert bridge == "the model" and used_offset == offset and not asked
        assert tuple(positions) == tuple(range(1, at.verb + 1)) and positions[0] == 1 < at.swap
        assert tuple(reads) == read_positions(pairs, direction) == ((at.m2_adjective, at.verb, at.m0_adjective, at.rel_adjective)
                                                                    if direction == VERB_INTO_ADJ else (at.m2_verb, at.verb, at.m0_verb, at.rel_verb))
        adjective, verb = encode([p.adjective for p in pairs]), encode([p.verb for p in pairs])
        expected = (adjective, verb) if direction == VERB_INTO_ADJ else (verb, adjective)
        assert np.array_equal(ids_original, expected[0]) and np.array_equal(ids_counterfactual, expected[1])


# ---------------------------------------------------------------------------------------------------------------------
# the patch itself, on a random model: no checkpoint
# ---------------------------------------------------------------------------------------------------------------------

TINY_POSITIONS = (1, 2, 3, 4, 5)
"""Patched positions of the tests on the random model."""

TINY_READS = (3, 5, 8)
"""Positions of the original whose patched logits are kept: before, at and after the last patched position."""


def tiny_ids() -> tuple[np.ndarray, np.ndarray]:
    """Four originals of 10 tokens and four counterfactuals of 12 tokens, random words of the vocabulary: no token of an
    original equals the counterfactual's token at the same position, and no two counterfactuals share one."""
    rng = np.random.default_rng(5)
    draw = rng.permutation(np.arange(4, VOCAB_SIZE))[:4 * 22]
    return draw[:40].reshape(4, 10), draw[40:].reshape(4, 12)


def block_patched_logits(model, ids_original: np.ndarray, ids_counterfactual: np.ndarray, layer: int, position: int, offset: int) -> np.ndarray:
    """Reference for the site after ``layer``: the plain model with a forward hook on ``transformer.h[layer]`` that
    writes the counterfactual run's output of that block at ``position`` into the original run. Nothing of
    ``residualpatching.patch`` or of the bridge is used."""
    block, kept = model.transformer.h[layer], {}

    def stream(output):
        return output[0] if isinstance(output, tuple) else output

    def keep(module, args, output):
        kept["stream"] = stream(output)[:, position].clone()

    def overwrite(module, args, output):
        hidden = stream(output).clone()
        hidden[:, position] = kept["stream"]
        return (hidden, *output[1:]) if isinstance(output, tuple) else hidden

    for hook, ids in ((keep, ids_counterfactual), (overwrite, ids_original)):
        handle = block.register_forward_hook(hook)
        try:
            logits = hf_logits(model, torch.tensor(ids), offset)
        finally:
            handle.remove()
    return logits.numpy()


@pytest.fixture(scope="module", params=[0, 50])
def tiny_runs(request, tiny_bridge) -> tuple[int, PatchedRuns]:
    """``patch_runs`` on the random model at one offset, with the two batches of :func:`tiny_ids`."""
    original, counterfactual = tiny_ids()
    return request.param, patch_runs(tiny_bridge, original, counterfactual, TINY_POSITIONS, TINY_READS, request.param)


def test_tiny_runs_have_the_unpatched_logits_of_both_batches(tiny_runs, tiny_hf):
    offset, runs = tiny_runs
    original, counterfactual = tiny_ids()
    assert runs.sites == residual_sites(2) and runs.positions == TINY_POSITIONS and runs.read_positions == TINY_READS
    assert runs.logits.shape == (4, 3, 5, 3, VOCAB_SIZE) and runs.original_logits.shape == (4, 10, VOCAB_SIZE)
    assert runs.counterfactual_logits.shape == (4, 12, VOCAB_SIZE)  # the two batches differ in length
    assert np.allclose(runs.original_logits, hf_logits(tiny_hf, torch.tensor(original), offset).numpy(), atol=1e-4)
    assert np.allclose(runs.counterfactual_logits, hf_logits(tiny_hf, torch.tensor(counterfactual), offset).numpy(), atol=1e-4)
    other = hf_logits(tiny_hf, torch.tensor(original), 50 - offset).numpy()
    assert np.abs(runs.original_logits - other).max() > 1e-2  # the offset reaches the model


def test_tiny_embedding_patch_is_the_original_with_one_token_replaced(tiny_runs, tiny_hf):
    """Site 0, position q: the original sequence with the counterfactual's token at q, at the same offset."""
    offset, runs = tiny_runs
    original, counterfactual = tiny_ids()
    for p, position in enumerate(TINY_POSITIONS):
        replaced = original.copy()
        replaced[:, position] = counterfactual[:, position]
        expected = hf_logits(tiny_hf, torch.tensor(replaced), offset).numpy()[:, list(TINY_READS)]
        assert np.allclose(runs.logits[:, 0, p], expected, atol=1e-4), position
        changed = [r for r, read in enumerate(TINY_READS) if read >= position]
        assert np.abs(runs.logits[:, 0, p][:, changed] - runs.original_logits[:, list(TINY_READS)][:, changed]).max() > 1e-2, position


@pytest.mark.parametrize("layer", [0, 1])
def test_tiny_block_output_patch_is_a_forward_hook_on_the_plain_model(tiny_runs, tiny_hf, layer):
    """Sites 1 and 2 (the output of layer 0, a middle site, and of the last layer), every position, against hooks
    written in this file."""
    offset, runs = tiny_runs
    original, counterfactual = tiny_ids()
    for p, position in enumerate(TINY_POSITIONS):
        expected = block_patched_logits(tiny_hf, original, counterfactual, layer, position, offset)[:, list(TINY_READS)]
        assert np.allclose(runs.logits[:, layer + 1, p], expected, atol=1e-4), (layer, position)
    # another position and the other block are something else: the cell is this site and this position (3 and 5 are both read)
    assert TINY_POSITIONS[2] == 3 and TINY_POSITIONS[4] == 5 and {3, 5} < set(TINY_READS)
    other_position = block_patched_logits(tiny_hf, original, counterfactual, layer, 5, offset)[:, list(TINY_READS)]
    other_block = block_patched_logits(tiny_hf, original, counterfactual, 1 - layer, 3, offset)[:, list(TINY_READS)]
    assert np.abs(runs.logits[:, layer + 1, 2] - other_position).max() > 1e-2 and np.abs(runs.logits[:, layer + 1, 2] - other_block).max() > 1e-2


def test_tiny_last_site_patch_gives_the_counterfactual_logits_at_that_position_only(tiny_runs):
    """After the last layer nothing reads another position: the logits at the patched position are the counterfactual's
    at that position, and every other position keeps the original's."""
    offset, runs = tiny_runs
    for p, position in enumerate(TINY_POSITIONS):
        for r, read in enumerate(TINY_READS):
            expected = runs.counterfactual_logits[:, position] if read == position else runs.original_logits[:, read]
            assert np.allclose(runs.logits[:, -1, p, r], expected, atol=1e-4), (position, read)
    assert np.abs(runs.counterfactual_logits[:, 3] - runs.original_logits[:, 3]).max() > 1e-2  # so the test can tell them apart


def test_tiny_patch_is_from_the_counterfactual_of_the_same_pair(tiny_runs, tiny_bridge, tiny_hf):
    """Pair i is patched from counterfactual i: with the counterfactuals in another order every cell follows them."""
    offset, runs = tiny_runs
    original, counterfactual = tiny_ids()
    order = [1, 2, 3, 0]
    moved = patch_runs(tiny_bridge, original, counterfactual[order], TINY_POSITIONS, TINY_READS, offset)
    assert np.allclose(moved.original_logits, runs.original_logits, atol=1e-5)
    assert np.allclose(moved.counterfactual_logits, runs.counterfactual_logits[order], atol=1e-4)
    for site in range(3):
        assert np.abs(moved.logits[:, site] - runs.logits[:, site]).max() > 1e-2, site
    expected = block_patched_logits(tiny_hf, original, counterfactual[order], 0, TINY_POSITIONS[2], offset)[:, list(TINY_READS)]
    assert np.allclose(moved.logits[:, 1, 2], expected, atol=1e-4)


def test_tiny_positions_before_the_patch_are_unchanged_and_bad_positions_are_refused(tiny_runs, tiny_bridge):
    offset, runs = tiny_runs
    original, counterfactual = tiny_ids()
    for p, position in enumerate(TINY_POSITIONS):
        earlier = [r for r, read in enumerate(TINY_READS) if read < position]
        assert np.allclose(runs.logits[:, :, p][:, :, earlier], runs.original_logits[:, None, list(TINY_READS)][:, :, earlier], atol=1e-4)
    with pytest.raises(AssertionError):
        patch_runs(tiny_bridge, counterfactual, original, (10,), (11,), offset)  # position 10 does not exist in the shorter run
    with pytest.raises(AssertionError):
        patch_runs(tiny_bridge, original, counterfactual, (1,), (10,), offset)  # nor does reading position 10 in the original


# ---------------------------------------------------------------------------------------------------------------------
# on the paper's model
# ---------------------------------------------------------------------------------------------------------------------

def plain_logits(model, sentences, offset: int) -> np.ndarray:
    return hf_logits(model, torch.tensor(encode(sentences)), offset).numpy()


@pytest.mark.checkpoint
def test_small_grids_keep_every_pair(small_grids):
    assert set(small_grids) == set(SMALL_GRIDS)
    for (name, variant, direction, offset), grid in small_grids.items():
        assert (grid.contrast, grid.variant, grid.direction, grid.offset) == (name, variant, direction, offset)
        assert grid.n_kept == grid.n_pairs == N_SMALL and grid.reported, (name, variant, direction, offset)
        assert grid.m2.shape == (N_SMALL, 5, grid.verb) and np.isfinite(grid.m2).all()
        assert (grid.role_before == 0).all() and (grid.raw_before > 0).all()


@pytest.mark.checkpoint
def test_every_cell_before_the_swapped_word_is_0(small_grids):
    """Both runs are identical before the swapped word, so the patch changes nothing there."""
    for key, grid in small_grids.items():
        before = slice(0, grid.swap - 1)
        assert grid.swap > 1
        assert np.abs(grid.m2[:, :, before]).max() < 1e-4, key
        assert np.abs(grid.raw_after[:, :, before] - grid.raw_before[:, None, None]).max() < 1e-3, key
        assert (grid.role_after[:, :, before] == 0).all(), key
        assert set(grid.m2_verdict[:, before].ravel()) == {"none"}, key
        assert np.abs(grid.m0[:, :, before]).max() < 1e-4 and np.abs(grid.mrel[:, :, before]).max() < 1e-4, key
        assert (grid.top_after[:, :, before] == grid.top_before[:, None, None]).all() and (grid.tag_after[:, :, before] == -1).all(), key
        if grid.m1_reported:
            assert np.abs(grid.m1[:, :, before]).max() < 1e-4, key


@pytest.mark.checkpoint
def test_m1_at_the_shared_verb_after_layer_3_is_1(small_grids):
    """The logits at the shared verb are then the counterfactual's."""
    reported = [grid for grid in small_grids.values() if grid.m1_reported]
    assert len(reported) == 3
    for grid in reported:
        s, p = grid.cell("Layer 3", grid.verb)
        assert np.abs(grid.m1[:, s, p] - 1).max() < 1e-4 and abs(grid.m1_mean[s, p] - 1) < 1e-4 and grid.m1_verdict[s, p] == "carries"
        # and at the swapped word's embedding the whole head-initial prefix is the counterfactual's
        s, p = grid.cell("Embedding", grid.swap)
        assert np.abs(grid.m1[:, s, p] - 1).max() < 1e-4
    c5 = small_grids["C5", "bare", VERB_INTO_ADJ, 0]
    assert not c5.m1_reported and np.isnan(c5.m1_mean).all()


@pytest.mark.checkpoint
def test_m2_after_layer_3_is_0_everywhere(small_grids):
    """A patch of the last layer's output at a head-initial position changes only that position's own logits."""
    for key, grid in small_grids.items():
        site = grid.cell("Layer 3", 1)[0]
        assert np.abs(grid.m2[:, site]).max() < 1e-4 and np.abs(grid.m0[:, site]).max() < 1e-4 and np.abs(grid.mrel[:, site]).max() < 1e-4, key


@pytest.mark.checkpoint
@pytest.mark.parametrize("offset", [0, 50])
def test_patching_a_run_with_itself_gives_0(bridge, offset):
    pairs = sample_pairs("C3", "det", N_SMALL)
    ids = encode([pair.adjective for pair in pairs])
    at = pairs[0].layout
    runs = patch_runs(bridge, ids, ids, tuple(range(1, at.verb + 1)), (at.m2_adjective, at.verb), offset)
    assert runs.logits.shape == (N_SMALL, 5, at.verb, 2, VOCAB_SIZE) and runs.sites == SITES
    assert np.abs(runs.logits - runs.original_logits[:, None, None, [at.m2_adjective, at.verb]]).max() < 1e-4
    assert np.abs(runs.original_logits - runs.counterfactual_logits).max() < 1e-4


@pytest.mark.checkpoint
@pytest.mark.parametrize("key", [("C1", "bare", VERB_INTO_ADJ, 0), ("C4", "det", ADJ_INTO_VERB, 50), ("C1-trained", "det", ADJ_INTO_VERB, 99)])
def test_unpatched_values_are_those_of_a_plain_model(small_grids, plain_model, key):
    """The translation check and the unpatched LD of M2, M0 and the relativizer measurement, of both sentences at their
    own positions, from a model without hooks and with the positions written out here."""
    name, variant, direction, offset = key
    grid = small_grids[key]
    pairs, rows = grid.pairs, np.arange(N_SMALL)
    ids = token_ids(pairs)
    original = plain_logits(plain_model, [p.original(direction) for p in pairs], offset)
    counterfactual = plain_logits(plain_model, [p.counterfactual(direction) for p in pairs], offset)
    n_original, n_counterfactual = (len(p.head_initial) for p in (pairs[0].original(direction), pairs[0].counterfactual(direction)))
    j = pairs[0].adjective.head_final.index(pairs[0].words["vb"])
    # the adjective sentence is one head-final word ahead at its noun: n + 1 + j against n + j
    ahead, ahead_counterfactual = (1, 0) if direction == VERB_INTO_ADJ else (0, 1)
    assert (grid.read, grid.read_counterfactual, grid.j) == (n_original + j + ahead, n_counterfactual + j + ahead_counterfactual, j)
    assert (grid.read_m0, grid.read_m0_counterfactual) == (n_original + j - 1, n_counterfactual + j - 1)
    assert (grid.read_rel, grid.read_rel_counterfactual) == (n_original + 1 + j, n_counterfactual + 1 + j)
    for plus, minus, read, read_counterfactual, found, found_counterfactual in (
            (ids.swapped, ids.shared, grid.read, grid.read_counterfactual, grid.ld_original, grid.ld_counterfactual),
            (ids.noun, ids.adjective, grid.read_m0, grid.read_m0_counterfactual, grid.ld0_original, grid.ld0_counterfactual),
            (ids.relativizer, ids.shared, grid.read_rel, grid.read_rel_counterfactual, grid.ldrel_original, grid.ldrel_counterfactual)):
        assert np.allclose(found, original[rows, read, plus] - original[rows, read, minus], atol=1e-3)
        assert np.allclose(found_counterfactual, counterfactual[rows, read_counterfactual, plus] - counterfactual[rows, read_counterfactual, minus],
                           atol=1e-3)
        sign = -1 if direction == VERB_INTO_ADJ else 1
        assert (sign * found > 5).all() and (sign * found_counterfactual < -5).all()  # each sentence prefers its own due word
    assert (grid.top_before == original[rows, grid.read].argmax(-1)).all()
    assert (grid.top_before == (ids.shared if direction == VERB_INTO_ADJ else ids.swapped)).all()
    for sentences, logits, n in (([p.original(direction) for p in pairs], original, n_original),
                                 ([p.counterfactual(direction) for p in pairs], counterfactual, n_counterfactual)):
        assert (logits[:, n + 1:-1].argmax(-1) == encode(sentences)[:, n + 2:]).all()  # translated, as the grid says
    if grid.m1_reported:
        assert np.allclose(grid.d_original, class_log_odds(original[:, grid.verb]), atol=1e-3)
        assert np.allclose(grid.d_counterfactual, class_log_odds(counterfactual[:, grid.verb]), atol=1e-3)


@pytest.mark.checkpoint
@pytest.mark.parametrize("key", [("C1", "bare", VERB_INTO_ADJ, 0), ("C4", "det", VERB_INTO_ADJ, 50), ("C4", "det", ADJ_INTO_VERB, 50)])
def test_embedding_patch_at_the_swapped_word_is_the_original_with_that_word_replaced(small_grids, plain_model, key):
    """The embedding of a position is its token and its position, so writing the counterfactual's embedding at the
    swapped word is running the original sequence with the swapped word exchanged. A model without hooks agrees."""
    name, variant, direction, offset = key
    grid = small_grids[key]
    rows = np.arange(N_SMALL)
    words = token_ids(grid.pairs)
    ids = encode([p.original(direction) for p in grid.pairs])
    ids[:, grid.swap] = encode([p.counterfactual(direction) for p in grid.pairs])[:, grid.swap]
    logits = hf_logits(plain_model, torch.tensor(ids), offset).numpy()
    ld = logits[rows, grid.read, words.swapped] - logits[rows, grid.read, words.shared]
    s, p = grid.cell("Embedding", grid.swap)
    assert np.allclose(grid.ld[:, s, p], ld, atol=1e-3)
    assert np.allclose(grid.m2[:, s, p], (ld - grid.ld_original) / (grid.ld_counterfactual - grid.ld_original), atol=1e-4)
    top = logits[rows, grid.read].argmax(-1)
    assert (grid.top_after[:, s, p] == top).all()
    gold = (words.shared, words.swapped) if direction == VERB_INTO_ADJ else (words.swapped, words.shared)
    assert (grid.role_after[:, s, p] == np.select([top == gold[0], top == gold[1]], [0, 1], 2)).all()
    for plus, minus, read, found in ((words.noun, words.adjective, grid.read_m0, grid.ld0), (words.relativizer, words.shared, grid.read_rel, grid.ldrel)):
        assert np.allclose(found[:, s, p], logits[rows, read, plus] - logits[rows, read, minus], atol=1e-3)
    # every other embedding cell holds the same word in both runs: patching it changes nothing
    others = [q for q in range(grid.verb) if q != p]
    assert np.abs(grid.m2[:, s, others]).max() < 1e-4 and np.abs(grid.m0[:, s, others]).max() < 1e-4 and np.abs(grid.mrel[:, s, others]).max() < 1e-4


@pytest.mark.checkpoint
def test_grid_is_score_of_patch_pairs_and_matches_unpatched(bridge, small_grids):
    key = ("C4", "det", ADJ_INTO_VERB, 50)
    pairs = sample_pairs("C4", "det", N_SMALL)
    runs = patch_pairs(bridge, pairs, ADJ_INTO_VERB, 50)
    assert runs.read_positions == read_positions(pairs, ADJ_INTO_VERB) and runs.logits.shape == (N_SMALL, 5, 9, 4, VOCAB_SIZE)
    assert runs.original_logits.shape[1] == 22 and runs.counterfactual_logits.shape[1] == 24  # the two sentences differ in length
    again = score(pairs, ADJ_INTO_VERB, runs, 50, min_kept=1)
    assert np.allclose(again.m2, small_grids[key].m2, atol=1e-5) and np.allclose(again.m2_mean, small_grids[key].m2_mean, atol=1e-5)
    before = unpatched(bridge, pairs, 50)
    assert before.keep.all() and np.allclose(before.ld_verb, again.ld_original, atol=1e-4) and np.allclose(before.ld_adjective, again.ld_counterfactual, atol=1e-4)
    assert np.allclose(before.ld0_verb, again.ld0_original, atol=1e-4) and np.allclose(before.ld0_adjective, again.ld0_counterfactual, atol=1e-4)
    assert np.allclose(before.ldrel_verb, again.ldrel_original, atol=1e-4) and np.allclose(before.ldrel_adjective, again.ldrel_counterfactual, atol=1e-4)
    assert (before.ld_adjective < 0).all() and (before.ld_verb > 0).all()


@pytest.mark.checkpoint
def test_offsets_change_the_runs(bridge):
    """The offset reaches the model: the same grid at offset 0 and 50 differs, a little."""
    at_0 = closure_grid(bridge, "C1", "bare", VERB_INTO_ADJ, 0, n_pairs=N_SMALL, min_kept=1)
    at_50 = closure_grid(bridge, "C1", "bare", VERB_INTO_ADJ, 50, n_pairs=N_SMALL, min_kept=1)
    difference = np.abs(at_0.ld_original - at_50.ld_original).max()
    assert 1e-3 < difference and at_50.n_kept == N_SMALL


@pytest.mark.checkpoint
def test_a_grid_the_model_does_not_keep_is_returned_not_reported(bridge):
    grid = closure_grid(bridge, "C2", "bare", VERB_INTO_ADJ, n_pairs=N_SMALL)  # 8 pairs are fewer than the 16 a reported grid needs
    assert grid.n_kept == N_SMALL and not grid.reported and grid.kept_text == "8 of 8 pairs translated"
    assert np.isnan(grid.m2_mean).all() and set(grid.m2_verdict.ravel()) == {"not reported"} and np.isfinite(grid.m2).all()


@pytest.mark.checkpoint
def test_seed_42_translates_every_pair_of_every_contrast(bridge):
    """The README's unpatched check for seed 42, on the sampler's pairs: 64 of 64 in all eight contrasts, both variants."""
    for name in CONTRAST_NAMES:
        for variant in VARIANTS:
            before = unpatched(bridge, sample_pairs(name, variant))
            assert int(before.keep.sum()) == 64, (name, variant)
            assert (before.ld_adjective < 0).all() and (before.ld_verb > 0).all(), (name, variant)
            assert (before.ld0_adjective < 0).all() and (before.ld0_verb > 0).all(), (name, variant)
            assert (before.ldrel_adjective < 0).all() and (before.ldrel_verb > 0).all(), (name, variant)
            if name in M1_CONTRASTS:
                assert (before.d_adjective > 5).all() and (before.d_verb < -5).all(), (name, variant)


def two_decimals(grid: ClosureGrid, measurement: str, site: str, position: int) -> str:
    """``mean ± std`` of one cell at two decimals, as the summaries print it."""
    s, p = grid.cell(site, position)
    return f"{getattr(grid, f'{measurement}_mean')[s, p]:.2f} ± {getattr(grid, f'{measurement}_std')[s, p]:.2f}"


@pytest.mark.checkpoint
def test_seed_42_reproduces_the_reference_numbers_of_c1(bridge):
    """The numbers of the prototype of the redefinition (2026-12-22, seed 42, offset 0, 64 pairs, without determiners),
    quoted in the task that redefined M2, for C1 in ``verb_into_adj``."""
    grid = closure_grid(bridge, "C1", "bare", VERB_INTO_ADJ)
    assert grid.n_kept == 64 and (grid.swap, grid.verb, grid.read, grid.read_counterfactual) == (3, 5, 9, 8)
    assert (f"{grid.ld_original.mean():.1f}", f"{grid.ld_counterfactual.mean():.1f}") == ("-15.9", "15.8")
    assert two_decimals(grid, "m2", "Embedding", grid.swap) == "0.80 ± 0.08"
    assert two_decimals(grid, "m2", "Layer 0", grid.verb) == "0.39 ± 0.14"
    assert two_decimals(grid, "m2", "Layer 1", grid.verb) == "0.31 ± 0.16"
    assert two_decimals(grid, "m2", "Layer 2", grid.verb) == "0.01 ± 0.03"
    assert [str(v) for v in grid.m2_verdict[1:4, grid.verb - 1]] == ["partial", "partial", "none"]
    # in this grid no patch at the shared verb alone brings the mean of M2 to 0.5, and the swapped word's embedding does
    assert grid.m2_mean[:, grid.verb - 1].max() < 0.5 <= grid.m2_mean[0, grid.swap - 1]
    # M0, the control that the patch works: about 1 at the swapped word, 0 at the shared verb
    assert f"{grid.m0_mean[0, grid.swap - 1]:.2f}" == "1.01" and np.abs(grid.m0_mean[:, grid.verb - 1]).max() < 0.005
    # the relativizer measurement is the first design's M2: the README's table of the first design has 0.31 and 0.23 here
    assert two_decimals(grid, "mrel", "Layer 0", grid.verb) == "0.31 ± 0.12" and two_decimals(grid, "mrel", "Layer 1", grid.verb) == "0.23 ± 0.13"


@pytest.mark.checkpoint
def test_seed_42_reproduces_the_reference_numbers_of_c3(bridge):
    """The same for C3 in ``adj_into_verb``, the direction to read at the shared verb."""
    grid = closure_grid(bridge, "C3", "bare", ADJ_INTO_VERB)
    assert grid.n_kept == 64 and (grid.swap, grid.verb, grid.read, grid.read_counterfactual) == (6, 8, 11, 12)
    assert two_decimals(grid, "m2", "Layer 0", grid.verb) == "0.38 ± 0.12"
    assert two_decimals(grid, "m2", "Layer 1", grid.verb) == "0.52 ± 0.15"
    assert [str(v) for v in grid.m2_verdict[1:3, grid.verb - 1]] == ["partial", "carries"]
    assert f"{grid.m0_mean[0, grid.swap - 1]:.2f}" == "0.99" and np.abs(grid.m0_mean[:, grid.verb - 1]).max() < 0.005


@pytest.mark.checkpoint
def test_docstring_examples_that_need_the_checkpoint(bridge, monkeypatch):
    """The ``+SKIP`` examples of ``closuregrid`` run and give what they say, with the model loaded once."""
    import doctest

    monkeypatch.setattr(closuregrid, "load_seed", lambda seed: bridge)
    runner = doctest.DocTestRunner(optionflags=doctest.NORMALIZE_WHITESPACE)
    attempted = 0
    for test in doctest.DocTestFinder().find(closuregrid, closuregrid.__name__):
        if not any(example.options.get(doctest.SKIP) for example in test.examples) or test.name.endswith("load_seed"):
            continue
        for example in test.examples:
            example.options.pop(doctest.SKIP, None)
        runner.run(test)
        attempted += len(test.examples)
    assert runner.failures == 0 and attempted >= 8
