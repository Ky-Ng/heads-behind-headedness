"""Tests of the path patching of Experiment 5 (``closurepaths``).

The first part needs no model: the alignment of the two sentences, the receivers and the joint sets. The second part
runs on a random two-layer model (``tiny_bridge``): the vectors of a patch against Experiment 4's functions wherever
the positions coincide, the position embedding as a sender, and the bookkeeping of the recursion. The third part,
marked ``checkpoint``, runs small explorations (16 pairs) on the paper's model and checks the values that are known by
construction and, against ``residualpatching.pathpatch`` on the whole sequences, single node patches.

Three groups of tests were added after the review of 2026-12-23, each on the random model and, marked ``checkpoint``,
on the paper's: a batch in which some pairs are not kept (the rule and every statistic are over the kept pairs); the
restriction of a Q, K or V patch to its one query, read from the attention pattern and the head output of the patched
run itself; and the score decomposition against the model's own attention scores.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import torch

from experiments.exp4 import pathpatching as exp4
from experiments.exp5 import closurepaths
from experiments.exp5.closuregrid import class_log_odds, encode, logit_difference, normalized, token_ids, unpatched
from experiments.exp5.closurepaths import (
    EVERYTHING, HEAD_INITIAL_JOINT, POSITION, Q_JOINT, QUERY_JOINT, Exploration, Node, Patched, Scorer, aligned, all_joint, blank_paths, closure_paths,
    counterfactual_input,
    edge_input, explore, head_joint, identity, initial_receivers, layer_joint, lengths, m1_joints, m1_receivers, m1_scorer, m1_sources, m2_joints,
    m2_receivers, m2_scorer, m2_sources, next_receivers, sender_output, senders_into, sentences, unaligned,
)
from experiments.exp5.config import ADJ_INTO_VERB, CONTRAST_NAMES, DIRECTIONS, M1_CONTRASTS, VARIANTS, VERB_INTO_ADJ
from experiments.exp5.pairs import sample_pairs
from residualpatching import pathpatch
from residualpatching.pathpatch import Receiver, Sender, run_cached

EVERY_GRID = [(name, variant, direction) for name in CONTRAST_NAMES for variant in VARIANTS for direction in DIRECTIONS]


# ----------------------------------------------------------------------------------------------------------------------
# no model
# ----------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name, variant, direction", EVERY_GRID)
def test_aligned_positions_hold_the_same_word_except_at_the_swapped_word(name, variant, direction):
    for pair in sample_pairs(name, variant, 3):
        at = pair.layout
        original, counterfactual = pair.tokens(direction)
        first, second = sentences(direction)
        alignment = aligned(at, direction)
        n_original, n_counterfactual = lengths(at, direction)
        assert list(alignment) == sorted(alignment) and list(alignment.values()) == sorted(set(alignment.values()))  # increasing in both
        assert alignment[at.m2(first)] == at.m2(second) and alignment[n_original + 1] == n_counterfactual + 1
        assert all(alignment[position] == position for position in range(at.verb + 1))
        assert max(alignment) == at.m2(first)  # nothing after the scored query
        for o, c in alignment.items():
            assert (original[o] == counterfactual[c]) == (o != at.swap), (o, c, original[o], counterfactual[c])
        # what is left out: the head-initial words after the shared verb and, in the adjective sentence, the head-final adjective
        left_out = list(range(at.verb + 1, n_original + 1)) + ([at.m2(first) - 1] if first == "adjective" else [])
        assert unaligned(alignment, at.m2(first)) == left_out
        if first == "adjective":
            assert original[at.m2(first) - 1] == at.adjective


def test_the_alignment_of_c1_and_the_identity():
    at = sample_pairs("C1", n_pairs=1)[0].layout
    assert aligned(at, ADJ_INTO_VERB) == {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 7: 7, 8: 9}
    assert aligned(at, VERB_INTO_ADJ) == {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 7: 7, 9: 8}
    assert identity(at.verb) == {position: position for position in range(6)} and unaligned(identity(5), 5) == []
    assert sentences(ADJ_INTO_VERB) == ("verb", "adjective") and lengths(sample_pairs("C4", n_pairs=1)[0].layout, VERB_INTO_ADJ) == (9, 8)
    with pytest.raises(AssertionError):
        sentences("verb_to_adj")


@pytest.mark.parametrize("name, variant, direction", EVERY_GRID)
def test_m2_sources_and_receivers(name, variant, direction):
    at = sample_pairs(name, variant, 1)[0].layout
    sources, alignment, read = m2_sources(at, direction), aligned(at, direction), at.m2(sentences(direction)[0])
    assert list(sources) == [position for position in alignment if position >= at.swap]  # every aligned position from the swapped word on
    kinds = list(sources.values())
    assert kinds[0] == "swap" and kinds[-1] == "read" and kinds.count("verb") == kinds.count("sep") == 1 and kinds.count("prefix") == at.j - 2
    assert [position for position, kind in sources.items() if kind == "verb"] == [at.verb]
    receivers = m2_receivers(at, direction)
    assert len(receivers) == len(set(receivers)) == 8 * (1 + 2 * len(sources)) + 4
    assert {r.query for r in receivers} == {read} and all(r.position in alignment for r in receivers)
    assert [r.name for r in receivers[-4:]] == [f"MLP{layer}@{read}" for layer in range(4)]
    assert {(r.layer, r.head) for r in receivers if r.kind == "q"} == {(layer, head) for layer in range(4) for head in range(2)}
    assert {r.position for r in receivers if r.kind in "kv"} == set(sources)


def test_initial_receivers_are_ordered_head_by_head():
    receivers = initial_receivers(8, [3, 5], n_layers=2, n_heads=2)
    assert [r.name for r in receivers[:5]] == ["Q of L0H0@8", "K of L0H0@3 (query 8)", "K of L0H0@5 (query 8)", "V of L0H0@3 (query 8)", "V of L0H0@5 (query 8)"]
    assert len(receivers) == 4 * 5 + 2 and receivers[-1] == Receiver(1, -1, "mlp", 8, 8)


def test_m1_sources_and_receivers_end_at_the_shared_verb():
    for name in M1_CONTRASTS:
        at = sample_pairs(name, n_pairs=1)[0].layout
        sources = m1_sources(at)
        assert list(sources) == list(range(at.swap, at.verb + 1)) and sources[at.swap] == "swap" and sources[at.verb] == "read"
        receivers = m1_receivers(at)
        assert len(receivers) == 8 * (1 + 2 * len(sources)) + 4 and {r.query for r in receivers} == {at.verb}


@pytest.mark.parametrize("name, variant, direction", [("C1", "bare", ADJ_INTO_VERB), ("C3", "det", VERB_INTO_ADJ), ("C5", "det", ADJ_INTO_VERB)])
def test_m2_joint_sets_are_the_designed_ones(name, variant, direction):
    at = sample_pairs(name, variant, 1)[0].layout
    roots, sets, read = m2_receivers(at, direction), m2_joints(at, direction), at.m2(sentences(direction)[0])
    sep = lengths(at, direction)[0] + 1
    for layer in range(4):
        for place, position in (("verb", at.verb), ("swap", at.swap)):
            assert sets[layer_joint(layer, "k", place)] == [Receiver(layer, head, "k", position, read) for head in (0, 1)]
            assert sets[layer_joint(layer, "v", place)] == [Receiver(layer, head, "v", position, read) for head in (0, 1)]
            assert set(sets[layer_joint(layer, "kv", place)]) == set(sets[layer_joint(layer, "k", place)]) | set(sets[layer_joint(layer, "v", place)])
    for place, positions in (("verb", [at.verb]), ("swap", [at.swap]), ("sep", [sep]), ("read", [read]), ("between", list(range(at.swap + 1, at.verb)))):
        assert set(sets[all_joint(place)]) == {r for r in roots if r.kind in "kv" and r.position in positions} and len(sets[all_joint(place)]) == 16 * len(positions)
    assert (all_joint("prefix") in sets) == (at.j > 2)
    assert set(sets[HEAD_INITIAL_JOINT]) == {r for r in roots if r.kind in "kv" and at.swap <= r.position <= at.verb}
    assert sets[Q_JOINT] == [r for r in roots if r.kind == "q"] and set(sets[QUERY_JOINT]) == {r for r in roots if r.kind in ("q", "mlp")}
    assert set(sets[head_joint(2, 1)]) == {r for r in roots if (r.layer, r.head) == (2, 1)}
    assert sets[EVERYTHING] == roots and list(sets)[-1] == EVERYTHING
    assert all(set(joint) <= set(roots) and len(joint) == len(set(joint)) and joint for joint in sets.values())


def test_m1_joint_sets_are_the_designed_ones():
    at = sample_pairs("C2", n_pairs=1)[0].layout
    roots, sets = m1_receivers(at), m1_joints(at)
    for layer in range(4):
        assert sets[layer_joint(layer, "k", "swap")] == [Receiver(layer, head, "k", at.swap, at.verb) for head in (0, 1)]
        assert len(sets[layer_joint(layer, "kv", "swap")]) == 4 and layer_joint(layer, "k", "verb") not in sets
    assert len(sets[all_joint("swap")]) == 16 and set(sets[HEAD_INITIAL_JOINT]) == {r for r in roots if r.kind in "kv"}
    assert sets[EVERYTHING] == roots


def test_senders_and_the_position_embedding():
    receiver = Receiver(2, 1, "v", 5, 8)
    assert senders_into(receiver, 2, moved=False) == pathpatch.senders_below(receiver, 2)
    moved = senders_into(receiver, 2, moved=True)
    assert [s.name for s in moved] == ["emb", "pos", "L0H0", "L0H1", "MLP0", "L1H0", "L1H1", "MLP1"] and moved[1] is POSITION
    assert [s.name for s in senders_into(Receiver(1, -1, "mlp", 8, 8), 2, moved=True)] == ["emb", "pos", "L0H0", "L0H1", "MLP0", "L1H0", "L1H1"]
    assert POSITION.kind == "pos" and POSITION != Sender("embed", -1, -1)


def test_next_receivers_are_experiment_4s_where_every_position_is_aligned():
    receiver = Receiver(3, 0, "k", 5, 8)
    for sender in (Sender("attn", 1, 1), Sender("mlp", 2, -1), Sender("embed", -1, -1)):
        assert next_receivers(receiver, sender, identity(8)) == exp4.next_receivers(receiver, sender)
    assert next_receivers(receiver, POSITION, identity(8)) == []
    at = sample_pairs("C1", n_pairs=1)[0].layout
    found = next_receivers(Receiver(3, 1, "q", 9, 9), Sender("attn", 2, 0), aligned(at, VERB_INTO_ADJ))
    assert sorted({r.position for r in found}) == [0, 1, 2, 3, 4, 5, 7, 9] and found[0] == Receiver(2, 0, "q", 9, 9)  # 6 and 8 have no aligned position


def test_scorers_are_the_grids_measurements():
    pairs = sample_pairs("C1", n_pairs=4)
    rng = np.random.default_rng(0)
    values = {name: rng.normal(size=4) for name in ("ld_adjective", "ld_verb", "d_adjective", "d_verb")}
    zeros = np.zeros(4)
    before = closurepaths.Unpatched(zeros == 0, zeros == 0, values["ld_adjective"], values["ld_verb"], zeros, zeros, zeros, zeros,
                                    values["d_adjective"], values["d_verb"])
    ids, logits = token_ids(pairs), rng.normal(size=(4, 3, 271))
    for direction, (first, second) in ((VERB_INTO_ADJ, ("adjective", "verb")), (ADJ_INTO_VERB, ("verb", "adjective"))):
        m2, m1 = m2_scorer(pairs, direction, before), m1_scorer(pairs, direction, before)
        assert (m2.position, m2.position_counterfactual) == (pairs[0].layout.m2(first), pairs[0].layout.m2(second))
        assert (m1.position, m1.position_counterfactual) == (5, 5) and m1.roles(logits.argmax(-1)) is None
        np.testing.assert_array_equal(m2.normalized(logits), normalized(logit_difference(logits, ids.swapped, ids.shared), values[f"ld_{first}"], values[f"ld_{second}"]))
        np.testing.assert_array_equal(m1.normalized(logits), normalized(class_log_odds(logits), values[f"d_{first}"], values[f"d_{second}"]))
        gold_original, gold_counterfactual = (ids.shared, ids.swapped) if direction == VERB_INTO_ADJ else (ids.swapped, ids.shared)
        top = np.stack([gold_original, gold_counterfactual, ids.noun], 1)
        assert m2.roles(top).tolist() == [[0, 1, 2]] * 4


def test_blank_paths_are_not_reported():
    found = blank_paths("C1", "bare", ADJ_INTO_VERB, offset=50, n_pairs=5)
    assert not found.reported and found.kept_text == "0 of 5 pairs translated" and found.m2 is None and found.m1 is None
    assert (found.read, found.read_counterfactual, found.full, found.m1_reported) == (8, 9, False, True)
    assert blank_paths("C4", "bare", VERB_INTO_ADJ).full and not blank_paths("C4", "bare", VERB_INTO_ADJ).m1_reported


# ----------------------------------------------------------------------------------------------------------------------
# a random model: no checkpoint
# ----------------------------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def tiny_caches(tiny_bridge):
    """Two cached runs of the random model on the verb sentences and on the adjective sentences of C1 (one length)."""
    pairs = sample_pairs("C1", n_pairs=4)
    ids = [torch.as_tensor(encode([getattr(pair, which) for pair in pairs])) for which in ("verb", "adjective")]
    return [run_cached(tiny_bridge, one)[1] for one in ids]


def test_the_vectors_of_a_patch_are_experiment_4s_where_the_positions_coincide(tiny_bridge, tiny_caches):
    cache_original, cache_counterfactual = tiny_caches
    for receiver in (Receiver(1, 0, "q", 8, 8), Receiver(1, 1, "k", 3, 8), Receiver(0, 0, "v", 5, 8), Receiver(1, -1, "mlp", 8, 8)):
        assert torch.equal(counterfactual_input(cache_counterfactual, receiver, identity(8)), pathpatch.node_input(cache_counterfactual, receiver))
        senders = senders_into(receiver, 2, moved=False)
        assert senders == pathpatch.senders_below(receiver, 2)
        for sender in senders:
            assert torch.equal(sender_output(tiny_bridge, cache_original, sender, receiver.position),
                               pathpatch.sender_output(tiny_bridge, cache_original, sender, receiver.position))
            assert torch.equal(edge_input(tiny_bridge, cache_original, cache_counterfactual, receiver, sender, identity(8)),
                               pathpatch.edge_input(tiny_bridge, cache_original, cache_counterfactual, receiver, sender))
        # the position embedding is the same where the index is the same: its edge is the original's own input
        own = edge_input(tiny_bridge, cache_original, cache_counterfactual, receiver, POSITION, identity(8))
        assert torch.allclose(own, pathpatch.node_input(cache_original, receiver), atol=1e-5)


def test_a_moved_position_takes_the_counterfactuals_vector_from_the_aligned_position(tiny_bridge, tiny_caches):
    _, cache_counterfactual = tiny_caches
    for receiver in (Receiver(1, 0, "q", 8, 8), Receiver(1, 1, "v", 8, 8), Receiver(1, -1, "mlp", 8, 8)):
        there = dataclasses.replace(receiver, position=9, query=9)
        assert torch.equal(counterfactual_input(cache_counterfactual, receiver, {8: 9}), pathpatch.node_input(cache_counterfactual, there))


def test_all_edges_together_are_the_node_patch_also_where_the_position_moves(tiny_bridge, tiny_caches):
    """With every sender swapped, the position embedding included, the stream a receiver reads is the counterfactual's."""
    cache_original, cache_counterfactual = tiny_caches
    alignment = {**identity(7), 8: 9}
    for receiver in (Receiver(1, 0, "q", 8, 8), Receiver(1, 1, "k", 8, 8), Receiver(1, -1, "mlp", 8, 8), Receiver(1, 0, "k", 3, 8)):
        p, pc = receiver.position, alignment[receiver.position]
        senders = senders_into(receiver, 2, moved=p != pc)
        assert (POSITION in senders) == (p != pc)
        resid = pathpatch.entering_resid(cache_original, receiver)
        for sender in senders:
            resid = resid - sender_output(tiny_bridge, cache_original, sender, p) + sender_output(tiny_bridge, cache_counterfactual, sender, pc)
        rebuilt = pathpatch.receiver_input_from_resid(tiny_bridge, receiver, resid)
        assert torch.allclose(rebuilt, counterfactual_input(cache_counterfactual, receiver, alignment), atol=1e-4)
        if p != pc:  # without the position embedding the sum falls short
            resid_without = resid + sender_output(tiny_bridge, cache_original, POSITION, p) - sender_output(tiny_bridge, cache_counterfactual, POSITION, pc)
            assert not torch.allclose(pathpatch.receiver_input_from_resid(tiny_bridge, receiver, resid_without),
                                      counterfactual_input(cache_counterfactual, receiver, alignment), atol=1e-4)


def tiny_exploration(tiny_bridge, direction=ADJ_INTO_VERB, n_pairs=4, **kwargs):
    """P-M2 of C1 on the random model with every pair counted as kept and made-up unpatched values."""
    pairs = sample_pairs("C1", n_pairs=n_pairs)
    at = pairs[0].layout
    before = unpatched(tiny_bridge, pairs)
    ids = [encode([pair.original(direction) for pair in pairs]), encode([pair.counterfactual(direction) for pair in pairs])]
    roots = m2_receivers(at, direction, 2, 2)
    return explore(tiny_bridge, *ids, aligned(at, direction), m2_scorer(pairs, direction, before), roots, m2_joints(at, direction, 2, 2),
                   np.ones(n_pairs, dtype=bool), m2_sources(at, direction), **kwargs), ids, roots


def test_explore_without_edges_runs_the_nodes_and_the_joint_sets_only(tiny_bridge):
    ex, _, roots = tiny_exploration(tiny_bridge, full=False)
    assert [node.receiver for node in ex.nodes] == roots and all(node.depth == 0 and node.sender is None for node in ex.nodes)
    assert ex.node.values.shape == ex.node.top.shape == (4, len(roots)) and ex.joint.values.shape == (4, len(ex.joint_names))
    assert ex.edges == {} and not ex.full
    assert sorted(ex.scores) == [index for index, r in enumerate(roots) if r.kind == "k"] and all(score.change.shape == (4, 0) for score in ex.scores.values())
    assert ex.own_names[-1] == "all initial receivers" and float(np.abs(ex.own.values).max()) < 1e-4  # the original's own input changes nothing
    assert ex.rates(ex.node).shape == (3, len(roots)) and np.allclose(ex.rates(ex.node).sum(0), 1.0)


def test_explore_scores_a_single_patch_as_experiment_4s_run_does(tiny_bridge):
    ex, (ids_original, ids_counterfactual), roots = tiny_exploration(tiny_bridge, full=False)
    original, counterfactual = torch.as_tensor(ids_original), torch.as_tensor(ids_counterfactual)  # the whole sequences, not cut
    _, cache_counterfactual = run_cached(tiny_bridge, counterfactual)
    checked = 0
    for index, receiver in enumerate(roots):
        if receiver.position == 8 or index % 3:
            continue  # the reading position is aligned with another index; a sample of the others
        logits = pathpatch.run_with_receiver_input(tiny_bridge, original, receiver, pathpatch.node_input(cache_counterfactual, receiver))[:, 8]
        np.testing.assert_allclose(ex.node.values[:, index], ex.scorer.normalized(logits.numpy()[:, None])[:, 0], atol=1e-4)
        checked += 1
    assert checked >= 8 and float(np.abs(ex.node.values).max()) > 1e-3  # and the patches do change the score


def test_explore_does_not_depend_on_what_follows_the_scored_position(tiny_bridge):
    ex, (ids_original, ids_counterfactual), _ = tiny_exploration(tiny_bridge, full=False)
    pairs = sample_pairs("C1", n_pairs=4)
    at = pairs[0].layout
    scorer = ex.scorer
    cut = explore(tiny_bridge, ids_original[:, :scorer.position + 1], ids_counterfactual[:, :scorer.position_counterfactual + 1], aligned(at, ADJ_INTO_VERB),
                  scorer, m2_receivers(at, ADJ_INTO_VERB, 2, 2), {}, np.ones(4, dtype=bool), full=False)
    np.testing.assert_allclose(cut.node.values, ex.node.values, atol=1e-5)


def test_the_recursion_follows_experiment_4s_rule(tiny_bridge):
    """With a cut-off that every patch reaches, every receiver is edge-patched and every sender is recursed into."""
    ex, _, roots = tiny_exploration(tiny_bridge, full=True, partial=-np.inf, max_depth=1)
    receivers = [node.receiver for node in ex.nodes]
    assert receivers[:len(roots)] == roots and len(receivers) == len(set(receivers))  # no receiver twice
    assert ex.node.values.shape == (4, len(ex.nodes)) and sorted(ex.edges) == list(range(len(ex.nodes)))
    names = {node.receiver.name: node for node in ex.nodes}
    alignment = ex.alignment
    for index, node in enumerate(ex.nodes):
        receiver = node.receiver
        senders, patched = ex.edges[index]
        moved = alignment[receiver.position] != receiver.position
        assert senders == tuple(s.name for s in senders_into(receiver, 2, moved)) and patched.values.shape == (4, len(senders))
        assert node.position_counterfactual == alignment[receiver.position] and ("pos" in senders) == moved
        if node.depth == 0:
            assert node.sender is None and node.parent is None
        else:
            parent = names[node.parent]
            assert node.depth == 1 == parent.depth + 1 and node.sender in ex.edges[ex.nodes.index(parent)][0]
            assert receiver.query == parent.receiver.position  # read at its own query
            assert receiver.position in alignment  # never at a position without an aligned one
    reached = {node.receiver for node in ex.nodes if node.depth == 1}
    assert reached and all(r.position <= r.query for r in reached)
    # every head and MLP below a receiver became a receiver, at every aligned position up to its query
    top = roots[-1]  # MLP1 at the reading position: below it are both layers' heads and MLP0
    for sender in senders_into(top, 2, True):
        for found in next_receivers(top, sender, alignment):
            assert found in receivers
    assert Receiver(0, 0, "k", 6, 8) not in receivers and Receiver(0, 0, "k", 0, 8) in receivers  # position 6 has no aligned position
    for index, score in ex.scores.items():
        assert ex.nodes[index].receiver.kind == "k" and score.change.shape == (4, len(ex.edges[index][0])) and score.senders == ex.edges[index][0]
        # the edges account for the node's change of the score up to the layer norm
        np.testing.assert_allclose(score.change.sum(1), score.node - score.original, atol=0.35 * float(np.abs(score.node - score.original).max()) + 1e-3)


def test_depth_and_cut_off_limit_the_recursion(tiny_bridge):
    none, _, roots = tiny_exploration(tiny_bridge, full=True, partial=np.inf)
    assert len(none.nodes) == len(roots) and none.edges == {}
    flat, _, _ = tiny_exploration(tiny_bridge, full=True, partial=-np.inf, max_depth=0)
    assert len(flat.nodes) == len(roots) and len(flat.edges) == len(roots)  # edge-patched, not recursed into


def test_closure_paths_of_a_model_that_translates_nothing_patches_nothing(tiny_bridge):
    found = closure_paths(tiny_bridge, "C1", "bare", ADJ_INTO_VERB, n_pairs=4)
    assert not found.reported and found.m2 is None and found.m1 is None and found.n_kept == 0


def test_closure_paths_runs_both_explorations_where_m1_is_reported(tiny_bridge, monkeypatch):
    def all_kept(bridge, pairs, offset=0):  # the random model translates nothing: count every pair as kept
        before = unpatched(bridge, pairs, offset)
        return dataclasses.replace(before, translated_adjective=np.ones(len(pairs), bool), translated_verb=np.ones(len(pairs), bool))

    monkeypatch.setattr(closurepaths, "unpatched", all_kept)
    found = closure_paths(tiny_bridge, "C1", "det", VERB_INTO_ADJ, n_pairs=4, min_kept=4)
    assert found.reported and found.full and found.m2.scorer.measurement == "m2" and found.m1.scorer.measurement == "m1"
    assert (found.m2.scorer.position, found.m2.scorer.position_counterfactual, found.m1.scorer.position) == (11, 11, 6)
    assert found.m1.alignment == identity(6) and found.m2.alignment == aligned(found.pairs[0].layout, VERB_INTO_ADJ)
    assert not closure_paths(tiny_bridge, "C1", "det", VERB_INTO_ADJ, offset=50, n_pairs=4, min_kept=4).m2.full  # another offset: no edges
    other = closure_paths(tiny_bridge, "C4", "bare", ADJ_INTO_VERB, n_pairs=4, min_kept=4)
    assert other.reported and other.m1 is None and not other.m1_reported
    # everything together at the shared verb makes the run there the counterfactual's
    everything = found.m1.joint.values[:, found.m1.joint_names.index(EVERYTHING)]
    np.testing.assert_allclose(everything, 1.0, atol=1e-3)


# ----------------------------------------------------------------------------------------------------------------------
# the paper's checkpoint
# ----------------------------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def c1_paths(bridge):
    """The path patching of C1 without determiners, ``adj_into_verb``, 16 pairs, on the paper's model."""
    return closure_paths(bridge, "C1", "bare", ADJ_INTO_VERB, n_pairs=16)


@pytest.mark.checkpoint
def test_checkpoint_keeps_the_grids_pairs_and_unpatched_values(bridge, c1_paths):
    pairs = sample_pairs("C1", n_pairs=16)
    before = unpatched(bridge, pairs)
    assert c1_paths.reported and c1_paths.n_kept == int(before.keep.sum()) == 16
    np.testing.assert_array_equal(c1_paths.m2.scorer.original, before.ld_verb)
    np.testing.assert_array_equal(c1_paths.m2.scorer.counterfactual, before.ld_adjective)
    np.testing.assert_array_equal(c1_paths.m1.scorer.original, before.d_verb)
    np.testing.assert_array_equal(c1_paths.m1.scorer.counterfactual, before.d_adjective)


@pytest.mark.checkpoint
def test_checkpoint_values_known_by_construction(c1_paths):
    for ex in (c1_paths.m2, c1_paths.m1):
        assert float(np.abs(ex.own.values).max()) < 1e-4  # the original's own input put back
        layer0 = [index for index, node in enumerate(ex.nodes) if node.depth == 0 and node.receiver.layer == 0 and node.receiver.kind in "kv"
                  and node.receiver.position in (4, 5)]
        assert len(layer0) == 8 and float(np.abs(ex.node.values[:, layer0]).max()) < 1e-4  # the embedding there is the same in both runs
    everything = c1_paths.m1.joint.values[:, c1_paths.m1.joint_names.index(EVERYTHING)]
    np.testing.assert_allclose(everything, 1.0, atol=1e-3)  # at the shared verb the run is the counterfactual's
    # the reading position holds the same noun in both runs: its token embedding edge changes nothing
    m2 = c1_paths.m2
    last = next(index for index, node in enumerate(m2.nodes) if node.receiver.name == "MLP3@8")
    senders, patched = m2.edges[last]
    assert senders[:2] == ("emb", "pos") and float(np.abs(patched.values[:, 0]).max()) < 1e-4


@pytest.mark.checkpoint
def test_checkpoint_node_patches_are_experiment_4s_on_the_whole_sequences(bridge, c1_paths):
    """Where a receiver's position has the same index in both runs, its node patch is ``pathpatch``'s on the sequences
    as they are, not cut, scored by the grid's functions."""
    pairs = sample_pairs("C1", n_pairs=16)
    before, ids = unpatched(bridge, pairs), token_ids(pairs)
    original, counterfactual = torch.as_tensor(encode([pair.verb for pair in pairs])), torch.as_tensor(encode([pair.adjective for pair in pairs]))
    _, cache_counterfactual = run_cached(bridge, counterfactual)
    checked = 0
    for index, node in enumerate(c1_paths.m2.nodes):
        receiver = node.receiver
        if node.depth or receiver.position != node.position_counterfactual or receiver.layer < 2:
            continue
        logits = pathpatch.run_with_receiver_input(bridge, original, receiver, pathpatch.node_input(cache_counterfactual, receiver))[:, 8].numpy()
        expected = normalized(logit_difference(logits, ids.swapped, ids.shared), before.ld_verb, before.ld_adjective)
        np.testing.assert_allclose(c1_paths.m2.node.values[:, index], expected, atol=1e-4)
        checked += 1
    assert checked == 4 * 2 * 4  # K and V of the four upper heads at positions 3, 4, 5 and <sep>
    checked = 0
    for index, node in enumerate(c1_paths.m1.nodes):
        if node.depth or index % 5:
            continue
        logits = pathpatch.run_with_receiver_input(bridge, original, node.receiver, pathpatch.node_input(cache_counterfactual, node.receiver))[:, 5].numpy()
        np.testing.assert_allclose(c1_paths.m1.node.values[:, index], normalized(class_log_odds(logits), before.d_verb, before.d_adjective), atol=1e-4)
        checked += 1
    assert checked == 12  # every fifth of the 60 initial receivers of P-M1


@pytest.mark.checkpoint
def test_checkpoint_a_moved_query_takes_the_counterfactuals_own_reading_position(bridge, c1_paths):
    """Q of a head at the original's position 8 is replaced by the counterfactual's query vector at its position 9."""
    pairs = sample_pairs("C1", n_pairs=16)
    before, ids = unpatched(bridge, pairs), token_ids(pairs)
    original, counterfactual = torch.as_tensor(encode([pair.verb for pair in pairs])), torch.as_tensor(encode([pair.adjective for pair in pairs]))
    _, cache_counterfactual = run_cached(bridge, counterfactual)
    for layer, head in ((2, 0), (2, 1), (3, 1)):
        receiver = Receiver(layer, head, "q", 8, 8)
        vector = cache_counterfactual[f"blocks.{layer}.attn.hook_q"][:, 9, head]
        logits = pathpatch.run_with_receiver_input(bridge, original, receiver, vector)[:, 8].numpy()
        index = [node.receiver for node in c1_paths.m2.nodes].index(receiver)
        np.testing.assert_allclose(c1_paths.m2.node.values[:, index], normalized(logit_difference(logits, ids.swapped, ids.shared), before.ld_verb, before.ld_adjective),
                                   atol=1e-4)


@pytest.mark.checkpoint
def test_checkpoint_everything_together_moves_m2_to_the_counterfactual(c1_paths):
    """Not known by construction (position 6 keeps the original's word): what the smoke run of the build found."""
    m2 = c1_paths.m2
    mean = m2.mean(m2.joint)
    by_name = dict(zip(m2.joint_names, mean))
    assert by_name[EVERYTHING] > 0.95 and by_name[HEAD_INITIAL_JOINT] > 0.9
    assert abs(by_name[all_joint("sep")]) < 0.05 and abs(by_name[Q_JOINT]) < 0.05
    rates = m2.rates(m2.joint)[:, m2.joint_names.index(EVERYTHING)]
    assert rates[1] == 1.0  # the top prediction is the counterfactual's gold word in every pair


# ----------------------------------------------------------------------------------------------------------------------
# a batch in which some pairs are not kept
# ----------------------------------------------------------------------------------------------------------------------

def test_mean_std_and_rates_are_over_the_kept_pairs():
    scorer = Scorer("m2", 1, 1, lambda logits: logits[..., 0], np.zeros(4), np.ones(4), np.full(4, 1), np.full(4, 0))
    top = np.array([[1, 0], [0, 0], [2, 2], [2, 2]])  # the two pairs that are not kept predict another word
    ex = Exploration(scorer, identity(1), {}, np.array([True, True, False, False]), False, [Node(Receiver(0, 0, "q", 1, 1), 1, 0)] * 2,
                     Patched(np.array([[0.0, 1.0], [1.0, 1.0], [9.0, 9.0], [9.0, 9.0]]), top))
    assert ex.rates(ex.node).tolist() == [[0.5, 0.0], [0.5, 1.0], [0.0, 0.0]]  # original's word / counterfactual's word / another word
    assert ex.mean(ex.node).tolist() == [0.5, 1.0] and ex.std(ex.node).tolist() == [0.5, 0.0]


def test_the_rule_follows_the_mean_over_the_kept_pairs(tiny_bridge):
    """Which receivers are edge-patched, and which senders are recursed into, is decided by the kept pairs alone."""
    everyone, (ids_original, ids_counterfactual), roots = tiny_exploration(tiny_bridge, n_pairs=6, full=False)
    values = everyone.node.values.astype(np.float64)
    keep = np.array([True, True, True, False, False, False])
    kept_mean, all_mean = values[keep].mean(0), values.mean(0)
    index = int(np.abs(kept_mean - all_mean).argmax())
    between = float((kept_mean[index] + all_mean[index]) / 2)  # between the two means of one receiver: the two rules differ on it
    assert (kept_mean >= between).tolist() != (all_mean >= between).tolist()
    alignment = aligned(sample_pairs("C1", n_pairs=6)[0].layout, ADJ_INTO_VERB)
    low = float(np.quantile(kept_mean, 0.6))  # a second cut-off, low enough for the random model to have edges that reach it
    for cut in (between, low):
        ex = explore(tiny_bridge, ids_original, ids_counterfactual, alignment, everyone.scorer, roots, {}, keep, full=True, max_depth=1, partial=cut)
        np.testing.assert_allclose(ex.mean(ex.node)[:len(roots)], kept_mean, atol=1e-6)
        assert [i for i in ex.edges if ex.nodes[i].depth == 0] == np.flatnonzero(kept_mean >= cut).tolist()
        # the rule, written again here from the per-pair values of the run and the kept pairs alone
        node_mean = ex.node.values[keep].astype(np.float64).mean(0)
        expected, seen = list(roots), set(roots)
        for i, node in enumerate(ex.nodes):
            assert (i in ex.edges) == bool(node_mean[i] >= cut)
            if i not in ex.edges or node.depth >= 1:
                continue
            senders, patched = ex.edges[i]
            edge_mean = patched.values[keep].astype(np.float64).mean(0)
            for sender, mean in zip(senders_into(node.receiver, 2, moved=alignment[node.receiver.position] != node.receiver.position), edge_mean):
                assert sender.name == senders[len(expected) * 0 + list(senders).index(sender.name)]
                if mean >= cut:
                    for found in next_receivers(node.receiver, sender, alignment):
                        if found not in seen:
                            seen.add(found)
                            expected.append(found)
        assert [node.receiver for node in ex.nodes] == expected
    assert np.flatnonzero(kept_mean >= between).tolist() != np.flatnonzero(all_mean >= between).tolist()  # all pairs would edge-patch another set
    assert len(ex.nodes) > len(roots)  # and at the low cut-off the recursion did reach more receivers


def test_closure_paths_keeps_a_pair_only_when_both_of_its_sentences_are_translated(tiny_bridge, monkeypatch):
    masks: dict[str, np.ndarray] = {}

    def partly(bridge, pairs, offset=0):  # the random model translates nothing: the two checks are set by hand
        return dataclasses.replace(unpatched(bridge, pairs, offset), translated_adjective=masks["adjective"], translated_verb=masks["verb"])

    monkeypatch.setattr(closurepaths, "unpatched", partly)
    some, every = np.array([True, False, True, True, True, False]), np.ones(6, dtype=bool)
    for adjective, verb in ((every, some), (some, every), (some, some[::-1].copy())):
        masks.update(adjective=adjective, verb=verb)
        both = adjective & verb
        found = closure_paths(tiny_bridge, "C1", "bare", ADJ_INTO_VERB, n_pairs=6, min_kept=2, full=False)
        assert found.keep.tolist() == both.tolist() and found.n_kept == int(both.sum()) and found.reported
        assert found.m2.keep.tolist() == both.tolist() == found.m1.keep.tolist()
        for ex in (found.m2, found.m1):
            np.testing.assert_array_equal(ex.mean(ex.node), ex.node.values[both].astype(np.float64).mean(0))
            np.testing.assert_array_equal(ex.mean(ex.joint), ex.joint.values[both].astype(np.float64).mean(0))
    masks.update(adjective=every, verb=some & ~some)  # no pair has both
    assert not closure_paths(tiny_bridge, "C1", "bare", ADJ_INTO_VERB, n_pairs=6, min_kept=2, full=False).reported


# ----------------------------------------------------------------------------------------------------------------------
# a patch reaches one query only; the score decomposition is the model's score
# ----------------------------------------------------------------------------------------------------------------------

def captured_run(bridge, ids, patches, names):
    """``pathpatch.run_with_receiver_inputs`` with the activations at ``names`` of that same run, taken after its own
    hooks: what the patched run really computed. With no patch it is the unpatched run."""
    kept: dict[str, torch.Tensor] = {}
    inner = bridge.run_with_hooks

    def keep_as(name):
        def keep(activation, hook):
            kept[name] = activation.detach().clone()
            return activation

        return keep

    def with_capture(tokens, fwd_hooks=(), **kwargs):
        return inner(tokens, fwd_hooks=[*fwd_hooks, *((name, keep_as(name)) for name in names)], **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(bridge, "run_with_hooks", with_capture)
        logits = pathpatch.run_with_receiver_inputs(bridge, ids, list(patches))
    assert set(kept) == set(names)
    return logits, kept


def assert_patches_reach_one_query_only(bridge, original, counterfactual, layer, head, position, query):
    """Q, K and V of one head patched one at a time: in the patched layer every other query, and the other head at
    every query, are the unpatched run's to the last bit, and so are the logits before the query."""
    prefix = f"blocks.{layer}.attn"
    names = [f"{prefix}.hook_attn_scores", f"{prefix}.hook_pattern", f"{prefix}.hook_z"]
    plain_logits, plain = captured_run(bridge, original, [], names)
    _, cache_original = run_cached(bridge, original)
    _, cache_counterfactual = run_cached(bridge, counterfactual)
    plain_scores, plain_pattern, plain_z = (plain[name] for name in names)  # [batch, head, query, key] twice, [batch, query, head, d_head]
    others, other_head = [q for q in range(original.shape[1]) if q != query], 1 - head
    assert any(q > query for q in others) and position < query  # there are queries after the patched one that see the key
    for kind in ("q", "k", "v"):
        receiver = Receiver(layer, head, kind, query if kind == "q" else position, query)
        vector = pathpatch.node_input(cache_counterfactual, receiver)
        assert not torch.allclose(vector, pathpatch.node_input(cache_original, receiver), atol=1e-4)  # the patch puts in another vector
        logits, kept = captured_run(bridge, original, [(receiver, vector)], names)
        scores, pattern, z = (kept[name] for name in names)
        assert torch.equal(pattern[:, :, others], plain_pattern[:, :, others]) and torch.equal(pattern[:, other_head], plain_pattern[:, other_head])
        assert torch.equal(z[:, others], plain_z[:, others]) and torch.equal(z[:, :, other_head], plain_z[:, :, other_head])
        assert torch.equal(logits[:, :query], plain_logits[:, :query])
        assert not torch.equal(logits[:, query], plain_logits[:, query]) and not torch.equal(z[:, query, head], plain_z[:, query, head])
        if kind == "k":  # one attention score is replaced, by q . k / sqrt(d_head) with the original's query vector
            untouched = torch.ones_like(scores, dtype=torch.bool)
            untouched[:, head, query, position] = False
            assert torch.equal(scores[untouched], plain_scores[untouched])
            q_vector = cache_original[f"{prefix}.hook_q"][:, query, head]
            expected = (q_vector * vector).sum(-1) / bridge.cfg.d_head ** 0.5
            assert torch.allclose(scores[:, head, query, position], expected, atol=1e-4)
            assert not torch.allclose(scores[:, head, query, position], plain_scores[:, head, query, position], atol=1e-4)
        if kind == "v":  # the pattern is the unpatched run's; the head's output at the query moves by its weight on the position times the change of the value
            assert torch.equal(pattern, plain_pattern)
            weight = plain_pattern[:, head, query, position][:, None]
            expected = plain_z[:, query, head] + weight * (vector - cache_original[f"{prefix}.hook_v"][:, position, head])
            assert torch.allclose(z[:, query, head], expected, atol=1e-5)


def test_a_patch_reaches_one_query_only(tiny_bridge):
    pairs = sample_pairs("C1", n_pairs=4)
    original, counterfactual = (torch.as_tensor(encode([getattr(pair, which) for pair in pairs])) for which in ("verb", "adjective"))
    for layer, head, position in ((1, 0, 3), (1, 1, 5), (0, 1, 3)):
        assert_patches_reach_one_query_only(tiny_bridge, original, counterfactual, layer, head, position, query=8)


@pytest.mark.checkpoint
def test_checkpoint_a_patch_reaches_one_query_only(bridge):
    pairs = sample_pairs("C1", n_pairs=8)
    original, counterfactual = (torch.as_tensor(encode([getattr(pair, which) for pair in pairs])) for which in ("verb", "adjective"))
    for layer, head, position, query in ((2, 0, 5, 8), (2, 1, 3, 8), (3, 1, 5, 8), (1, 0, 3, 5)):
        assert_patches_reach_one_query_only(bridge, original, counterfactual, layer, head, position, query)


def assert_scores_are_the_models(bridge, ex, ids_original, ids_counterfactual, n_patched=6):
    """The score decomposition of every K receiver against ``hook_attn_scores``: the score of the original run, the
    score of a run with the key node-patched, and the change of the score in a run with one edge patched."""
    original, counterfactual = torch.as_tensor(ids_original), torch.as_tensor(ids_counterfactual)
    _, cache_original = run_cached(bridge, original)
    _, cache_counterfactual = run_cached(bridge, counterfactual)
    layers = sorted({ex.nodes[index].receiver.layer for index in ex.scores})
    _, plain = captured_run(bridge, original, [], [f"blocks.{layer}.attn.hook_attn_scores" for layer in layers])
    assert len(ex.scores) >= 8
    for index, score in ex.scores.items():
        r = ex.nodes[index].receiver
        theirs = plain[f"blocks.{r.layer}.attn.hook_attn_scores"][:, r.head, r.query, r.position].numpy()
        np.testing.assert_allclose(score.original, theirs, atol=2e-4)
    moved = sorted(ex.scores, key=lambda index: -float(np.abs(ex.scores[index].node - ex.scores[index].original).max()))[:n_patched]
    edges_checked = 0
    for index in moved:  # the K receivers whose score changes most
        score, r = ex.scores[index], ex.nodes[index].receiver
        name = f"blocks.{r.layer}.attn.hook_attn_scores"
        assert float(np.abs(score.node - score.original).max()) > 1e-3
        _, kept = captured_run(bridge, original, [(r, counterfactual_input(cache_counterfactual, r, ex.alignment))], [name])
        np.testing.assert_allclose(score.node, kept[name][:, r.head, r.query, r.position].numpy(), atol=2e-4)
        senders = senders_into(r, bridge.cfg.n_heads, moved=ex.alignment[r.position] != r.position)
        if score.senders:
            assert score.senders == tuple(sender.name for sender in senders)
            for s, sender in enumerate(senders):
                vector = edge_input(bridge, cache_original, cache_counterfactual, r, sender, ex.alignment)
                _, kept = captured_run(bridge, original, [(r, vector)], [name])
                np.testing.assert_allclose(score.change[:, s], kept[name][:, r.head, r.query, r.position].numpy() - score.original, atol=4e-4)
                edges_checked += 1
    return edges_checked


def test_the_score_decomposition_is_the_models_attention_score(tiny_bridge):
    ex, (ids_original, ids_counterfactual), _ = tiny_exploration(tiny_bridge, full=True, partial=-np.inf, max_depth=0)
    assert assert_scores_are_the_models(tiny_bridge, ex, ids_original, ids_counterfactual) >= 6


@pytest.mark.checkpoint
def test_checkpoint_the_score_decomposition_is_the_models_attention_score(bridge, c1_paths):
    pairs = sample_pairs("C1", n_pairs=16)
    ids_original, ids_counterfactual = encode([pair.verb for pair in pairs]), encode([pair.adjective for pair in pairs])
    assert assert_scores_are_the_models(bridge, c1_paths.m2, ids_original, ids_counterfactual) >= 12
    assert assert_scores_are_the_models(bridge, c1_paths.m1, ids_original, ids_counterfactual) >= 12
