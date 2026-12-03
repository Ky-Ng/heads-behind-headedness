"""Tests of the swap of two relativizers' values through the Anchor Token Head (Sec 5, Fig 8).

Layouts and counts pinned here are those of the research code: ``value_transplant.{anchor_keys, key_readers,
structural_readers, same_class_donor, traded_target}`` on its own sentences, and the counts it stored for seed 42 in
``constituent_move/F031_subject.json`` and ``F039_subject.json``.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pytest
import torch

from experiments.exp2anchortokenhead import swap as swap_module
from experiments.exp2anchortokenhead.anchors import anchor_positions
from experiments.exp2anchortokenhead.config import SWAP_FRAMES
from experiments.exp2anchortokenhead.stimuli import sample_alternating
from experiments.exp2anchortokenhead.swap import (
    Moved, Score, SwapOutput, Write, anchored_words, matched_random, originals, readers, same_words_donor, score, swap_frame,
    traded_target, written_output,
)
from grammar.vocab import VOCAB
from residualpatching.headoutput import HeadActivations, read_head, run_with_head_output, written

LAYOUTS = {
    # (frame, skeleton): (positions of the two swapped relativizers, their readers, the words anchored on each)
    ("F031", "bare"): ((2, 5), ((3, 4, 6, 7, 8), (6, 7, 8)), ((3, 4), (6, 7))),
    ("F033", "bare"): ((2, 4), ((3, 5, 6, 7, 8), (5, 6, 7, 8)), ((3, 7), (5, 6))),
    ("F039", "det"): ((3, 7), ((4, 5, 6, 8, 9, 10, 11, 12, 13), (8, 9, 10, 11, 12, 13)), ((4, 5, 6), (8, 9, 10))),
    ("F047", "bare"): ((4, 7), ((5, 6, 8, 9), (8, 9)), ((5, 6), (8, 9))),
    ("F049", "adv"): ((5, 7), ((6, 8, 9, 10, 11, 12), (8, 9, 10, 11, 12)), ((6, 11, 12), (8, 9, 10))),
    ("F125", "bare"): ((2, 10), ((3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15), (11, 12, 13, 14, 15)), ((3, 4), (11, 12))),
}
"""From the research code's functions on ``sample_mixed(frame, 128, skeleton)``."""

TARGET_DIGESTS = {
    ("F031", "bare"): "b176652ec22f4df36d3e403acb6b87f89b3a39c918c887b0a16072d488668ea1",
    ("F039", "det"): "e8a9f895e54d0a869b432e7559b20929f6c7fb09967ed8ca7a1475779a4befb9",
    ("F049", "adv"): "6e0799c822c6e847b7390d1069870d88df1610da6069cda04af5045f651d4c24",
    ("F017", "full"): "77cac54a148bbcc0c120d4bddf29dec65b518d66c7b841b2465b6a382ed40fd5",
    ("F125", "bare"): "24038de6bfeaaf5c330c72d74fb9e8e8d15eb779a21c0fc7e225fcfbe58ea406",
}
"""sha256 of the int64 ids ``[128, n]`` of the research code's ``traded_target`` for the 128 drawn sentences."""


# ---------------------------------------------------------------------------------------------------------------------
# The write
# ---------------------------------------------------------------------------------------------------------------------

def synthetic_head() -> HeadActivations:
    """Two sentences of five positions with a fixed pattern, random values and their output."""
    generator = torch.Generator().manual_seed(0)
    pattern = torch.tril(torch.rand(2, 5, 5, generator=generator))
    pattern = pattern / pattern.sum(-1, keepdim=True)
    values = torch.randn(2, 5, 3, generator=generator)
    return HeadActivations(pattern, values, pattern @ values)


def test_written_output_is_the_output_with_the_value_replaced():
    """z'[q] = z[q] + A[q, k] (v_new - v[k]) is the head's output recomputed with v[k] set to v_new, for the readers only."""
    head = synthetic_head()
    new = torch.tensor([[[1.0, 2.0, 3.0]], [[-1.0, 0.0, 4.0]]])
    queries, output = written_output(head, [Write(1, (2, 4))], new)
    assert queries == (2, 4) and output.shape == (2, 2, 3)
    replaced = head.values.clone()
    replaced[:, 1] = new[:, 0]
    assert torch.allclose(output, (head.pattern @ replaced)[:, [2, 4]], atol=1e-6)
    by_formula = head.output[:, 4] + head.pattern[:, 4, 1, None] * (new[:, 0] - head.values[:, 1])
    assert torch.allclose(output[:, 1], by_formula, atol=1e-7)


def test_two_writes_add_up_at_a_shared_reader():
    head = synthetic_head()
    swapped = torch.stack([head.values[:, 3], head.values[:, 1]], dim=1)  # key 1 gets v[3], key 3 gets v[1]
    queries, output = written_output(head, [Write(1, (2, 4)), Write(3, (4,))], swapped)
    assert queries == (2, 4)
    exchanged = head.values.clone()
    exchanged[:, 1], exchanged[:, 3] = head.values[:, 3], head.values[:, 1]
    assert torch.allclose(output[:, 1], (head.pattern @ exchanged)[:, 4], atol=1e-6)   # position 4 reads both
    only_first = head.values.clone()
    only_first[:, 1] = head.values[:, 3]
    assert torch.allclose(output[:, 0], (head.pattern @ only_first)[:, 2], atol=1e-6)  # position 2 reads key 1 only


def test_writing_the_own_value_changes_nothing_and_the_cache_is_not_modified():
    head = synthetic_head()
    before = head.output.clone()
    _, output = written_output(head, [Write(1, (2, 3))], head.values[:, [1]])
    assert torch.equal(output, head.output[:, [2, 3]]) and torch.equal(head.output, before)


def test_written_output_errors():
    head = synthetic_head()
    with pytest.raises(ValueError, match="precedes its key"):
        written_output(head, [Write(3, (2,))], torch.zeros(2, 1, 3))
    with pytest.raises(ValueError, match="values has shape"):
        written_output(head, [Write(1, (2,))], torch.zeros(2, 2, 3))


# ---------------------------------------------------------------------------------------------------------------------
# Readers, donors, the traded target
# ---------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("frame_id, skeleton", LAYOUTS)
def test_layouts(frame_id, skeleton):
    annotation = sample_alternating(frame_id, 1, skeleton).annotation
    class_a, class_b = SWAP_FRAMES[frame_id]
    positions = anchor_positions(annotation)
    keys = (positions[class_a], positions[class_b])
    got = (keys, (readers(annotation, keys[0], keys), readers(annotation, keys[1], keys)),
           (anchored_words(annotation, class_a), anchored_words(annotation, class_b)))
    assert got == LAYOUTS[frame_id, skeleton]


def test_anchor_positions_of_a_frame_with_all_six_classes():
    assert anchor_positions(sample_alternating("F125", 1).annotation) == {
        "<bos>": 0, "matrix subject relativizer 1": 2, "matrix subject relativizer 2": 5, "matrix verb": 8,
        "matrix object relativizer 1": 10, "matrix object relativizer 2": 13}
    assert anchored_words(sample_alternating("F125", 1).annotation, "<bos>") == (1,)
    assert anchored_words(sample_alternating("F125", 1).annotation, "matrix verb") == (9,)


def test_same_words_donor():
    sentences = sample_alternating("F031", 8)
    assert same_words_donor(sentences.ids, (2, 5)).tolist() == [2, 3, 4, 5, 6, 7, 0, 1]
    kept = sentences.keep([True, True, False, True, True, True, True, True])  # rows 0 1 3 4 5 6 7
    assert same_words_donor(kept.ids, (2, 5)).tolist() == [3, 2, 4, 5, 6, 0, 1]
    with pytest.raises(ValueError, match="no other sentence"):
        same_words_donor(sentences.ids[:2], (2, 5))


def test_traded_target_of_the_sentence_of_fig8():
    sentences = sample_alternating("F031", 1)
    assert " ".join(sentences.tokens[0][1:9]) == "cat which drags snake who observes fox vanishes"
    assert " ".join(sentences.tokens[0][10:]) == "fox observes who snake drags which cat vanishes"
    target = traded_target(sentences, (3, 4), (6, 7))
    assert " ".join(VOCAB.decode(target[0].tolist())) == "snake drags who fox observes which cat vanishes"
    # the relativizers stay in place: the target is the translation of the sentence with the clause contents exchanged
    assert VOCAB.decode(target[0].tolist())[2] == "who" and VOCAB.decode(target[0].tolist())[5] == "which"
    assert isinstance(target, np.ndarray) and target.shape == (1, 8)
    assert torch.equal(sentences.ids, sample_alternating("F031", 1).ids)  # the ids are not modified


def test_traded_target_trades_part_of_speech_by_part_of_speech():
    sentences = sample_alternating("F033", 1)  # N which N who V N V V: outer clause (N3, V7), inner clause (V5, N6)
    source = {int(sentences.ids[0, p]): p for p in sentences.head_initial}
    assert [source[int(t)] for t in sentences.ids[0, 10:]] == [6, 5, 4, 3, 7, 2, 1, 8]
    target = traded_target(sentences, (3, 7), (5, 6))
    assert [source[int(t)] for t in target[0]] == [3, 7, 4, 6, 5, 2, 1, 8]  # nouns 3 <-> 6, verbs 7 <-> 5
    with pytest.raises(ValueError, match="parts of speech"):
        traded_target(sentences, (3,), (5,))


@pytest.mark.parametrize("frame_id, skeleton", TARGET_DIGESTS)
def test_traded_targets_equal_the_research_codes(frame_id, skeleton):
    sentences = sample_alternating(frame_id, 128, skeleton)
    class_a, class_b = SWAP_FRAMES[frame_id]
    target = traded_target(sentences, anchored_words(sentences.annotation, class_a), anchored_words(sentences.annotation, class_b))
    assert hashlib.sha256(np.ascontiguousarray(target.astype(np.int64)).tobytes()).hexdigest() == TARGET_DIGESTS[frame_id, skeleton]


# ---------------------------------------------------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------------------------------------------------

def test_score_on_hand_made_outputs():
    sentences = sample_alternating("F031", 4)
    original = sentences.ids[:, 10:].numpy()
    target = traded_target(sentences, (3, 4), (6, 7))
    decoded = np.stack([original[0],     # unchanged
                        target[1],       # complete trade
                        target[2],       # verbs traded (slots 1, 4), nouns kept (slots 0, 3)
                        target[3]])      # complete trade but for one word from outside the sentence
    decoded = decoded.copy()
    decoded[2, [0, 3]] = original[2, [0, 3]]
    decoded[3, 0] = VOCAB.id("zebra")
    assert VOCAB.id("zebra") not in sentences.ids[3].tolist()
    got = score(sentences, decoded, target)
    assert (got.n, got.unchanged, got.complete_trades) == (4, 1, 1)
    # per part of speech: two slots per sentence differ between target and original
    assert got.moved == {"noun": Moved(traded=3, kept=4, slots=8), "verb": Moved(traded=6, kept=2, slots=8)}
    assert "relativizer" not in got.moved  # the relativizers are the same in target and original


def test_score_counts_only_slots_where_the_target_differs():
    sentences = sample_alternating("F047", 2, "det")
    class_a, class_b = SWAP_FRAMES["F047"]
    target = traded_target(sentences, anchored_words(sentences.annotation, class_a), anchored_words(sentences.annotation, class_b))
    original = sentences.ids[:, len(sentences.head_initial) + 2:].numpy()
    got = score(sentences, target, target)
    assert (got.unchanged, got.complete_trades) == (0, 2)
    differing = int((target != original).sum())
    assert sum(m.slots for m in got.moved.values()) == differing == sum(m.traded for m in got.moved.values())
    assert set(got.moved) <= {"noun", "verb", "determiner"} and {"noun", "verb"} <= set(got.moved)
    same = score(sentences, original, target)
    assert (same.unchanged, same.complete_trades) == (2, 0) and all(m.kept == m.slots and m.traded == 0 for m in same.moved.values())


def test_swap_output_scores_itself():
    sentences = sample_alternating("F031", 2)
    target = traded_target(sentences, (3, 4), (6, 7))
    output = SwapOutput("F031", "bare", 10, "swap", 128, sentences, target, target)
    assert output.score == Score(2, 0, 2, {"noun": Moved(4, 0, 4), "verb": Moved(4, 0, 4)})


# ---------------------------------------------------------------------------------------------------------------------
# On the checkpoint
# ---------------------------------------------------------------------------------------------------------------------

@pytest.mark.checkpoint
def test_matched_random_has_the_swaps_effect_size(bridge):
    sentences = sample_alternating("F031", 8)
    head = read_head(bridge, sentences.ids, 1, 0)
    delta = torch.stack([head.values[:, 5] - head.values[:, 2], head.values[:, 2] - head.values[:, 5]], dim=1)
    noise = matched_random(bridge, delta, torch.Generator().manual_seed(11))
    assert noise.shape == delta.shape == (8, 2, 128)
    assert torch.allclose(written(bridge, 1, 0, noise).norm(dim=-1), written(bridge, 1, 0, delta).norm(dim=-1), rtol=1e-4)
    again = matched_random(bridge, delta, torch.Generator().manual_seed(11))
    assert torch.equal(noise, again) and not torch.allclose(noise, delta)


@pytest.mark.checkpoint
def test_the_swap_written_as_output_equals_swapping_the_values_for_the_readers(bridge):
    """For a reader, the written output is the head's output with the two relativizers' value vectors exchanged."""
    sentences = sample_alternating("F031", 8)
    head = read_head(bridge, sentences.ids, 1, 0, offset=10)
    writes = (Write(2, (3, 4, 6, 7, 8)), Write(5, (6, 7, 8)))
    queries, output = written_output(head, writes, torch.stack([head.values[:, 5], head.values[:, 2]], dim=1))
    assert queries == (3, 4, 6, 7, 8)
    exchanged = head.values.clone()
    exchanged[:, 2], exchanged[:, 5] = head.values[:, 5], head.values[:, 2]
    assert torch.allclose(output[:, 2:], (head.pattern @ exchanged)[:, [6, 7, 8]], atol=1e-4)
    # positions 3 and 4 precede the second relativizer: they read only the first write
    first_only = head.values.clone()
    first_only[:, 2] = head.values[:, 5]
    assert torch.allclose(output[:, :2], (head.pattern @ first_only)[:, [3, 4]], atol=1e-4)
    logits = run_with_head_output(bridge, sentences.ids, 1, 0, queries, output, offset=10)
    assert logits.shape == (8, 18, 271)


@pytest.mark.checkpoint
@pytest.mark.slow
def test_originals_keep_the_sentences_translated_at_every_offset(bridge):
    kept, drawn = originals(bridge, "F039", "bare")
    assert (len(kept), drawn) == (125, 128)  # research code: kept 125 of 128
    kept, drawn = originals(bridge, "F031", "bare")
    assert (len(kept), drawn) == (128, 128) and kept.tokens == sample_alternating("F031", 128).tokens


@pytest.mark.checkpoint
@pytest.mark.slow
def test_swap_of_f031_at_offsets_0_and_1(bridge):
    """Research code, ``F031_subject.json``, bare skeleton: complete trades 1 and 108 of 128; controls as pinned."""
    outputs = list(swap_frame(bridge, "F031", skeletons=("bare",), offsets=(0, 1)))
    assert [(o.offset, o.condition) for o in outputs] == [(0, "swap"), (0, "same class"), (0, "random"),
                                                          (1, "swap"), (1, "same class"), (1, "random")]
    assert all((o.frame_id, o.skeleton, o.n_drawn, len(o.sentences)) == ("F031", "bare", 128, 128) for o in outputs)
    scores = [o.score for o in outputs]
    assert [(s.complete_trades, s.unchanged) for s in scores] == [(1, 0), (0, 128), (0, 104), (108, 0), (0, 128), (0, 95)]
    assert scores[3].moved == {"noun": Moved(traded=236, kept=15, slots=256), "verb": Moved(traded=256, kept=0, slots=256)}
    assert scores[4].moved == {"noun": Moved(traded=0, kept=256, slots=256), "verb": Moved(traded=0, kept=256, slots=256)}
    assert scores[5].moved == {"noun": Moved(traded=10, kept=218, slots=256), "verb": Moved(traded=15, kept=215, slots=256)}
    # the sentence of Fig 8 is sentence 0: a doubled noun at offset 0, the traded target at offset 1
    assert " ".join(VOCAB.decode(outputs[0].decoded[0].tolist())) == "snake drags who snake observes which cat vanishes"
    assert " ".join(VOCAB.decode(outputs[3].decoded[0].tolist())) == "snake drags who fox observes which cat vanishes"
    assert (outputs[3].decoded[0] == outputs[3].target[0]).all()


@pytest.mark.checkpoint
@pytest.mark.slow
def test_docstring_examples_that_need_the_checkpoint(checkpoint, run_skipped_examples):
    failed, attempted = run_skipped_examples(swap_module)
    assert attempted >= 8 and failed == 0
