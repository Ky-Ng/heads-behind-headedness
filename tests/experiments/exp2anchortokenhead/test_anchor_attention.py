"""Tests of the attention of the Anchor Token Head to the anchor tokens (Sec 5, "Setup": "Each token attends to its
corresponding anchor token").

The counts of the checkpoint tests are those of the research code: with its donor bank it stored the most-attended
token of layer 1 head 0 at every head-initial word position of the donor sentences (``attr_attended_key`` next to
``attr_anchor_pos`` in ``partition_resampling/bank.npz``, rows of the bare skeleton at offset 0).
"""

from __future__ import annotations

import numpy as np
import pytest

from experiments.exp2anchortokenhead import anchor_attention
from experiments.exp2anchortokenhead.anchor_attention import ClassAttention, attention_by_class, measure_frames
from experiments.exp2anchortokenhead.config import ANCHOR_CLASSES
from experiments.exp2anchortokenhead.stimuli import sample


def uniform_to_anchor(annotation, share: float, n_sentences: int = 2) -> np.ndarray:
    """A pattern in which every head-initial word gives ``share`` to its anchor token and the rest to ``<sep>``'s column."""
    pattern = np.zeros((n_sentences, len(annotation), len(annotation)))
    for p in annotation:
        if p.anchor is not None:
            pattern[:, p.index, p.anchor] = share
    return pattern


def test_class_attention_record():
    measured = ClassAttention("F031", "matrix subject relativizer 2", 96, 90, (0.0, 0.0, 0.03, 0.96, None, None))
    assert measured.to_anchor == 0.96
    assert len(measured.to_anchor_tokens) == len(ANCHOR_CLASSES) == 6


def test_attention_by_class_groups_the_words_by_their_anchor_class():
    annotation = sample("F031", 1).annotation  # N which V N who V N V
    measured = attention_by_class("F031", uniform_to_anchor(annotation, 0.75, n_sentences=4), annotation)
    assert [m.anchor_class for m in measured] == ["<bos>", "matrix verb", "matrix subject relativizer 1", "matrix subject relativizer 2"]
    assert [m.n_positions for m in measured] == [4, 4, 12, 12]  # 4 sentences x (1, 1, 3, 3) words
    assert all(m.n_most_attended == m.n_positions and m.to_anchor == 0.75 for m in measured)
    assert all(m.frame_id == "F031" for m in measured)
    # the frame has no relative clause on the matrix object
    assert all(m.to_anchor_tokens[4:] == (None, None) for m in measured)
    # the words of the outer clause do not attend to the inner relativizer, which follows two of them
    assert measured[2].to_anchor_tokens == (0.0, 0.0, 0.75, 0.0, None, None)


def test_attention_by_class_counts_the_most_attended_token():
    annotation = sample("F002", 1).annotation  # N V N
    pattern = np.zeros((2, 8, 8))
    pattern[:, 1, 0] = 1.0                      # the subject attends to <bos>
    pattern[:, 2, 2] = 1.0                      # the verb attends to itself
    pattern[0, 3, 2], pattern[0, 3, 1] = 0.6, 0.4  # the object of sentence 0 attends mostly to the verb
    pattern[1, 3, 2], pattern[1, 3, 1] = 0.4, 0.6  # the object of sentence 1 attends mostly to the subject
    bos, verb = attention_by_class("F002", pattern, annotation)
    assert (bos.n_positions, bos.n_most_attended, bos.to_anchor) == (2, 2, 1.0)
    assert (verb.n_positions, verb.n_most_attended) == (4, 3)
    assert verb.to_anchor == pytest.approx((1.0 + 1.0 + 0.6 + 0.4) / 4)
    assert verb.to_anchor_tokens[0] == 0.0 and verb.to_anchor_tokens[2:] == (None,) * 4


@pytest.mark.checkpoint
def test_frames_without_a_stack_on_the_object_follow_the_rule(bridge):
    measured = measure_frames(bridge, ["F002", "F031", "F038"])
    assert [(m.frame_id, m.anchor_class) for m in measured] == [
        ("F002", "<bos>"), ("F002", "matrix verb"),
        ("F031", "<bos>"), ("F031", "matrix verb"), ("F031", "matrix subject relativizer 1"), ("F031", "matrix subject relativizer 2"),
        ("F038", "<bos>"), ("F038", "matrix verb"), ("F038", "matrix subject relativizer 1"), ("F038", "matrix subject relativizer 2")]
    assert [m.n_positions for m in measured] == [32, 64, 32, 32, 96, 96, 32, 64, 96, 64]  # 32 donor sentences per frame
    assert all(m.n_most_attended == m.n_positions for m in measured)
    assert all(m.to_anchor > 0.8 for m in measured)


@pytest.mark.checkpoint
def test_the_inner_clause_of_a_centre_embedded_object_stack_attends_to_the_outer_relativizer(bridge):
    """Research code's bank: in F049 the most-attended token of the 96 inner-clause positions is never their own relativizer."""
    measured = {m.anchor_class: m for m in measure_frames(bridge, ["F049", "F047"]) if m.frame_id == "F049"}
    inner, outer = measured["matrix object relativizer 2"], measured["matrix object relativizer 1"]
    assert (inner.n_positions, inner.n_most_attended) == (96, 0)
    assert (outer.n_positions, outer.n_most_attended) == (96, 96)
    own, to_outer = inner.to_anchor, inner.to_anchor_tokens[ANCHOR_CLASSES.index("matrix object relativizer 1")]
    assert own < 0.15 and to_outer > 0.85 and own + to_outer > 0.98


@pytest.mark.checkpoint
def test_the_inner_clause_of_a_right_branching_object_stack_attends_to_its_own_relativizer(bridge):
    inner = measure_frames(bridge, ["F047"])[-1]
    assert (inner.anchor_class, inner.n_positions, inner.n_most_attended) == ("matrix object relativizer 2", 96, 96)
    assert 0.6 < inner.to_anchor < 0.9


@pytest.mark.checkpoint
def test_docstring_examples_that_need_the_checkpoint(checkpoint, run_skipped_examples):
    failed, attempted = run_skipped_examples(anchor_attention)
    assert attempted >= 4 and failed == 0
