"""Tests of the two replacement experiments of Sec 5: one mean for every position, six class means.

The per-frame counts pinned here are those of the research code's stored runs for seed 42
(``partition_resampling``, conditions ``L1H0|english|all|mean|same`` of experiment ``english`` and
``L1H0|english|all|centroid:clause|same`` of experiment ``english_extra``; 64 recipients per frame).
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from experiments.exp2anchortokenhead import replacement as replacement_module
from experiments.exp2anchortokenhead.bank import DonorBank, mean_output
from experiments.exp2anchortokenhead.replacement import FrameCount, class_mean, exact_match, one_mean, recipients, replace_in_frames
from experiments.exp2anchortokenhead.stimuli import INTERVENTION_FRAMES, sample
from residualpatching.headoutput import read_head, translate_with_head_output

ONE_MEAN = {"F002": 64, "F006": 64, "F031": 64, "F039": 64, "F047": 0, "F049": 0, "F125": 52}
"""Frame -> recipients still translated exactly with one mean at every position (research code's stored run)."""

CLASS_MEAN = {"F002": 64, "F006": 64, "F031": 64, "F047": 64, "F049": 64, "F125": 64, "F130": 63}
"""Frame -> recipients still translated exactly with the six class means (research code's stored run).
F130 holds the only sentence of all 7,040 that is lost."""


def toy_bank() -> DonorBank:
    """Rows of F001 (index 0), F002 (index 1) and F031: classes <bos>, matrix verb, subject relativizer 1 and 2."""
    index = [f.frame_id for f in INTERVENTION_FRAMES].index("F031")
    frame = np.array([0, 0, 1, 1, index, index, index, index])
    anchor_class = np.array([0, 1, 0, 1, 0, 1, 2, 3])
    output = np.array([[1, 1], [2, 2], [30, 30], [40, 40], [5, 5], [6, 6], [7, 7], [8, 8]], dtype=np.float32)
    return DonorBank(frame, anchor_class, output, ("F001", "F002", "F031"), (1, 1, 1))


def test_one_mean_is_the_same_vector_everywhere():
    bank = toy_bank()
    vectors = one_mean(bank, sample("F031", 3))
    assert vectors.shape == (8, 2) and vectors.dtype == np.float32
    assert (vectors == mean_output(bank)).all() and np.allclose(vectors[0], [99 / 8, 99 / 8])


def test_class_mean_uses_the_other_frames_and_the_words_class():
    bank = toy_bank()
    assert class_mean(bank, sample("F002", 3)).tolist() == [[3.0, 3.0], [4.0, 4.0], [4.0, 4.0]]   # F002 is N V N; its own rows 30, 40 left out
    assert class_mean(bank, sample("F001", 3)).tolist() == [[17.5, 17.5], [23.0, 23.0]]             # F001 is N V
    with pytest.raises(ValueError, match="F031"):
        class_mean(bank, sample("F031", 3))  # no relativizer row outside F031


def test_frame_count():
    count = FrameCount("F006", "(1,0)", False, 64, 64, 60)
    assert (count.frame_id, count.construction, count.trained, count.n_drawn, count.n_recipients, count.n_correct) == \
        ("F006", "(1,0)", False, 64, 64, 60)


@pytest.mark.checkpoint
def test_recipients_are_the_first_64_sentences(bridge):
    kept, drawn = recipients(bridge, "F033")
    assert drawn == 64 and len(kept) == 64 and kept.tokens == sample("F033", 64).tokens


@pytest.mark.checkpoint
def test_the_own_output_is_an_exact_match_and_the_score_is_greedy_decoding(bridge):
    sentences = sample("F047", 16)
    own = read_head(bridge, sentences.ids, 1, 0).output[:, list(sentences.head_initial)]
    for row in range(2):  # exact_match writes one vector per position to every sentence: use one sentence at a time
        one = sentences.keep(np.arange(16) == row)
        assert exact_match(bridge, one, own[row].numpy()).tolist() == [True]
    vectors = own.mean(0).numpy()  # the mean over 16 sentences at each position: breaks some, keeps others
    one_pass = exact_match(bridge, sentences, vectors)
    output = torch.from_numpy(vectors)[None].expand(16, -1, -1)
    decoded = translate_with_head_output(bridge, sentences.ids, 1, 0, sentences.head_initial, output)
    assert (one_pass == (decoded == sentences.ids[:, len(sentences.head_initial) + 2:]).all(-1).numpy()).all()


@pytest.mark.checkpoint
@pytest.mark.slow
def test_one_mean_counts(bridge, bank_path):
    bank = DonorBank.load(bank_path)
    counts = replace_in_frames(bridge, bank, one_mean, list(ONE_MEAN))
    assert {c.frame_id: c.n_correct for c in counts} == ONE_MEAN
    assert all((c.n_drawn, c.n_recipients) == (64, 64) for c in counts)
    assert [(c.frame_id, c.construction, c.trained) for c in counts][:4] == [
        ("F002", "(0,0)", True), ("F006", "(1,0)", False), ("F031", "intransitive (2)", True), ("F039", "(2,0)", False)]


@pytest.mark.checkpoint
@pytest.mark.slow
def test_class_mean_counts(bridge, bank_path):
    bank = DonorBank.load(bank_path)
    counts = replace_in_frames(bridge, bank, class_mean, list(CLASS_MEAN))
    assert {c.frame_id: c.n_correct for c in counts} == CLASS_MEAN


@pytest.mark.checkpoint
def test_docstring_examples_that_need_the_checkpoint(checkpoint, run_skipped_examples):
    failed, attempted = run_skipped_examples(replacement_module)
    assert attempted >= 8 and failed == 0
