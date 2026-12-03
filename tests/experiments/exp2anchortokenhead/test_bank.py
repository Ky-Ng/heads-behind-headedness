"""Tests of the donor bank of the two replacement experiments (Sec 5)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from experiments.exp2anchortokenhead import bank as bank_module
from experiments.exp2anchortokenhead.bank import DonorBank, anchor_class_index, build_bank, class_means, donors, mean_output
from experiments.exp2anchortokenhead.config import ANCHOR_CLASSES
from experiments.exp2anchortokenhead.stimuli import INTERVENTION_FRAMES, sample
from residualpatching.headoutput import read_head


def toy_bank() -> DonorBank:
    """Three frames (indices 0, 1, 2), two classes, outputs of width 2."""
    frame = np.array([0, 0, 0, 1, 1, 2])
    anchor_class = np.array([0, 1, 1, 0, 1, 1])
    output = np.array([[1, 0], [2, 2], [4, 2], [3, 0], [6, 6], [0, 10]], dtype=np.float32)
    return DonorBank(frame, anchor_class, output, ("F001", "F002", "F003"), (1, 1, 1))


def test_mean_output_is_over_every_row():
    assert np.allclose(mean_output(toy_bank()), [16 / 6, 20 / 6])
    assert mean_output(toy_bank()).dtype == np.float32


def test_class_means_leave_the_recipients_frame_out():
    bank = toy_bank()
    assert class_means(bank, exclude_frame=0)[:2].tolist() == [[3.0, 0.0], [3.0, 8.0]]
    assert np.allclose(class_means(bank, exclude_frame=1)[:2], [[1.0, 0.0], [2.0, 14 / 3]])
    assert class_means(bank, exclude_frame=5)[:2].tolist() == [[2.0, 0.0], [3.0, 5.0]]  # no such frame: nothing left out
    means = class_means(bank, exclude_frame=0)
    assert means.shape == (len(ANCHOR_CLASSES), 2) and means.dtype == np.float32
    assert np.isnan(means[2:]).all()  # classes without a donor


def test_save_and_load(tmp_path):
    bank = toy_bank()
    path = bank.save(tmp_path / "nested" / "bank.npz")
    restored = DonorBank.load(path)
    assert path.is_file() and len(restored) == 6
    for name in ("frame", "anchor_class", "output"):
        assert np.array_equal(getattr(restored, name), getattr(bank, name)) and getattr(restored, name).dtype == getattr(bank, name).dtype
    assert (restored.frame_ids, restored.n_donors) == (bank.frame_ids, bank.n_donors)
    with pytest.raises(FileNotFoundError, match="run_donor_bank.py"):
        DonorBank.load(tmp_path / "absent.npz")


def test_anchor_class_index():
    assert anchor_class_index(sample("F002", 1)).tolist() == [0, 1, 1]                       # N V N
    assert anchor_class_index(sample("F033", 1)).tolist() == [0, 2, 2, 3, 3, 3, 2, 1]        # N which N who V N V V
    assert anchor_class_index(sample("F047", 1)).tolist() == [0, 1, 1, 4, 4, 4, 5, 5, 5]     # N V N which V N who V N
    assert anchor_class_index(sample("F002", 1, "full")).tolist() == [0, 0, 0, 1, 1, 1, 1, 1]


@pytest.mark.checkpoint
def test_donors_are_sentences_64_to_95(bridge):
    kept = donors(bridge, "F031")
    assert len(kept) == 32 and kept.tokens == sample("F031", 96).tokens[64:]


@pytest.mark.checkpoint
def test_build_bank_on_two_frames(bridge):
    bank = build_bank(bridge, ["F002", "F031"])
    assert (bank.frame_ids, bank.n_donors) == (("F002", "F031"), (32, 32))
    assert len(bank) == 32 * 3 + 32 * 8 and bank.output.shape == (352, 128) and bank.output.dtype == np.float32
    index = {f.frame_id: i for i, f in enumerate(INTERVENTION_FRAMES)}
    assert bank.frame.tolist() == [index["F002"]] * 96 + [index["F031"]] * 256
    assert bank.anchor_class.tolist() == [0, 1, 1] * 32 + [0, 2, 2, 2, 3, 3, 3, 1] * 32
    # rows are (sentence, position): row 96 + 8 * 5 + 2 is sentence 5 of F031's donors, word position 3
    sentences = donors(bridge, "F031")
    output = read_head(bridge, sentences.ids, 1, 0).output
    assert torch.equal(torch.from_numpy(bank.output[96 + 8 * 5 + 2]), output[5, 3])
    assert np.array_equal(bank.output[96:].reshape(32, 8, 128), output[:, 1:9].numpy())


@pytest.mark.checkpoint
@pytest.mark.slow
def test_the_papers_bank(bank_path):
    """Row counts per anchor class as in the research code's bank (its rows of the bare skeleton at offset 0, head-initial side)."""
    bank = DonorBank.load(bank_path)
    assert len(bank) == 38464 and bank.output.shape == (38464, 128)
    assert bank.frame_ids == tuple(f.frame_id for f in INTERVENTION_FRAMES) and bank.n_donors == (32,) * 110
    assert np.bincount(bank.anchor_class).tolist() == [3520, 6720, 9152, 5632, 8320, 5120]
    assert (np.diff(bank.frame) >= 0).all() and len(set(bank.frame.tolist())) == 110
    assert not np.isnan(class_means(bank, exclude_frame=0)).any()
    assert bank_path.stat().st_size < 25_000_000


@pytest.mark.checkpoint
def test_docstring_examples_that_need_the_checkpoint(checkpoint, run_skipped_examples):
    failed, attempted = run_skipped_examples(bank_module)
    assert attempted >= 4 and failed == 0
