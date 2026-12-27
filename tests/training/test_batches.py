"""Tests of training/batches.py: the batches of the online stream equal the research code's."""

from __future__ import annotations

import hashlib
import random

import pytest
import torch

from grammar.constructions import PAPER_MIXTURE, SWEEP_MIXTURES
from grammar.datasets import sample_training
from grammar.frames import frame
from grammar.vocab import VOCAB
from training.batches import PREFETCH_BATCHES, StepStream, batch_loader, encode, step_rng, training_batch

# sha256 over the int64 bytes of `ids` then `offsets` of the batches the research code's `make_batch` built for the
# paper's experiment (batch size 256, padded to 90): step 1 alone, and steps 1 to 20 concatenated.
BATCH_1_SHA256 = "424ec5592add1677e1a2d96bc0fb0462a9cdf70d9f7920b6ff1c8ecc8ec62808"
BATCHES_1_TO_20_SHA256 = "71a2d0afed8367c187525f59544e28694a1713a302dff6787e9be485c3d264e0"


def test_encode_on_a_hand_checked_pair() -> None:
    ids = encode(("the", "dog", "chases", "cats"), ("the", "dog", "cats", "chases"))
    the, dog, chases, cats = (VOCAB.id(word) for word in ("the", "dog", "chases", "cats"))
    assert (the, dog, chases, cats) == (196, 39, 28, 26)                 # ids of the checkpoint's tokenizer.json
    #                <bos>                     <sep>
    assert ids[:10] == [1, 196, 39, 28, 26, 2, 196, 39, 26, 28]
    assert ids[10:] == [0] * 80 and len(ids) == 90                       # right-padded with <pad> to 90


def test_encode_rejects_a_sequence_longer_than_the_padded_length() -> None:
    assert len(encode(["cats"] * 44, ["cats"] * 44)) == 90               # 44 words per side is the longest frame
    with pytest.raises(ValueError):
        encode(["cats"] * 45, ["cats"] * 45)


def test_step_rng_is_seeded_with_the_data_seed_and_the_step() -> None:
    assert step_rng(1).random() == random.Random("0:1").random()
    assert step_rng(75_000).random() == random.Random("0:75000").random()
    assert step_rng(1).random() != step_rng(2).random()


def test_batch_is_the_stream_sample_of_its_step() -> None:
    batch = training_batch(3)
    examples = sample_training(256, random.Random("0:3"))
    assert batch.step == 3 and tuple(batch.ids.shape) == (256, 90) and batch.ids.dtype == torch.long
    assert batch.offsets.tolist() == [e.offset for e in examples]
    for row, example in zip(batch.ids.tolist(), examples):
        n = len(example.head_initial)
        assert VOCAB.decode(row[:2 * n + 2]) == ["<bos>", *example.head_initial, "<sep>", *example.head_final]
        assert set(row[2 * n + 2:]) <= {0}
        assert frame(example.frame_id).trained


def test_batches_equal_the_research_code() -> None:
    sha = hashlib.sha256()
    for step in range(1, 21):
        batch = training_batch(step)
        sha.update(batch.ids.numpy().tobytes())
        sha.update(batch.offsets.numpy().tobytes())
        if step == 1:
            assert sha.hexdigest() == BATCH_1_SHA256
    assert sha.hexdigest() == BATCHES_1_TO_20_SHA256


def test_offsets_and_lengths() -> None:
    batches = [training_batch(step) for step in range(1, 9)]
    offsets = torch.cat([batch.offsets for batch in batches])
    lengths = torch.cat([(batch.ids != 0).sum(1) for batch in batches])
    assert int(offsets.min()) == 0 and int(offsets.max()) == 123        # uniform on 0..123, not "up to 100"
    assert int(lengths.max()) <= 66 and int(lengths.min()) >= 4         # longest training sequence: 66 tokens
    assert int((offsets + lengths).max()) <= 189                        # every real token has a position in the table


def test_batch_depends_on_the_mixture_and_not_on_anything_else() -> None:
    assert torch.equal(training_batch(5).ids, training_batch(5, PAPER_MIXTURE).ids)
    assert not torch.equal(training_batch(5).ids, training_batch(5, SWEEP_MIXTURES["00_22"]).ids)
    assert not torch.equal(training_batch(5).ids, training_batch(6).ids)
    assert tuple(training_batch(5, batch_size=8).ids.shape) == (8, 90)


def test_stream_yields_steps_in_order() -> None:
    assert [batch.step for batch in StepStream(4, batch_size=2)] == [1, 2, 3, 4]
    assert [batch.step for batch in StepStream(4, batch_size=2, first=3)] == [3, 4]
    assert PREFETCH_BATCHES == 4


@pytest.mark.parametrize("workers", [0, 2])
def test_loader_can_start_at_a_later_step(workers: int) -> None:
    got = list(batch_loader(6, workers=workers, first=4))
    assert [batch.step for batch in got] == [4, 5, 6]
    assert all(torch.equal(batch.ids, training_batch(batch.step).ids) for batch in got)


@pytest.mark.parametrize("workers", [0, 2])
def test_loader_batches_do_not_depend_on_the_number_of_workers(workers: int) -> None:
    got = list(batch_loader(5, workers=workers))
    assert [batch.step for batch in got] == [1, 2, 3, 4, 5]
    for batch in got:
        expected = training_batch(batch.step)
        assert torch.equal(batch.ids, expected.ids) and torch.equal(batch.offsets, expected.offsets)
