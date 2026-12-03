"""Tests of the sentences of Sec 5: the sampler reproduces the research code's sentences token for token."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest
import torch

from experiments.exp2anchortokenhead.stimuli import (
    INTERVENTION_FRAMES, Sentences, draw, sample, sample_alternating, sentences, with_relativizers,
)
from grammar.frames import FRAMES, frame
from grammar.linearise import realise
from grammar.vocab import VOCAB
from residualpatching.counterfactuals import repeats_open_class

SAMPLE_96 = {
    "F001": "894473eb954acf149d210865ebaf50209f71ba9624c38d3bdc517efc65886d43",
    "F002": "688cab61b7d5ab8388e76c22f2e411f05dfb0126fa4036bff3335da6de8e6b49",
    "F031": "1c7d1c3ed0db2f0a2e5b07fcb23bf29d97b8eb560050ecd3b9bc971743dea79c",
    "F038": "b070ef42e6a5b42c5a3a91689fa397f7b73378afd2de4d540c574eed0662a9a3",
    "F049": "7733c4d9fbbf69853481b1a7a61358abf59816acc0dc048c4850c25ff8ec9941",
    "F125": "6c5a5b4bf20bc0250c096c62042a4bdafb4ac36d378c39a22ba4fa9183e7cd31",
}
"""Frame -> sha256 of the int64 token ids ``[96, seq]`` of the research code's ``common.sample(frame, 96, "bare")``:
the 64 recipients and 32 donors of the replacement experiments. (All 110 frames were compared when this code was written.)"""

ALTERNATING_128 = {
    ("F031", "bare"): "86aa89d4a6c601889ef8bcf21334d2e30aed25c4e7c566a5df1a3ff888b0bb13",
    ("F039", "det"): "c3d4c0116a7bfebfe3cbc4fbeec4960700bc7c5af8c77eb442a9eff2756f1363",
    ("F017", "full"): "4d73dad9f561f624424eb83c283451b763462144b00c8329211d3486609a5f48",
    ("F047", "adv"): "74a6f04313662f8599df18a22297bd45962ac091df261bc27869f6f11e199067",
    ("F125", "adj"): "3e120c66158722718b014aec0c2e352219dc306275838a2bc3ce2e284ccb53a8",
}
"""(frame, skeleton) -> sha256 of the int64 token ids ``[128, seq]`` of the research code's
``value_transplant.sample_mixed(frame, 128, skeleton)``: the sentences of the swap experiment before the filter on
correct translations. (All 45 frame x skeleton combinations were compared when this code was written.)"""


def digest(ids: torch.Tensor) -> str:
    return hashlib.sha256(np.ascontiguousarray(ids.numpy().astype(np.int64)).tobytes()).hexdigest()


def test_frames():
    assert len(INTERVENTION_FRAMES) == 110  # Sec 5: "110 ... frames"
    assert sum(f.trained for f in INTERVENTION_FRAMES) == 86 and sum(not f.trained for f in INTERVENTION_FRAMES) == 24
    assert all(f.depth <= 2 for f in INTERVENTION_FRAMES)
    assert [f.frame_id for f in INTERVENTION_FRAMES][:3] == ["F001", "F002", "F003"] and INTERVENTION_FRAMES[-1].frame_id == "F140"
    assert INTERVENTION_FRAMES == FRAMES[:110] and all(f.depth == 3 for f in FRAMES[110:])


@pytest.mark.parametrize("frame_id", SAMPLE_96)
def test_sample_draws_the_research_codes_sentences(frame_id):
    assert digest(sample(frame_id, 96).ids) == SAMPLE_96[frame_id]


@pytest.mark.parametrize("frame_id, skeleton", ALTERNATING_128)
def test_sample_alternating_draws_the_research_codes_sentences(frame_id, skeleton):
    assert digest(sample_alternating(frame_id, 128, skeleton).ids) == ALTERNATING_128[frame_id, skeleton]


def test_first_sentences():
    assert " ".join(sample("F031", 1).tokens[0]) == ("<bos> cat which drags snake which observes fox vanishes <sep> "
                                                      "fox observes which snake drags which cat vanishes")
    # the sentence of Fig 7b and Fig 8 is sentence 0 of F031 once the relativizers alternate
    assert " ".join(sample_alternating("F031", 1).tokens[0][1:9]) == "cat which drags snake who observes fox vanishes"


def test_a_sample_is_a_prefix_of_a_longer_one():
    short, long = sample("F033", 5, "det"), sample("F033", 12, "det")
    assert short.tokens == long.tokens[:5] and torch.equal(short.ids, long.ids[:5])
    assert draw("F033", 5, "det") == draw("F033", 12, "det")[:5]


def test_sentences_are_distinct_and_repeat_no_open_class_word():
    for frame_id, skeleton in (("F002", "bare"), ("F031", "full"), ("F125", "adj")):
        lexicalisations = draw(frame_id, 64, skeleton)
        assert not any(repeats_open_class(lex) for lex in lexicalisations)
        assert all(noun.number == "sg" for lex in lexicalisations for noun in lex.nouns.values())
        clause = frame(frame_id).clause
        content = [tuple(w for w in realise(clause, lex).head_initial if w not in ("which", "who")) for lex in lexicalisations]
        assert len(set(content)) == 64


def test_skeletons_fill_the_optional_slots():
    lengths = {skeleton: len(sample("F033", 1, skeleton).head_initial) for skeleton in ("bare", "det", "adj", "adv", "full")}
    assert lengths == {"bare": 8, "det": 11, "adj": 11, "adv": 11, "full": 17}  # 3 nouns, 3 verbs, 2 relativizers
    parts = [p.part_of_speech for p in sample("F002", 1, "full").annotation[1:9]]
    assert parts == ["determiner", "adjective", "noun", "verb", "adverb", "determiner", "adjective", "noun"]


def test_alternating_relativizers():
    for frame_id in ("F031", "F125"):
        plain, alternating = sample(frame_id, 6), sample_alternating(frame_id, 6)
        n = len(plain.head_initial)
        relativizers = [[w for w in row[1: n + 1] if w in ("which", "who")] for row in alternating.tokens]
        pattern = ["which", "who", "which", "who"][: len(relativizers[0])]
        flipped = ["who", "which", "who", "which"][: len(relativizers[0])]
        assert relativizers == [pattern, flipped] * 3
        strip = lambda rows: [[w for w in row if w not in ("which", "who")] for row in rows]  # noqa: E731
        assert strip(alternating.tokens) == strip(plain.tokens)
    assert sample_alternating("F002", 4).tokens == sample("F002", 4).tokens  # no relative clause


def test_with_relativizers_needs_one_word_per_relative_clause():
    clause = frame("F031").clause
    lex = draw("F031", 1)[0]
    changed = with_relativizers(clause, lex, ("who", "who"))
    assert [w for w in realise(clause, changed).head_final if w in ("which", "who")] == ["who", "who"]
    assert changed.verbs == lex.verbs
    with pytest.raises(ValueError):
        with_relativizers(clause, lex, ("who",))


def test_sentences_object():
    batch = sample("F006", 5)
    assert isinstance(batch, Sentences) and len(batch) == 5
    assert batch.ids.dtype == torch.long and tuple(batch.ids.shape) == (5, 12)
    assert batch.head_initial == (1, 2, 3, 4, 5)
    assert [VOCAB.decode(row.tolist()) for row in batch.ids] == [list(row) for row in batch.tokens]
    assert all(row[0] == "<bos>" and row[6] == "<sep>" for row in batch.tokens)
    kept = batch.keep(np.array([False, True, True, False, True]))
    assert len(kept) == 3 and kept.tokens == (batch.tokens[1], batch.tokens[2], batch.tokens[4])
    assert torch.equal(kept.ids, batch.ids[[1, 2, 4]]) and kept.annotation is batch.annotation
    assert (kept.frame_id, kept.skeleton) == ("F006", "bare")


def test_mixed_layouts_are_rejected():
    with pytest.raises(ValueError, match="one layout"):
        sentences("F002", "bare", [draw("F002", 1, "bare")[0], draw("F002", 1, "det")[0]])
