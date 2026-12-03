"""Tests of the anchor-token annotation (Sec 5, "Setup"): the three sentences of Fig 7 and every frame of depth at most 2."""

from __future__ import annotations

import hashlib
import json

import pytest

from experiments.exp2anchortokenhead.anchors import (
    BOS_TOKEN, MATRIX_VERB_TOKEN, Position, anchor_class, anchor_positions, anchor_token, annotate,
)
from experiments.exp2anchortokenhead.config import ANCHOR_CLASSES, FIG7A, FIG7B, FIG7C, SKELETONS
from experiments.exp2anchortokenhead.stimuli import INTERVENTION_FRAMES, sample
from grammar.frames import frame
from grammar.linearise import head_initial_tokens, realise

ANNOTATION_DIGEST = "deac9b391eedf884028851f37f43463ae0e170c9376555731cdf55a640f975e2"
"""sha256 over the annotation of all 110 frames under all five skeletons (18,516 positions; ``rows`` below).
Computed from the research code's ``common.annotate`` with its names mapped to this repository's: side
``english`` / ``zapanese`` -> ``head_initial`` / ``head_final``, word classes -> parts of speech, anchor classes
``subject relative clause 1 relativizer`` -> ``matrix subject relativizer 1`` and so on."""

FIG7 = (
    # panel, the sentence, the anchor position of each word (hand-checked against Sec 5 and the captions of Fig 7)
    (FIG7A, "the dog chases this cat", (0, 0, 3, 3, 3)),
    (FIG7B, "cat which drags snake who observes fox vanishes", (0, 2, 2, 2, 5, 5, 5, 8)),
    (FIG7C, "the dog which birds who fly see chases this cat", (0, 0, 3, 3, 5, 5, 3, 8, 8, 8)),
)


@pytest.mark.parametrize("panel, sentence, anchors", FIG7, ids=["fig7a", "fig7b", "fig7c"])
def test_fig7_sentences(panel, sentence, anchors):
    clause = frame(panel.frame_id).clause
    pair = realise(clause, panel.lexicalisation)
    assert " ".join(pair.head_initial) == sentence
    annotation = annotate(clause, pair)
    n = len(anchors)
    assert len(annotation) == 2 * n + 2
    assert [p.index for p in annotation] == list(range(2 * n + 2))
    assert tuple(p.anchor for p in annotation[1: n + 1]) == anchors
    assert [p.side for p in annotation] == ["<bos>"] + ["head_initial"] * n + ["<sep>"] + ["head_final"] * n


def test_fig7a_anchor_classes_and_anchor_tokens():
    clause = frame(FIG7A.frame_id).clause
    annotation = annotate(clause, realise(clause, FIG7A.lexicalisation))
    assert [p.anchor_class for p in annotation[1:6]] == ["<bos>", "<bos>", "matrix verb", "matrix verb", "matrix verb"]
    assert [p.is_anchor for p in annotation[:7]] == [False, False, False, True, False, False, False]  # only "chases"
    assert [p.part_of_speech for p in annotation[1:6]] == ["determiner", "noun", "verb", "determiner", "noun"]


def test_fig7c_see_has_the_outer_relativizer_as_anchor():
    """Sec 5: "the embedded verb 'see' attends back to the its opening anchor token relativizer 'which' rather than its closest relativizer 'who'"."""
    clause = frame(FIG7C.frame_id).clause
    pair = realise(clause, FIG7C.lexicalisation)
    annotation = annotate(clause, pair)
    words = dict(enumerate(pair.head_initial, 1))
    assert (words[3], words[5], words[7]) == ("which", "who", "see")
    assert annotation[7].anchor == 3 and annotation[7].anchor_class == "matrix subject relativizer 1"
    assert annotation[6].anchor == 5 and annotation[6].anchor_class == "matrix subject relativizer 2"  # fly


def test_head_final_words_point_at_their_head_initial_source():
    clause = frame(FIG7B.frame_id).clause
    pair = realise(clause, FIG7B.lexicalisation)
    annotation = annotate(clause, pair)
    assert " ".join(pair.head_final) == "fox observes who snake drags which cat vanishes"
    assert [p.source for p in annotation[10:]] == [7, 6, 5, 4, 3, 2, 1, 8]
    assert all(p.anchor is None and p.anchor_class is None for p in annotation[10:])
    assert all(annotation[p.source].token == p.token and annotation[p.source].part_of_speech == p.part_of_speech for p in annotation[10:])
    assert annotation[0] == Position(0, "<bos>") and annotation[9] == Position(9, "<sep>")


def test_anchor_positions():
    assert anchor_positions(sample("F002", 1).annotation) == {"<bos>": 0, "matrix verb": 2}
    assert anchor_positions(sample("F125", 1, "det").annotation) == {
        "<bos>": 0, "matrix subject relativizer 1": 3, "matrix subject relativizer 2": 7, "matrix verb": 11,
        "matrix object relativizer 1": 14, "matrix object relativizer 2": 18}
    for panel, _, anchors in FIG7:
        clause = frame(panel.frame_id).clause
        assert set(anchor_positions(annotate(clause, realise(clause, panel.lexicalisation))).values()) == set(anchors)


def test_anchor_token_rule():
    clause = frame("F125").clause  # relative clauses on both matrix nouns
    assert anchor_token(("N", "S.subj"), clause) == BOS_TOKEN == ("BOS", "")
    assert anchor_token(("ADJ", "S.subj"), clause) == BOS_TOKEN
    for token in (("V", "S"), ("ADV", "S"), ("DET", "S.obj"), ("N", "S.obj")):
        assert anchor_token(token, clause) == MATRIX_VERB_TOKEN == ("V", "S")
    for kind, path in head_initial_tokens(clause):
        anchor = anchor_token((kind, path), clause)
        if kind == "REL":
            assert anchor == (kind, path)  # a relativizer is its own anchor


def test_anchor_class_names():
    assert [anchor_class(t) for t in (("BOS", ""), ("V", "S"), ("REL", "S.subj"), ("REL", "S.subj.rc_ogap.subj"), ("REL", "S.obj"),
                                      ("REL", "S.obj.rc_sgap.obj"))] == list(ANCHOR_CLASSES)
    with pytest.raises(ValueError, match="nesting level 3"):
        anchor_class(("REL", "S.subj.rc_sgap.obj.rc_sgap.obj"))


def rows() -> list[list]:
    """The annotation of every frame and skeleton in a canonical form."""
    out = []
    for f in INTERVENTION_FRAMES:
        for skeleton in SKELETONS:
            for p in sample(f.frame_id, 1, skeleton).annotation:
                out.append([f.frame_id, skeleton, p.index, p.side, list(p.token) if p.token else None, p.part_of_speech, p.anchor,
                            p.anchor_class, p.source])
    return out


def test_annotation_of_all_frames_equals_the_research_codes():
    table = rows()
    assert len(table) == 18516
    assert hashlib.sha256(json.dumps(table, separators=(",", ":")).encode()).hexdigest() == ANNOTATION_DIGEST


def test_anchor_class_is_the_matrix_side_and_the_depth_of_the_words_clause():
    """The six classes are (subject side | verb and object side) x (0, 1, 2 relative clauses around the word)."""
    from grammar.linearise import token_clause

    seen = set()
    for f in INTERVENTION_FRAMES:
        annotation = sample(f.frame_id, 1, "full").annotation
        for p in annotation[1: (len(annotation) - 2) // 2 + 1]:
            side = "subject" if p.token[1].startswith("S.subj") else "verb and object"
            seen.add((side, token_clause(p.token, f.clause).count(".rc_"), p.anchor_class))
            assert p.anchor <= p.index  # an anchor token never follows its word
            assert annotation[p.anchor].anchor in (None, p.anchor)  # and is <bos> or its own anchor
    assert seen == {("subject", 0, "<bos>"), ("verb and object", 0, "matrix verb"),
                    ("subject", 1, "matrix subject relativizer 1"), ("subject", 2, "matrix subject relativizer 2"),
                    ("verb and object", 1, "matrix object relativizer 1"), ("verb and object", 2, "matrix object relativizer 2")}
