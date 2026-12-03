"""Tests of grammar/constructions.py: the (s, o) constructions, the mixtures, the split rule, the stream weights."""

from __future__ import annotations

from collections import Counter

import pytest

from grammar import constructions as C
from grammar.frames import FRAMES
from grammar.structure import parse_skeleton


def test_constants() -> None:
    assert C.DEGREES == (0, 1, 2)
    assert C.TRANSITIVE_CONSTRUCTIONS == ((0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2), (2, 0), (2, 1), (2, 2))
    assert C.INTRANSITIVE_CONSTRUCTIONS == ((0, None), (1, None), (2, None))
    assert C.INTRANSITIVE_TRAINED == {0, 2} and C.INTRANSITIVE_WEIGHT == 0.10
    assert (C.TRAIN, C.INTRANSITIVE_BUCKET) == ("train", "intransitive")
    assert C.DEPTH3_SPLITS == ("rc_rc_rc_matrix_subject", "rc_rc_rc_matrix_object", "rc_rc_rc_matrix_both")
    assert C.HELD_OUT_ORDER == ((1, 1), (0, 1), (1, 0), (0, 0), (0, 2), (1, 2), (2, 0), (2, 1), (2, 2))


def test_paper_mixture() -> None:
    """Sec 3.2: trained on {(0,0), (0,2), (1,2), (2,1), (2,2)}, evaluated on {(0,1), (1,0), (1,1), (2,0)}."""
    assert C.PAPER_MIXTURE == {(0, 0), (0, 2), (1, 2), (2, 1), (2, 2)}
    assert set(C.TRANSITIVE_CONSTRUCTIONS) - C.PAPER_MIXTURE == {(0, 1), (1, 0), (1, 1), (2, 0)}
    assert C.mixture_name(C.PAPER_MIXTURE) == "00_02_12_21_22"


def test_sweep_mixtures() -> None:
    assert dict(C.SWEEP_MIXTURES) == {
        "00_22": {(0, 0), (2, 2)},
        "00_11_22": {(0, 0), (1, 1), (2, 2)},
        "00_02_12_22": {(0, 0), (2, 2), (1, 2), (0, 2)},
        "00_02_12_21_22": {(0, 0), (0, 2), (1, 2), (2, 1), (2, 2)},
        "00_02_12_20_21_22": {(0, 0), (0, 2), (1, 2), (2, 1), (2, 2), (2, 0)},
    }
    assert all(C.mixture_name(mixture) == name for name, mixture in C.SWEEP_MIXTURES.items())
    assert C.SWEEP_MIXTURES["00_02_12_21_22"] is C.PAPER_MIXTURE
    assert all((1, 0) not in m and (0, 1) not in m for m in C.SWEEP_MIXTURES.values())


def test_nesting_degree_is_depth_not_count() -> None:
    """A noun carries one relative clause at most; degree 2 is a relative clause inside a relative clause."""
    for text, degree in (("N V", 0), ("N [_ V] V", 1), ("N [N V _] V", 1), ("N [_ V N [_ V]] V", 2),
                         ("N [N [_ V N] V _] V", 2), ("N [_ V N [N [_ V] V _]] V", 3)):
        assert C.nesting_degree(parse_skeleton(text).subj) == degree
    assert C.nesting_degree(None) == 0


def test_frames_per_construction() -> None:
    """Sec 3.2: 9 transitive and 3 intransitive constructions; a degree-d noun has 1, 3, 6 shapes."""
    counts = Counter(f.construction for f in FRAMES if f.depth <= 2)
    assert counts == {(0, 0): 1, (0, 1): 3, (0, 2): 6, (1, 0): 3, (1, 1): 9, (1, 2): 18, (2, 0): 6, (2, 1): 18,
                      (2, 2): 36, (0, None): 1, (1, None): 3, (2, None): 6}
    assert set(counts) == set(C.TRANSITIVE_CONSTRUCTIONS) | set(C.INTRANSITIVE_CONSTRUCTIONS)
    assert sum(n for (_, o), n in counts.items() if o is not None) == 100
    assert sum(n for (_, o), n in counts.items() if o is None) == 10


def test_example_of_section_3_2_is_a_1_0() -> None:
    """'the dog which admires birds chases this cat': N [_ V N] V N."""
    assert C.construction_of(parse_skeleton("N [_ V N] V N")) == (1, 0)


def test_labels_and_names() -> None:
    assert [C.construction_label(c) for c in ((1, 0), (2, 2), (1, None))] == ["(1,0)", "(2,2)", "intransitive (1)"]
    assert [C.split_name(c) for c in ((1, 0), (2, 2), (1, None))] == ["subj1_obj0", "subj2_obj2", "intransitive_subj1"]


def test_split_rule_of_the_paper_mixture() -> None:
    splits = Counter(C.split_of(f.clause) for f in FRAMES)
    assert splits == {
        "train": 86,                                                    # 1 + 6 + 18 + 18 + 36 transitive, 1 + 6 intransitive
        "subj0_obj1": 3, "subj1_obj0": 3, "subj1_obj1": 9, "subj2_obj0": 6, "intransitive_subj1": 3,
        "rc_rc_rc_matrix_subject": 132, "rc_rc_rc_matrix_object": 120, "rc_rc_rc_matrix_both": 144,
    }
    for f in FRAMES:
        s, o = f.construction
        if f.depth == 3:
            assert C.split_of(f.clause) == {(True, False): "rc_rc_rc_matrix_subject", (False, True): "rc_rc_rc_matrix_object",
                                            (True, True): "rc_rc_rc_matrix_both"}[(s == 3, o == 3)]
        elif o is None:
            assert (C.split_of(f.clause) == "train") == (s in (0, 2))
        else:
            assert (C.split_of(f.clause) == "train") == ((s, o) in C.PAPER_MIXTURE)


def test_split_rule_follows_the_mixture() -> None:
    """Sec 3.2: "if the training dataset is {(0,0), (2,2)}, then the evaluation dataset has all frames of shape
    {(0,1), (1,0), (1,1), (0,2), (2,0), (2,1), (1,2)}"."""
    mixture = C.SWEEP_MIXTURES["00_22"]
    held_out = {C.split_of(f.clause, mixture) for f in FRAMES if f.depth <= 2 and f.construction[1] is not None} - {"train"}
    assert held_out == {"subj0_obj1", "subj1_obj0", "subj1_obj1", "subj0_obj2", "subj2_obj0", "subj2_obj1", "subj1_obj2"}
    assert C.split_order(mixture) == (
        "train", "subj1_obj1", "subj0_obj1", "subj1_obj0", "subj0_obj2", "subj1_obj2", "subj2_obj0", "subj2_obj1",
        "intransitive_subj1", "rc_rc_rc_matrix_subject", "rc_rc_rc_matrix_object", "rc_rc_rc_matrix_both")


def test_split_order_of_the_paper_mixture() -> None:
    assert C.split_order() == (
        "train", "subj1_obj1", "subj0_obj1", "subj1_obj0", "subj2_obj0", "intransitive_subj1",
        "rc_rc_rc_matrix_subject", "rc_rc_rc_matrix_object", "rc_rc_rc_matrix_both")


def test_stream_weights() -> None:
    """Values printed by the research code (``BUCKET_WEIGHTS``) for the five mixtures."""
    assert C.stream_weights() == {"subj0_obj0": 0.18, "subj0_obj2": 0.18, "subj1_obj2": 0.18, "subj2_obj1": 0.18,
                                  "subj2_obj2": 0.18, "intransitive": 0.1}
    assert list(C.stream_weights()) == ["subj0_obj0", "subj0_obj2", "subj1_obj2", "subj2_obj1", "subj2_obj2", "intransitive"]
    assert C.stream_weights(C.SWEEP_MIXTURES["00_22"]) == {"subj0_obj0": 0.45, "subj2_obj2": 0.45, "intransitive": 0.1}
    assert C.stream_weights(C.SWEEP_MIXTURES["00_11_22"]) == {
        "subj0_obj0": 0.3, "subj1_obj1": 0.3, "subj2_obj2": 0.3, "intransitive": 0.1}
    assert C.stream_weights(C.SWEEP_MIXTURES["00_02_12_22"]) == {
        "subj0_obj0": 0.225, "subj0_obj2": 0.225, "subj1_obj2": 0.225, "subj2_obj2": 0.225, "intransitive": 0.1}
    assert C.stream_weights(C.SWEEP_MIXTURES["00_02_12_20_21_22"]) == {
        "subj0_obj0": 0.15, "subj0_obj2": 0.15, "subj1_obj2": 0.15, "subj2_obj0": 0.15, "subj2_obj1": 0.15,
        "subj2_obj2": 0.15, "intransitive": 0.1}
    for mixture in C.SWEEP_MIXTURES.values():
        assert sum(C.stream_weights(mixture).values()) == pytest.approx(1.0)


def test_stream_bucket() -> None:
    assert C.stream_bucket(parse_skeleton("N [_ V N [_ V]] V N [_ V]")) == "subj2_obj1"
    assert C.stream_bucket(parse_skeleton("N [_ V N [_ V]] V")) == "intransitive"
