"""Tests of grammar/frames.py: the frame table, splits, stream buckets, head-final twins."""

from __future__ import annotations

from collections import Counter

import pytest

from grammar.constructions import PAPER_MIXTURE, SWEEP_MIXTURES, TRAIN, split_of
from grammar.frame_ids import FRAME_SKELETONS
from grammar.frames import FRAMES, Frame, frame, frames_by_split, head_final_twins, stream_buckets
from grammar.structure import describe, skeleton


def test_table_size() -> None:
    assert len(FRAMES) == 506 and [f.frame_id for f in FRAMES] == list(FRAME_SKELETONS)
    assert Counter(f.depth for f in FRAMES) == {0: 2, 1: 18, 2: 90, 3: 396}
    assert sum(f.depth <= 2 for f in FRAMES) == 110
    assert all(skeleton(f.clause) == FRAME_SKELETONS[f.frame_id] for f in FRAMES)


def test_frames_named_in_the_paper_assets() -> None:
    """Id, construction, split under the paper's mixture, and clause path, as in the research code's frames.csv."""
    expected = {
        "F001": ((0, None), "train", "S:V_in"),
        "F002": ((0, 0), "train", "S:V_dp"),
        "F006": ((1, 0), "subj1_obj0", "S:V_dp, S.subj.rc_sgap:V_in"),
        "F007": ((1, 0), "subj1_obj0", "S:V_dp, S.subj.rc_sgap:V_dp"),
        "F008": ((1, 0), "subj1_obj0", "S:V_dp, S.subj.rc_ogap:V_dp"),
        "F031": ((2, None), "train", "S:V_in, S.subj.rc_sgap:V_dp, S.subj.rc_sgap.obj.rc_sgap:V_dp"),
        "F033": ((2, None), "train", "S:V_in, S.subj.rc_ogap:V_dp, S.subj.rc_ogap.subj.rc_sgap:V_dp"),
        "F037": ((2, 0), "subj2_obj0", "S:V_dp, S.subj.rc_sgap:V_dp, S.subj.rc_sgap.obj.rc_sgap:V_in"),
        "F038": ((2, 0), "subj2_obj0", "S:V_dp, S.subj.rc_ogap:V_dp, S.subj.rc_ogap.subj.rc_sgap:V_in"),
    }
    for frame_id, (construction, split, path) in expected.items():
        f = frame(frame_id)
        assert (f.construction, f.split, describe(f.clause)) == (construction, split, path)
        assert f.trained == (split == "train")


def test_ids_of_each_construction() -> None:
    def ids(construction: tuple) -> list[int]:
        return [int(f.frame_id[1:]) for f in FRAMES if f.depth <= 2 and f.construction == construction]

    assert ids((0, 0)) == [2] and ids((0, None)) == [1]
    assert ids((1, None)) == [3, 4, 5] and ids((1, 0)) == [6, 7, 8] and ids((0, 1)) == [9, 10, 11]
    assert ids((1, 1)) == list(range(12, 21)) and ids((2, None)) == list(range(29, 35))
    assert ids((2, 0)) == list(range(37, 43)) and ids((0, 2)) == list(range(45, 51))
    assert ids((1, 2)) == [*range(53, 59), *range(79, 91)] and ids((2, 1)) == list(range(61, 79))
    assert ids((2, 2)) == [*range(101, 113), *range(117, 141)]


def test_unknown_id() -> None:
    with pytest.raises(KeyError):
        frame("F021")           # a complement-clause tree of the research table; not a frame of the paper


def test_frames_by_split() -> None:
    by_split = frames_by_split()
    assert {split: len(fs) for split, fs in by_split.items()} == {
        "train": 86, "subj1_obj1": 9, "subj0_obj1": 3, "subj1_obj0": 3, "subj2_obj0": 6, "intransitive_subj1": 3,
        "rc_rc_rc_matrix_subject": 132, "rc_rc_rc_matrix_object": 120, "rc_rc_rc_matrix_both": 144}
    assert sorted(f.frame_id for fs in by_split.values() for f in fs) == sorted(FRAME_SKELETONS)
    assert sum(len(fs) for split, fs in by_split.items() if split.startswith(("subj", "intransitive"))) == 24
    assert {split: len(fs) for split, fs in frames_by_split(SWEEP_MIXTURES["00_22"]).items()
            if not split.startswith("rc_rc_rc")} == {
        "train": 44, "subj1_obj1": 9, "subj0_obj1": 3, "subj1_obj0": 3, "subj0_obj2": 6, "subj1_obj2": 18,
        "subj2_obj0": 6, "subj2_obj1": 18, "intransitive_subj1": 3}


def test_stream_buckets() -> None:
    buckets = stream_buckets()
    assert {bucket: len(fs) for bucket, fs in buckets.items()} == {
        "subj0_obj0": 1, "subj0_obj2": 6, "subj1_obj2": 18, "subj2_obj1": 18, "subj2_obj2": 36, "intransitive": 7}
    assert [f.frame_id for f in buckets["intransitive"]] == ["F001", "F029", "F030", "F031", "F032", "F033", "F034"]
    assert [f.frame_id for fs in buckets.values() for f in fs].count("F002") == 1
    assert sorted(f.frame_id for fs in buckets.values() for f in fs) == [f.frame_id for f in frames_by_split()["train"]]
    assert {b: len(fs) for b, fs in stream_buckets(SWEEP_MIXTURES["00_22"]).items()} == {
        "subj0_obj0": 1, "subj2_obj2": 36, "intransitive": 7}


def test_longest_sequences() -> None:
    """The longest sequence of any frame has 90 tokens (depth 3), of a training frame 66 (a (2,2) frame)."""
    assert frame("F001").longest_sequence == 12 and frame("F002").longest_sequence == 18
    assert max(f.longest_sequence for f in FRAMES) == 90
    assert max(f.longest_sequence for f in FRAMES if f.depth <= 2) == 66
    assert max(f.longest_sequence for f in frames_by_split(PAPER_MIXTURE)["train"]) == 66


def test_head_final_twins() -> None:
    """App. A: frames that differ only in the gap type of transitive relative clauses share a head-final order."""
    assert head_final_twins("F007") == ("F008",) and head_final_twins("F008") == ("F007",)
    assert head_final_twins("F031") == ("F032", "F033", "F034")
    assert head_final_twins("F037") == ("F038",)
    assert head_final_twins("F002") == head_final_twins("F006") == ()
    assert frame("F031").bare_example[1] == frame("F033").bare_example[1]
    assert frame("F031").bare_example[0] != frame("F033").bare_example[0]
    assert len({f.bare_example[0] for f in FRAMES}) == 506             # head-initial sides are all distinct


def test_frame_is_a_tree_not_a_modification_pattern() -> None:
    assert [f.name for f in Frame.__dataclass_fields__.values()] == ["frame_id", "clause"]


def test_split_and_trained_are_values_of_the_paper_mixture() -> None:
    """``frame.split == TRAIN`` and ``if frame.trained`` must work as written: both are properties, not methods."""
    assert isinstance(Frame.split, property) and isinstance(Frame.trained, property)
    assert [f.split == TRAIN for f in (frame("F002"), frame("F006"))] == [True, False]
    assert [f.trained for f in (frame("F002"), frame("F006"))] == [True, False]
    assert sum(f.split == TRAIN for f in FRAMES[:110]) == sum(f.trained for f in FRAMES[:110]) == 86
    assert all(f.split == split_of(f.clause, PAPER_MIXTURE) for f in FRAMES)
    assert [sum(f.trained == flag for f in FRAMES[:110]) for flag in (False, True)] == [24, 86]
    assert not any(f.trained for f in FRAMES[110:])                    # depth-3 frames are never trained
    # another mixture goes through constructions.split_of
    assert split_of(frame("F045").clause, SWEEP_MIXTURES["00_22"]) == "subj0_obj2" and frame("F045").split == "train"
