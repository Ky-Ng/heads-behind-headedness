"""Tests of grammar/structure.py: the clause-tree types, skeletons and paths."""

from __future__ import annotations

import pytest

from grammar.frame_ids import FRAME_SKELETONS
from grammar.structure import (
    MATRIX, OBJECT_GAP, SUBJECT_GAP, V_DP, V_IN, Clause, Noun, clause_paths, describe, noun_paths, parse_skeleton,
    skeleton,
)


def test_constants() -> None:
    assert (V_IN, V_DP, SUBJECT_GAP, OBJECT_GAP, MATRIX) == ("V_in", "V_dp", "rc_sgap", "rc_ogap", "S")


def test_three_kinds_of_relative_clause() -> None:
    """Table 4: subject gap intransitive, subject gap transitive, object gap."""
    assert Clause(V_IN).gap == SUBJECT_GAP
    assert Clause(V_DP, None, Noun()).gap == SUBJECT_GAP
    assert Clause(V_DP, Noun(), None).gap == OBJECT_GAP
    assert Clause(V_IN, Noun()).gap is None and Clause(V_DP, Noun(), Noun()).gap is None


def test_ill_formed_trees_are_rejected() -> None:
    with pytest.raises(ValueError):
        Clause("V_cp", Noun())                      # no complement-taking verbs in the paper's grammar
    with pytest.raises(ValueError):
        Clause(V_IN, Noun(), Noun())                # an intransitive verb has no object
    with pytest.raises(ValueError):
        Clause(V_DP)                                # two gaps
    with pytest.raises(ValueError):
        Noun(Clause(V_DP, Noun(), Noun()))          # a relative clause needs a gap
    with pytest.raises(ValueError):
        Noun(Clause(V_IN, Noun()))


def test_a_noun_carries_at_most_one_relative_clause() -> None:
    assert [f.name for f in Noun.__dataclass_fields__.values()] == ["rc"]


def test_depth_is_the_nesting_of_relative_clauses() -> None:
    assert parse_skeleton("N V N").depth() == 0
    assert parse_skeleton("N [_ V] V N [N V _]").depth() == 1
    assert parse_skeleton("N [_ V N [_ V]] V").depth() == 2
    assert parse_skeleton("N V N [N [N [_ V] V _] V _]").depth() == 3


def test_paths() -> None:
    tree = parse_skeleton("N [N [_ V N] V _] V N [_ V]")
    assert [(p, c.vclass) for p, c in clause_paths(tree)] == [
        ("S", "V_dp"), ("S.subj.rc_ogap", "V_dp"), ("S.subj.rc_ogap.subj.rc_sgap", "V_dp"), ("S.obj.rc_sgap", "V_in")]
    assert [p for p, _ in noun_paths(tree)] == [
        "S.subj", "S.subj.rc_ogap.subj", "S.subj.rc_ogap.subj.rc_sgap.obj", "S.obj"]
    assert describe(tree) == "S:V_dp, S.subj.rc_ogap:V_dp, S.subj.rc_ogap.subj.rc_sgap:V_dp, S.obj.rc_sgap:V_in"


def test_skeleton_round_trip_for_every_frame() -> None:
    for text in FRAME_SKELETONS.values():
        assert skeleton(parse_skeleton(text)) == text


@pytest.mark.parametrize("text", ["", "N", "V", "N V N N", "N [_ V", "N [_ V]] V", "_ V _", "N [N V N] V", "X V"])
def test_malformed_skeletons_are_rejected(text: str) -> None:
    with pytest.raises(ValueError):
        parse_skeleton(text)
