"""Tests of grammar/frame_ids.py: the frozen ids against an independent enumeration and against the research code."""

from __future__ import annotations

import hashlib
import re

from grammar.frame_ids import FRAME_SKELETONS
from grammar.structure import V_DP, V_IN, Clause, Noun, clause_paths, describe, parse_skeleton, skeleton

# sha256 of "\n".join(f"{frame_id}\t{clause_path}") over the 506 frames in id order, where frame_id and
# clause_path are the research code's `labelled_frames()` (the `frame_id` and `clause_path` columns of its
# frames.csv), e.g. "F007\tS:V_dp, S.subj.rc_sgap:V_dp".
FRAME_IDS_SHA256 = "61467ca1c13e6016380b87091d5148c26c448f248e67395271cbdf5691b2f999"


def nouns(budget: int) -> list[Noun]:
    """Every noun whose relative clauses nest at most ``budget`` deep (an enumeration independent of frame_ids.py)."""
    out = [Noun()]
    if budget >= 1:
        out += [Noun(Clause(V_IN))]                                             # subject gap, intransitive
        out += [Noun(Clause(V_DP, None, obj)) for obj in nouns(budget - 1)]     # subject gap, transitive
        out += [Noun(Clause(V_DP, subj, None)) for subj in nouns(budget - 1)]   # object gap
    return out


def sentences(budget: int) -> list[Clause]:
    """Every sentence tree whose relative clauses nest at most ``budget`` deep."""
    intransitive = [Clause(V_IN, subj) for subj in nouns(budget)]
    transitive = [Clause(V_DP, subj, obj) for subj in nouns(budget) for obj in nouns(budget)]
    return intransitive + transitive


def test_ids_equal_the_research_code() -> None:
    lines = [f"{frame_id}\t{describe(parse_skeleton(text))}" for frame_id, text in FRAME_SKELETONS.items()]
    assert hashlib.sha256("\n".join(lines).encode()).hexdigest() == FRAME_IDS_SHA256


def test_depth_2_frames_are_exactly_the_enumerated_trees() -> None:
    frozen = [text for text in FRAME_SKELETONS.values() if parse_skeleton(text).depth() <= 2]
    enumerated = [skeleton(tree) for tree in sentences(2)]
    assert len(frozen) == len(enumerated) == len(set(enumerated)) == 110
    assert set(frozen) == set(enumerated)


def test_all_frames_are_exactly_the_enumerated_trees_of_depth_3() -> None:
    enumerated = [skeleton(tree) for tree in sentences(3)]
    assert len(FRAME_SKELETONS) == len(enumerated) == len(set(enumerated)) == 506
    assert set(FRAME_SKELETONS.values()) == set(enumerated)
    assert sum(parse_skeleton(text).depth() == 3 for text in FRAME_SKELETONS.values()) == 396


def test_id_ranges() -> None:
    """The holes are where the complement-clause trees of the research table were (frame_ids.py docstring)."""
    numbers = [int(frame_id[1:]) for frame_id in FRAME_SKELETONS]
    assert all(frame_id == f"F{n:03d}" for frame_id, n in zip(FRAME_SKELETONS, numbers))
    runs, start = [], numbers[0]
    for previous, n in zip(numbers, numbers[1:] + [None]):
        if n != previous + 1:
            runs.append((start, previous))
            start = n
    assert runs == [(1, 20), (29, 34), (37, 42), (45, 50), (53, 58), (61, 90), (101, 112), (117, 140), (493, 888)]
    assert [n for n in numbers if n <= 140] == numbers[:110]            # depth <= 2 first, then depth 3
    assert all(parse_skeleton(text).depth() <= 2 for text in list(FRAME_SKELETONS.values())[:110])


def research_order_key(tree: Clause) -> tuple:
    """The sort key of the research table, restricted to trees without complement clauses: depth, verb class of
    the matrix clause (V_in before V_dp), number of embedded clauses, structure with gap types erased, structure.
    Slots rank subj < obj and gap types subject gap < object gap."""
    key = describe(tree)
    for old, new in (("V_in", "V0"), ("V_dp", "V1"), ("rc_sgap", "r0"), ("rc_ogap", "r1"), ("subj", "a"), ("obj", "b")):
        key = key.replace(old, new)
    # under a subject gap the remaining noun is the object, under an object gap the subject: the same noun in Zapanese
    gapless = re.sub(r"r[01](\.[ab])?", lambda m: "r.n" if m.group(1) else "r", key)
    return (tree.depth(), key[2:4], len(clause_paths(tree)) - 1, gapless, key)


def test_ids_increase_in_the_order_of_the_research_table() -> None:
    trees = [parse_skeleton(text) for text in FRAME_SKELETONS.values()]
    assert sorted(trees, key=research_order_key) == trees
    assert len({research_order_key(tree) for tree in trees}) == 506
