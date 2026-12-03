"""Tests of grammar/rules.py: Tables 1 and 4 of the paper, asserted literally."""

from __future__ import annotations

from grammar.rules import TABLE_1, TABLE_4

# Paper Table 4, row by row: left-hand side, English, Zapanese, description.
PAPER_TABLE_4 = [
    ("S", "DP1 V_dp Adv? DP2", "DP1 DP2 Adv? V_dp", "transitive"),
    ("S", "DP V_in Adv?", "DP Adv? V_in", "intransitive"),
    ("DP", "Det? Adj? N", "Det? Adj? N", "noun phrase"),
    ("DP", "Det? Adj? N REL RC", "Det? RC REL Adj? N", "relative clause"),
    ("RC", "V_in Adv?", "Adv? V_in", "subject gap, intransitive"),
    ("RC", "V_dp Adv? DP", "DP Adv? V_dp", "subject gap, transitive"),
    ("RC", "DP V_dp Adv?", "DP Adv? V_dp", "object gap"),
    ("REL", "which | who", "which | who", "relativizer"),
]
# Paper Table 1, row by row.
PAPER_TABLE_1 = [
    ("S", "DP1 V_dp DP2", "DP1 DP2 V_dp", "transitive"),
    ("S", "DP V_in", "DP V_in", "intransitive"),
    ("DP", "Det? N", "Det? N", "noun phrase"),
    ("DP", "Det? N REL RC", "Det? RC REL N", "relative clause"),
    ("RC", "V_in", "V_in", "subject gap"),
    ("RC", "V_dp DP", "DP V_dp", "subject gap"),
    ("RC", "DP V_dp", "DP V_dp", "object gap"),
    ("REL", "which | who", "which | who", "relativizer"),
]


def as_rows(table: tuple) -> list[tuple[str, str, str, str]]:
    return [(r.lhs, " ".join(r.head_initial), " ".join(r.head_final), r.description) for r in table]


def test_table_4_equals_the_paper() -> None:
    assert as_rows(TABLE_4) == PAPER_TABLE_4


def test_table_1_equals_the_paper() -> None:
    assert as_rows(TABLE_1) == PAPER_TABLE_1


def test_head_final_side_permutes_the_head_initial_side() -> None:
    for table in (TABLE_1, TABLE_4):
        for rule in table:
            assert sorted(rule.head_initial) == sorted(rule.head_final), rule


def test_subject_gap_and_object_gap_collapse_on_the_head_final_side() -> None:
    """App. A: without case markers both transitive relative clauses are ``DP Adv? V_dp`` in Zapanese."""
    subject_gap, object_gap = TABLE_4[5], TABLE_4[6]
    assert subject_gap.head_initial != object_gap.head_initial
    assert subject_gap.head_final == object_gap.head_final == ("DP", "Adv?", "V_dp")
