"""
Tests for the SCFG engine, using the grammars of Chiang's tutorial.
Read these top to bottom to see every class in use.
"""

import random

import pytest

# Switch to `grammar.scfg` once you have typed the reference in.
from grammar.temp_scfg import NT, SCFG, Derivation, Rule

# --------------------------------------------------------------------------- #
# Chiang rules (3)-(7): "i open the box" / "watashi wa hako wo akemasu"
# --------------------------------------------------------------------------- #

S = Rule("S", (NT("NP", 1), NT("VP", 2)), (NT("NP", 1), NT("VP", 2)), head=2)
VP = Rule("VP", (NT("V", 1), NT("NP", 2)), (NT("NP", 2), NT("V", 1)), head=1)
NP_I = Rule("NP", ("i",), ("watashi", "wa"))
NP_BOX = Rule("NP", ("the", "box"), ("hako", "wo"))
V_OPEN = Rule("V", ("open",), ("akemasu",))

TOY = SCFG([S, VP, NP_I, NP_BOX, V_OPEN], start="S")


def open_the_box() -> Derivation:
    """The derivation on Chiang p.2, built by hand."""
    return Derivation(
        S,
        {
            1: Derivation(NP_I),
            2: Derivation(VP, {1: Derivation(V_OPEN), 2: Derivation(NP_BOX)}),
        },
    )


# ---- Rule ------------------------------------------------------------------ #


def test_rule_rejects_unlinked_nt():
    with pytest.raises(ValueError):
        Rule("VP", (NT("V", 1), NT("NP", 2)), (NT("NP", 2),))


def test_rule_rejects_category_mismatch():
    # V[1] on src is linked to NP[1] on tgt
    with pytest.raises(ValueError):
        Rule("VP", (NT("V", 1), NT("NP", 2)), (NT("NP", 1), NT("V", 2)))


def test_rule_rejects_duplicate_index():
    with pytest.raises(ValueError):
        Rule("S", (NT("NP", 1), NT("NP", 1)), (NT("NP", 1), NT("NP", 1)))


def test_rule_allows_crossing_links():
    # Chiang (21): the two NPs swap
    r = Rule("S", (NT("NP", 1), "misses", NT("NP", 2)), (NT("NP", 2), "manque", "à", NT("NP", 1)))
    assert not r.is_lexical
    assert str(r) == "S -> <NP[1] misses NP[2], NP[2] manque à NP[1]>"


def test_empty_rhs_is_allowed():
    eps = Rule("Det", (), ())
    assert eps.is_lexical and str(eps) == "Det -> <ε, ε>"


# ---- Derivation ------------------------------------------------------------ #


def test_derivation_rejects_wrong_category_child():
    with pytest.raises(ValueError):
        Derivation(VP, {1: Derivation(NP_BOX)})  # slot 1 wants a V


def test_yields():
    d = open_the_box()
    assert d.is_complete()
    assert d.src_yield() == ["i", "open", "the", "box"]
    assert d.tgt_yield() == ["watashi", "wa", "hako", "wo", "akemasu"]


def test_frame_prints_open_slots():
    frame = Derivation(S, {2: Derivation(VP, {1: Derivation(V_OPEN)})})
    assert not frame.is_complete()
    assert frame.open_slots() == [NT("NP", 1)]
    assert frame.src_yield() == ["NP", "open", "NP"]
    assert frame.tgt_yield() == ["NP", "NP", "akemasu"]


def test_trees_are_the_pair_on_chiang_p2():
    d = open_the_box()
    assert d.src_tree() == ("S", [("NP", ["i"]), ("VP", [("V", ["open"]), ("NP", ["the", "box"])])])
    assert d.tgt_tree() == (
        "S",
        [("NP", ["watashi", "wa"]), ("VP", [("NP", ["hako", "wo"]), ("V", ["akemasu"])])],
    )


def test_nodes_and_depth():
    d = open_the_box()
    paths = [p for p, _ in d.nodes()]
    assert paths == [(), (1,), (2,), (2, 1), (2, 2)]
    assert d.depth() == 2


def test_alignment_spans():
    d = open_the_box()
    assert d.alignment() == [
        ("S", (0, 4), (0, 5)),
        ("NP", (0, 1), (0, 2)),  # i           <-> watashi wa
        ("VP", (1, 4), (2, 5)),  # open the box <-> hako wo akemasu
        ("V", (1, 2), (4, 5)),  # open        <-> akemasu
        ("NP", (2, 4), (2, 4)),  # the box     <-> hako wo
    ]


def test_dependencies():
    d = open_the_box()
    src, tgt = d.get_dependency_parse()
    # src: i(0) open(1) the(2) box(3); head of S is VP, head of VP is V
    assert sorted(src) == [(1, 0), (1, 2), (2, 3)]
    # tgt: watashi(0) wa(1) hako(2) wo(3) akemasu(4)
    assert sorted(tgt) == [(0, 1), (2, 3), (4, 0), (4, 2)]


# ---- SCFG ------------------------------------------------------------------ #


def test_scfg_rejects_missing_category():
    with pytest.raises(ValueError):
        SCFG([S, VP, NP_I, NP_BOX], start="S")  # no rules for V


def test_sample_is_complete_and_in_the_language():
    rng = random.Random(0)
    for _ in range(20):
        d = TOY.sample(rng)
        assert d.is_complete()
        # subject NP, then "open", then object NP (an NP may be 1 or 2 words)
        assert "open" in d.src_yield()
        assert d.tgt_yield()[-1] == "akemasu"


def test_fill_completes_a_frame_and_keeps_it():
    frame = Derivation(S, {2: Derivation(VP, {1: Derivation(V_OPEN)})})
    filled = TOY.fill(frame, random.Random(1))
    assert filled.is_complete()
    assert "open" in filled.src_yield()
    assert frame.open_slots() == [NT("NP", 1)]  # the frame itself is untouched


def test_enumerate_frames():
    # Expand only S and VP: NPs and Vs stay open, so there is exactly one frame.
    frames = list(TOY.enumerate(expand={"S", "VP"}, max_depth=3))
    assert len(frames) == 1
    assert frames[0].src_yield() == ["NP", "V", "NP"]
    assert frames[0].tgt_yield() == ["NP", "NP", "V"]

    # Expand everything: 2 NPs x 2 NPs = 4 complete sentences.
    full = list(TOY.enumerate(expand={"S", "VP", "NP", "V"}, max_depth=3))
    assert len(full) == 4 and all(d.is_complete() for d in full)


# --------------------------------------------------------------------------- #
# Chiang rules (8)-(18): recursive embedding, sentences (1) and (2)
# --------------------------------------------------------------------------- #

R = [
    Rule("S", (NT("NP", 1), NT("VP", 2)), (NT("NP", 1), NT("VP", 2)), head=2),
    Rule("VP", (NT("V", 1),), (NT("V", 1),), head=1),
    Rule("VP", (NT("V", 1), NT("SBAR", 2)), (NT("SBAR", 2), NT("V", 1)), head=1),
    Rule("SBAR", (NT("Comp", 1), NT("S", 2)), (NT("S", 2), NT("Comp", 1)), head=1),
    Rule("Comp", ("that",), ("to",)),
    Rule("NP", ("the", "boy"), ("shoonen-ga",)),
    Rule("NP", ("the", "student"), ("gakusei-ga",)),
    Rule("NP", ("the", "teacher"), ("sensei-ga",)),
    Rule("V", ("danced",), ("odotta",)),
    Rule("V", ("said",), ("itta",)),
    Rule("V", ("stated",), ("hanasita",)),
]
EMBED = SCFG(R, start="S")


def test_chiang_exercise_1():
    """Derive sentences (1) and (2) with the grammar (8)-(18)."""
    target_en = "the boy stated that the student said that the teacher danced".split()
    target_ja = "shoonen-ga gakusei-ga sensei-ga odotta to itta to hanasita".split()
    found = [
        d
        for d in EMBED.enumerate(expand={"S", "VP", "SBAR", "Comp", "NP", "V"}, max_depth=9)
        if d.src_yield() == target_en
    ]
    assert len(found) == 1
    assert found[0].tgt_yield() == target_ja


def test_sampling_terminates_on_recursive_grammar():
    rng = random.Random(0)
    for _ in range(200):
        d = EMBED.sample(rng, max_depth=6)
        assert d.is_complete()
