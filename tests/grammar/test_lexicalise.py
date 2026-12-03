"""Tests of grammar/lexicalise.py: the order of random draws, agreement, rates, word forms."""

from __future__ import annotations

import random

from grammar import lexicon
from grammar.frames import FRAMES, frame
from grammar.lexicalise import (
    RATES, Lexicalisation, NounSlot, Rates, VerbSlot, bare_example, controller_of, lexicalise, noun_form,
    verb_form,
)
from grammar.linearise import realise
from grammar.structure import clause_paths, noun_paths, parse_skeleton

# sha256 of the canonical JSON (conftest.sha256_json) of 80 lexicalisations made by the research code's
# `lexicalise(tree, <its lexicon object, the words of Table 3>, random.Random(f"patching:{frame_id}:{i}"), rates)`:
# frames F002, F006, F007, F031, F038 (in this order), for each the rates (plural 0, det 1, adj 0, adv 0) and
# then (plural 0.5, det 1, adj 1, adv 1), for each i = 0..7. These are the seeds of the patching experiments
# (Sec 3.3). One entry: {"frame_id", "rates": [plural, det, adj, adv], "i",
# "nouns": {path: [lemma, number, det, adj, rel]}, "verbs": {path: [lemma, adv, controller]},
# "english": [words], "zapanese": [words]}.
PATCHING_DRAWS_SHA256 = "95d17eec9c21e613acdfc9cf735b940c1ac5aaf3ce78cdf60993527195f791f3"
PATCHING_FRAMES = ("F002", "F006", "F007", "F031", "F038")
PATCHING_RATES = (Rates(plural=0.0, det=1.0, adj=0.0, adv=0.0), Rates(plural=0.5, det=1.0, adj=1.0, adv=1.0))


def test_constants() -> None:
    assert RATES == Rates(plural=0.5, det=0.75, adj=0.5, adv=0.5)       # Table 3 caption


def test_patching_seed_draws_equal_the_research_code(sha256_json) -> None:
    draws = []
    for frame_id in PATCHING_FRAMES:
        tree = frame(frame_id).clause
        for rates in PATCHING_RATES:
            for i in range(8):
                lex = lexicalise(tree, random.Random(f"patching:{frame_id}:{i}"), rates)
                pair = realise(tree, lex)
                draws.append({
                    "frame_id": frame_id, "rates": [rates.plural, rates.det, rates.adj, rates.adv], "i": i,
                    "nouns": {p: [s.lemma, s.number, s.det, s.adj, s.rel] for p, s in lex.nouns.items()},
                    "verbs": {p: [s.lemma, s.adv, s.controller] for p, s in lex.verbs.items()},
                    "english": pair.head_initial, "zapanese": pair.head_final,
                })
    assert len(draws) == 80
    assert sha256_json(draws) == PATCHING_DRAWS_SHA256


def test_first_patching_draws_literally() -> None:
    """Draw 0 of F002 and F007 under both patching rates, as produced by the research code (the same dump as above)."""
    def draw(frame_id: str, rates: Rates) -> tuple[str, str]:
        tree = frame(frame_id).clause
        return realise(tree, lexicalise(tree, random.Random(f"patching:{frame_id}:0"), rates)).strings()

    assert draw("F002", PATCHING_RATES[0]) == ("this cat rescues every vulture", "this cat every vulture rescues")
    assert draw("F002", PATCHING_RATES[1]) == ("these vain snakes rescue calmly every angry vulture",
                                               "these vain snakes every angry vulture calmly rescue")
    assert draw("F007", PATCHING_RATES[0]) == ("the elephant which rescues the xerus sees this bird",
                                               "the the xerus rescues which elephant this bird sees")
    assert draw("F007", PATCHING_RATES[1]) == (
        "those jolly birds who warn yearly the gentle horse see eagerly every mean owl",
        "those the gentle horse yearly warn who jolly birds every mean owl eagerly see")


def test_order_of_random_draws() -> None:
    """Replay the documented draw order by hand for one tree with every optional choice possible."""
    tree = parse_skeleton("N [N V _] V N")
    rng = random.Random(12345)
    expected_nouns, expected_verbs = {}, {}

    def noun(path: str, has_rc: bool) -> None:
        lemma = rng.choice(lexicon.NOUNS)[0]
        number = "pl" if rng.random() < 0.5 else "sg"
        det = rng.choice(lexicon.DETERMINERS[number]) if rng.random() < 0.75 else None
        adj = rng.choice(lexicon.ADJECTIVES) if rng.random() < 0.5 else None
        rel = rng.choice(lexicon.RELATIVIZERS) if has_rc else None
        expected_nouns[path] = NounSlot(lemma, number, det, adj, rel)

    def verb(path: str, verbs: tuple, controller: str) -> None:
        lemma = rng.choice(verbs)[0]
        adv = rng.choice(lexicon.ADVERBS) if rng.random() < 0.5 else None
        expected_verbs[path] = VerbSlot(lemma, adv, controller)

    verb("S", lexicon.V_DP_VERBS, "S.subj")                                 # matrix verb and adverb first
    noun("S.subj", True)                                                    # then the subject ...
    verb("S.subj.rc_ogap", lexicon.V_DP_VERBS, "S.subj.rc_ogap.subj")       # ... and at once its relative clause
    noun("S.subj.rc_ogap.subj", False)
    noun("S.obj", False)                                                    # the object last
    assert lexicalise(tree, random.Random(12345)) == Lexicalisation(expected_nouns, expected_verbs)


def test_gap_types_do_not_change_the_draws() -> None:
    """F007 (subject gap) and F008 (object gap) receive the same words from the same seed."""
    a = lexicalise(frame("F007").clause, random.Random(7))
    b = lexicalise(frame("F008").clause, random.Random(7))
    assert [(s.lemma, s.number, s.det, s.adj, s.rel) for s in a.nouns.values()] == \
           [(s.lemma, s.number, s.det, s.adj, s.rel) for s in b.nouns.values()]
    assert [(s.lemma, s.adv) for s in a.verbs.values()] == [(s.lemma, s.adv) for s in b.verbs.values()]


def test_every_slot_is_drawn_for_every_frame() -> None:
    for f in FRAMES:
        lex = lexicalise(f.clause, random.Random(f.frame_id))
        assert list(lex.nouns) == [p for p, _ in noun_paths(f.clause)]
        assert list(lex.verbs) == [p for p, _ in clause_paths(f.clause)]
        for path, noun in noun_paths(f.clause):
            assert (lex.nouns[path].rel is not None) == (noun.rc is not None)


def test_agreement_controller() -> None:
    """Table 3 caption: verbs agree with their subject, or with the head noun in a subject-gap relative clause."""
    tree = parse_skeleton("N [_ V N [N V _]] V N [_ V]")
    assert {p: controller_of(c, p) for p, c in clause_paths(tree)} == {
        "S": "S.subj",
        "S.subj.rc_sgap": "S.subj",                                     # subject gap: the head noun
        "S.subj.rc_sgap.obj.rc_ogap": "S.subj.rc_sgap.obj.rc_ogap.subj",    # object gap: the clause's own subject
        "S.obj.rc_sgap": "S.obj",
    }


def test_determiner_agrees_in_number_and_verb_with_controller() -> None:
    rng = random.Random(0)
    plural_verbs = {pl for verbs in lexicon.VERBS.values() for _, pl in verbs}
    for f in FRAMES[:110]:
        for _ in range(20):
            lex = lexicalise(f.clause, rng)
            for slot in lex.nouns.values():
                assert slot.det is None or slot.det in lexicon.DETERMINERS[slot.number]
            for slot in lex.verbs.values():
                number = lex.nouns[slot.controller].number
                assert (verb_form(slot.lemma, number) in plural_verbs) == (number == "pl")


def test_word_forms() -> None:
    assert (noun_form("cat", "sg"), noun_form("cat", "pl")) == ("cat", "cats")
    assert (verb_form("chases", "sg"), verb_form("chases", "pl")) == ("chases", "chase")
    assert (verb_form("flies", "sg"), verb_form("flies", "pl")) == ("flies", "fly")


def test_zero_rates_give_singular_unmodified_words() -> None:
    for f in FRAMES[:110]:
        lex = lexicalise(f.clause, random.Random(f.frame_id), Rates(plural=0.0, det=0.0, adj=0.0, adv=0.0))
        assert all((s.number, s.det, s.adj) == ("sg", None, None) for s in lex.nouns.values())
        assert all(s.adv is None for s in lex.verbs.values())


def test_bare_example() -> None:
    lex = bare_example(frame("F031").clause)        # N [_ V N [_ V N]] V
    assert [(s.lemma, s.number, s.det, s.adj, s.rel) for s in lex.nouns.values()] == [
        ("aardvark", "sg", "the", None, "which"), ("bird", "sg", "the", None, "which"), ("cat", "sg", "the", None, None)]
    assert [(p, s.lemma, s.adv) for p, s in lex.verbs.items()] == [
        ("S", "arrives", None), ("S.subj.rc_sgap", "admires", None), ("S.subj.rc_sgap.obj.rc_sgap", "bites", None)]
