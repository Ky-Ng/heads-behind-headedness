"""Original / counterfactual pairs (``residualpatching.counterfactuals``): constants, properties, and equality with the research code."""

from __future__ import annotations

import hashlib
import json
import random

import pytest

from grammar.frames import frame
from grammar.lexicalise import Lexicalisation, NounSlot, Rates, VerbSlot, lexicalise
from grammar.lexicon import ADJECTIVES, ADVERBS, DETERMINERS, NOUNS, RELATIVIZERS
from grammar.vocab import VOCAB, sequence
from residualpatching import counterfactuals
from residualpatching.counterfactuals import (
    MAX_TRIES, SKELETONS, lexical_counterfactual, pairs_for_frame, repeats_open_class, swap_words,
)

TABLE_2_FRAMES = ("F002", "F009", "F045", "F006", "F012", "F053", "F037", "F061", "F101", "F001", "F003", "F029")

PAIR_DIGESTS = {
    # "<skeleton>:<frame>" -> sha256 of json.dumps([ids_original, ids_counterfactual], separators=(",", ":")), the token
    # ids of the 32 pairs. Computed from the research code's own pairs_for_frame(frame, clause, lexicon, 32, rates)
    # encoded with its vocabulary. Frames: the twelve of Table 2 and F007 (Fig 6).
    "det:F002": "0ba5a62018e8aedcab6708dd40bb989d200e6ba76930dcab44cb3a7d282bbdd2",
    "det:F009": "4f37459cc434de9fcdaa843f81fe9d546950db7e1b6112c67689f765882ea2df",
    "det:F045": "63f55fa2757b9aee613f76a9ed3046f484033514e3cb6461ade8f6ba9d9be5f0",
    "det:F006": "eedb0414f7f7d1c5217d3d6c0a87048562e2051520e8f7c9b03706c93ab27257",
    "det:F012": "8b71d1f53c61549bcf560298bdb04d2f77d667d752eb12b65bfb7165aab33b56",
    "det:F053": "cf019e45ccbe2b6e45f0cc800beeefb2358d915ecd7bb247456b520c0ff8afc3",
    "det:F037": "d0c944758e8268b03f024e600bb42e6a0f22f6a8abac81c6bff36998f9df0ed3",
    "det:F061": "205874d50a4cf7e047851b432a18c67432fa9e18768dd7fdceaef3e1d9052399",
    "det:F101": "faeb31a62b5a6ca6332463fd119027fde1c02535265f653aea0f74427d881a29",
    "det:F001": "dac3933be05673ab7b0039ca68ed635489835784dcfbfdeace9a22feb6fae983",
    "det:F003": "c429f83a2d8e72eeb7ee8124743f3b1ded50c0eb789ae51c9014c3cc52bdd3a5",
    "det:F029": "2df1c02253083bb419d0f5e352f684aeb81d8fd84c33c65b8baea58603f8148a",
    "det:F007": "56548b089390bb459f9ac6f72ae2833aad25c3ccac54374ef557fed96c214421",
    "full:F002": "9ffcba4c60615426f610ac5cf48863b08d16c9030075257076c00873a8a30d39",
    "full:F009": "9e9092637eca0248926a5e09198dd46a137576126aa0ad22fd235d0ac983b6c9",
    "full:F045": "8bba2d1b5891914e33a1e6be40e9929c27b6f82ede9d8ccb6db76196eb645790",
    "full:F006": "523bca4a1dce82c02d1630b7f6e92d6f49e8c3e650721d968003429f88cad0dd",
    "full:F012": "f64861316824dca36336e7340de9223b5f782c869c39db67ac16f2c126d9b312",
    "full:F053": "1d79f7edf4eb95478525682a553afef5d111d1d7155ad64b4b7a64c1324a3f19",
    "full:F037": "f68dca86560aac367e4017be073313e8557f21914ee0e11f57406aa65453d62a",
    "full:F061": "b3a97a57c17b5c82931a6b4be8ce80f23067963212747930f86e386e5e81c3a6",
    "full:F101": "957f4cf86c1005995eb541e09e1f0536d1df0d8f63cc48307b2c6749493a5b63",
    "full:F001": "548de03fb70ae8d36400ff684c5c472f8ba144ad4e3b5fca214ad0ff5d3b8007",
    "full:F003": "a58dddea0bb6379408dbfad53c10c38f2282cd9134176420ec3eab699625f6e8",
    "full:F029": "881a4f83f1b704c8a59495d2dd8354a678e5384bd03170f5f55743aa63f35fd8",
    "full:F007": "537575482f3cfe7e2f2b74b75a70b06c177df23447c074f2b26f3af3207f7ead",
}


def ids_of(pairs) -> list[list[list[int]]]:
    """Token ids ``[original, counterfactual][pair][position]`` of a list of pairs."""
    return [[VOCAB.encode(sequence(getattr(pair, side).head_initial, getattr(pair, side).head_final)) for pair in pairs]
            for side in ("original", "counterfactual")]


def test_constants():
    assert dict(SKELETONS) == {"det": Rates(plural=0.0, det=1.0, adj=0.0, adv=0.0), "full": Rates(plural=0.5, det=1.0, adj=1.0, adv=1.0)}
    assert MAX_TRIES == 1000


@pytest.mark.parametrize("key", PAIR_DIGESTS)
def test_pairs_equal_the_research_code(key):
    skeleton, frame_id = key.split(":")
    ids = ids_of(pairs_for_frame(frame_id, skeleton, 32))
    assert hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest() == PAIR_DIGESTS[key]


def test_first_pairs_of_the_fig_4_frames():
    """Pair 0 of F002 and F006 as stored in the research repository's results for seed 42."""
    f002, f006 = pairs_for_frame("F002", "det", 1)[0], pairs_for_frame("F006", "det", 1)[0]
    assert f002.original.strings() == ("this cat rescues every vulture", "this cat every vulture rescues")
    assert f002.counterfactual.strings() == ("the aardvark watches the xerus", "the aardvark the xerus watches")
    assert f006.original.strings() == ("every owl who dances warns this elephant", "every dances who owl this elephant warns")
    assert f006.counterfactual.strings() == ("the pig which itches mocks the newt", "the itches which pig the newt mocks")


def test_pairs_are_a_function_of_frame_skeleton_and_index():
    assert pairs_for_frame("F012", "det", 4) == pairs_for_frame("F012", "det", 6)[:4]
    assert pairs_for_frame("F012", "det", 2) != pairs_for_frame("F012", "full", 2)
    assert pairs_for_frame("F012", "det", 1)[0].frame_id == "F012"
    clause = frame("F012").clause
    by_hand = lexical_counterfactual("F012", clause, random.Random("patching:F012:3"), SKELETONS["det"])
    assert by_hand == pairs_for_frame("F012", "det", 4)[3]


@pytest.mark.parametrize("skeleton", SKELETONS)
@pytest.mark.parametrize("frame_id", TABLE_2_FRAMES + ("F007",))
def test_pairs_share_slots_and_no_word(frame_id, skeleton):
    """Sec 4.1: "an original and counterfactual pair with disjoint lexical items" of the same frame."""
    open_class = {word for pair in NOUNS for word in pair} | set(ADJECTIVES) | set(ADVERBS)
    pairs = pairs_for_frame(frame_id, skeleton, 32)
    for pair in pairs:
        original, counterfactual = pair.original, pair.counterfactual
        assert set(original.head_initial).isdisjoint(counterfactual.head_initial)
        assert original.head_initial_tokens == counterfactual.head_initial_tokens == pairs[0].original.head_initial_tokens
        assert original.head_final_tokens == counterfactual.head_final_tokens and original.source == counterfactual.source
        for sentence in (original, counterfactual):
            assert sorted(sentence.head_initial) == sorted(sentence.head_final)  # the head-final side is a permutation
            words = [word for word in sentence.head_initial if word in open_class]
            assert len(set(words)) == len(words)  # every noun, adjective and adverb has one source position
    kinds = [kind for kind, _ in pairs[0].original.head_initial_tokens]
    n_nouns, n_verbs = kinds.count("N"), kinds.count("V")
    assert kinds.count("DET") == n_nouns  # a determiner on every noun under both skeletons
    assert (kinds.count("ADJ"), kinds.count("ADV")) == ((n_nouns, n_verbs) if skeleton == "full" else (0, 0))


def test_number_is_kept_and_drawn_only_under_the_full_skeleton():
    plural_determiners = set(DETERMINERS["pl"]) - set(DETERMINERS["sg"])
    plural_nouns = {plural for _, plural in NOUNS}
    for pair in pairs_for_frame("F012", "det", 32):
        assert not (set(pair.original.head_initial) | set(pair.counterfactual.head_initial)) & plural_nouns
    numbers = set()
    for pair in pairs_for_frame("F012", "full", 32):
        for word_original, word_counterfactual in zip(pair.original.head_initial, pair.counterfactual.head_initial):
            assert (word_original in plural_nouns) == (word_counterfactual in plural_nouns)
            numbers.add(word_original in plural_nouns)
        for word_original, word_counterfactual in zip(pair.original.head_initial, pair.counterfactual.head_initial):
            if word_original in plural_determiners:  # these, those: the counterfactual's determiner is plural or `the`
                assert word_counterfactual in DETERMINERS["pl"]
    assert numbers == {True, False}


def test_relativizers_are_exchanged():
    pairs = pairs_for_frame("F007", "det", 32)
    used = {(pair.original.head_initial[2], pair.counterfactual.head_initial[2]) for pair in pairs}
    assert used == {("which", "who"), ("who", "which")} and set(RELATIVIZERS) == {"which", "who"}


def test_repeats_open_class():
    def lex(subject: str, object_: str, adjectives=(None, None)) -> Lexicalisation:
        return Lexicalisation({"S.subj": NounSlot(subject, "sg", "the", adjectives[0]), "S.obj": NounSlot(object_, "pl", "the", adjectives[1])},
                              {"S": VerbSlot("chases", None, "S.subj")})
    assert not repeats_open_class(lex("cat", "dog"))  # the determiner repeats: allowed
    assert repeats_open_class(lex("cat", "cat"))  # same lemma in two numbers
    assert repeats_open_class(lex("cat", "dog", ("big", "big")))


def test_swap_without_a_free_determiner_or_relativizer():
    def original(determiners: tuple[str, str, str]) -> Lexicalisation:
        nouns = {"S.subj": NounSlot("cat", "sg", determiners[0], None, "which"), "S.subj.rc_sgap.obj": NounSlot("dog", "sg", determiners[1], None),
                 "S.obj": NounSlot("owl", "sg", determiners[2], None)}
        return Lexicalisation(nouns, {"S": VerbSlot("chases", None, "S.subj"), "S.subj.rc_sgap": VerbSlot("sees", None, "S.subj")})
    assert swap_words(original(("the", "this", "every")), random.Random(0)) is None  # all three singular determiners are used
    swapped = swap_words(original(("the", "this", "the")), random.Random(0))
    assert [noun.det for noun in swapped.nouns.values()] == ["every"] * 3 and swapped.nouns["S.subj"].rel == "who"
    assert [noun.number for noun in swapped.nouns.values()] == ["sg"] * 3
    assert [verb.controller for verb in swapped.verbs.values()] == ["S.subj", "S.subj"]
    assert {noun.lemma for noun in swapped.nouns.values()}.isdisjoint({"cat", "dog", "owl"})
    assert {verb.lemma for verb in swapped.verbs.values()}.isdisjoint({"chases", "sees"})


def test_failed_swap_still_consumes_the_random_stream():
    """A noun without a free determiner still draws its lemma, so a redraw continues from a later random state."""
    nouns = {"S.subj": NounSlot("cat", "sg", "the", None), "S.obj": NounSlot("dog", "sg", "this", None)}
    full = Lexicalisation({**nouns, "X": NounSlot("owl", "sg", "every", None)}, {"S": VerbSlot("chases", None, "S.subj")})
    rng = random.Random(0)
    state = rng.getstate()
    assert swap_words(full, rng) is None and rng.getstate() != state


def test_no_pair_within_max_tries(monkeypatch):
    monkeypatch.setattr(counterfactuals, "MAX_TRIES", 3)
    clause = frame("F101").clause  # six nouns: nearly every original uses all three determiners of a number
    with pytest.raises(RuntimeError, match="no lexical counterfactual for F101 in 3 tries"):
        for seed in range(50):
            lexical_counterfactual("F101", clause, random.Random(seed), SKELETONS["det"])


def test_original_is_the_plain_draw_of_the_grammar():
    """The first accepted original is what ``lexicalise`` draws from the pair's random stream."""
    from grammar.linearise import realise
    clause = frame("F002").clause
    pair = pairs_for_frame("F002", "det", 1)[0]
    assert realise(clause, lexicalise(clause, random.Random("patching:F002:0"), SKELETONS["det"])) == pair.original
