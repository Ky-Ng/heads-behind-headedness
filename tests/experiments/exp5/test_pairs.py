"""Tests of the pair sampler (``pairs``) and of the layout invariants, over all 8 contrasts x 2 variants x 64 pairs. No model."""

from __future__ import annotations

import hashlib
import json

import pytest

from experiments.exp5.config import ADJ_INTO_VERB, BARE, CONTRAST_NAMES, DET, N_PAIRS, VARIANTS, VERB_INTO_ADJ
from experiments.exp5.contrasts import WORD_KEYS, contrast
from experiments.exp5.pairs import OPEN_CLASS_KEYS, Pair, pair_words, sample_pairs
from grammar.lexicon import ADJECTIVES, DETERMINERS, NOUNS, RELATIVIZERS, SINGULAR, V_DP_VERBS, V_IN_VERBS
from grammar.vocab import BOS, SEP

NOUN_SET = {singular for singular, _ in NOUNS}
TRANSITIVE = {singular for singular, _ in V_DP_VERBS}
INTRANSITIVE = {singular for singular, _ in V_IN_VERBS}
OPEN_CLASS = NOUN_SET | TRANSITIVE | INTRANSITIVE | set(ADJECTIVES)

WORDS_DIGEST = "4bef8e967a84572d7b9b8a27ddaf8db1cbbd393e5e2e74caef63317b0c2bed32"
"""SHA-256 of the JSON of ``pair_words(0 .. 63)``: the pairs of the experiment are frozen."""

SENTENCES_DIGEST = "8a3ad4beeccded641602f2b467313eead253ccc2e94b0a4d243db29b893acd7d"
"""SHA-256 of both sides of both sentences of every pair of every contrast and variant."""

ALL = [(name, variant) for name in CONTRAST_NAMES for variant in VARIANTS]


@pytest.fixture(scope="module")
def pairs() -> dict[tuple[str, str], tuple[Pair, ...]]:
    return {key: sample_pairs(*key) for key in ALL}


def test_words_are_frozen():
    words = [dict(pair_words(i)) for i in range(N_PAIRS)]
    assert hashlib.sha256(json.dumps(words, sort_keys=True).encode()).hexdigest() == WORDS_DIGEST


def test_sentences_are_frozen(pairs):
    text = "\n".join(f"{name} {variant} {p.index} {' '.join(p.adjective.head_initial)} | {' '.join(p.adjective.head_final)} | "
                     f"{' '.join(p.verb.head_initial)} | {' '.join(p.verb.head_final)}" for name, variant in ALL for p in pairs[name, variant])
    assert hashlib.sha256(text.encode()).hexdigest() == SENTENCES_DIGEST


def test_words_of_a_pair():
    for i in range(N_PAIRS):
        words = pair_words(i)
        assert tuple(words) == WORD_KEYS and words == pair_words(i)
        assert {words[f"n{k}"] for k in range(1, 5)} <= NOUN_SET  # singular forms
        assert {words[key] for key in ("vx", "vb", "vy", "vc", "vm", "vo")} <= TRANSITIVE and {words["vin"], words["vin2"]} <= INTRANSITIVE
        assert words["adj"] in ADJECTIVES and all(words[f"r{k}"] in RELATIVIZERS for k in (1, 2, 3))
        assert all(words[f"d{k}"] in DETERMINERS[SINGULAR] for k in range(1, 5))
        assert len({words[key] for key in OPEN_CLASS_KEYS}) == len(OPEN_CLASS_KEYS) == 13
    assert len({json.dumps(dict(pair_words(i))) for i in range(N_PAIRS)}) == N_PAIRS
    # the streams use both relativizers and all three determiners
    assert {pair_words(i)["r1"] for i in range(N_PAIRS)} == set(RELATIVIZERS)
    assert {pair_words(i)["d1"] for i in range(N_PAIRS)} == set(DETERMINERS[SINGULAR])


def test_a_determiner_depends_on_the_pair_and_the_noun_only():
    import random

    for i in range(N_PAIRS):
        words = pair_words(i)
        for k in range(1, 5):
            assert words[f"d{k}"] == random.Random(f"exp5:{i}:{words[f'n{k}']}").choice(DETERMINERS[SINGULAR])


def test_default_is_64_bare_pairs(pairs):
    assert N_PAIRS == 64
    assert sample_pairs("C1") == pairs["C1", BARE] and len(pairs["C1", BARE]) == 64
    assert [p.index for p in pairs["C3", DET]] == list(range(64))


def test_pair_i_uses_the_same_words_in_every_contrast_and_variant(pairs):
    for key in ALL:
        assert [p.words for p in pairs[key]] == [pair_words(i) for i in range(N_PAIRS)]
        assert all((p.contrast, p.variant) == key for p in pairs[key])


@pytest.mark.parametrize("key", ALL)
def test_sentences(pairs, key):
    """All nouns singular, no adverbs, no open-class word twice, determiners as the variant says, head-final a permutation."""
    name, variant = key
    for p in pairs[key]:
        for sentence in (p.adjective, p.verb):
            assert sorted(sentence.head_initial) == sorted(sentence.head_final)
            kinds = [kind for kind, _ in sentence.head_initial_tokens]
            assert "ADV" not in kinds
            nouns = [word for word, kind in zip(sentence.head_initial, kinds) if kind == "N"]
            assert set(nouns) <= NOUN_SET  # singular forms only
            open_class = [word for word in sentence.head_initial if word in OPEN_CLASS]
            assert len(open_class) == len(set(open_class))
            assert set(open_class) <= {p.words[k] for k in OPEN_CLASS_KEYS}
            determiners = {sentence.head_initial[k + 1 + (kinds[k + 1] == "ADJ")]: word
                           for k, (word, kind) in enumerate(zip(sentence.head_initial, kinds)) if kind == "DET"}
            swapped_noun = p.adjective.head_initial[p.layout.swap]  # the noun after the adjective: the noun of the swapped clause
            if variant == BARE:
                assert determiners == {}
            else:
                expected = {p.words[f"n{k}"]: p.words[f"d{k}"] for k in range(1, 5) if p.words[f"n{k}"] in nouns}
                assert expected.pop(swapped_noun) and determiners == expected  # every noun but the swapped clause's, same in both sentences
        assert [kind for kind, _ in p.adjective.head_initial_tokens].count("ADJ") == 1
        assert "ADJ" not in [kind for kind, _ in p.verb.head_initial_tokens]


@pytest.mark.parametrize("key", ALL)
def test_layout_invariants(pairs, key):
    """The properties the measurements rely on, recomputed here from the sentences."""
    for p in pairs[key]:
        a, v, at, w = p.adjective, p.verb, p.layout, p.words
        # the shared verb is at the same head-initial position in both sentences
        assert a.head_initial[at.verb - 1] == v.head_initial[at.verb - 1] == w["vb"] == at.shared_verb
        # exactly one earlier position differs: the adjective against the swapped verb
        assert [k + 1 for k in range(at.verb) if a.head_initial[k] != v.head_initial[k]] == [at.swap]
        assert (a.head_initial[at.swap - 1], v.head_initial[at.swap - 1]) == (w["adj"], w["vx"]) == (at.adjective, at.swapped_verb)
        assert at.swap < at.verb
        # j: the shared verb in the adjective sentence's head-final string; the verb sentence has the relativizer there
        assert a.head_final[at.j] == w["vb"] and a.head_final[at.j + 1] == at.relativizer in RELATIVIZERS
        assert v.head_final[at.j] == at.relativizer and v.head_final_tokens[at.j][0] == "REL"
        assert v.head_final[at.j - 1] == w["vx"]
        # word j differs between the two head-final strings, as the relativizer measurement needs
        assert a.head_final[at.j] != v.head_final[at.j]
        # the relative clause's noun follows the swapped word in both sentences; in the translations it is written just before the
        # clause's verb, which is the shared verb in the adjective sentence and the swapped verb in the verb sentence
        noun = a.head_initial[at.swap]
        assert v.head_initial[at.swap] == noun == at.noun and a.head_initial_tokens[at.swap][0] == "N"
        assert list(a.head_final[at.j - 2:at.j + 1]) == [w["adj"], noun, w["vb"]] and list(v.head_final[at.j - 2:at.j]) == [noun, w["vx"]]
        assert list(a.head_final[:at.j - 2]) == list(v.head_final[:at.j - 2])  # the same head-final words before index j - 2
        # reading positions, <bos> at position 0. M2: after the noun, n + 1 + j in the adjective sentence and n + j in the verb sentence.
        # M0: where head-final word j - 2 is predicted. The relativizer measurement: where head-final word j is predicted.
        assert (at.n_adjective, at.n_verb) == (len(a.head_initial), len(v.head_initial))
        assert (at.m2_adjective, at.m2_verb) == (at.n_adjective + 1 + at.j, at.n_verb + at.j)
        assert (at.m0_adjective, at.m0_verb) == (at.n_adjective + at.j - 1, at.n_verb + at.j - 1)
        assert (at.rel_adjective, at.rel_verb) == (at.n_adjective + 1 + at.j, at.n_verb + 1 + at.j)
        tokens_a, tokens_v = p.tokens(VERB_INTO_ADJ)
        assert p.tokens(ADJ_INTO_VERB) == (tokens_v, tokens_a)
        assert tokens_a[0] == tokens_v[0] == BOS and tokens_a[at.n_adjective + 1] == tokens_v[at.n_verb + 1] == SEP
        assert (tokens_a[at.m2_adjective], tokens_a[at.m2_adjective + 1]) == (noun, w["vb"])
        assert (tokens_v[at.m2_verb], tokens_v[at.m2_verb + 1]) == (noun, w["vx"])
        assert (tokens_a[at.m0_adjective + 1], tokens_v[at.m0_verb + 1]) == (w["adj"], noun)
        assert tokens_a[at.n_adjective + 1:at.m0_adjective + 1] == tokens_v[at.n_verb + 1:at.m0_verb + 1]  # <sep> and the same words up to M0
        assert tokens_a[at.rel_adjective + 1] == w["vb"] and tokens_v[at.rel_verb + 1] == at.relativizer
        assert tokens_a[at.swap] == w["adj"] and tokens_v[at.swap] == w["vx"] and tokens_a[at.verb] == tokens_v[at.verb] == w["vb"]
        # every patched position is a head-initial position of both sentences, before every reading position
        assert at.verb <= min(at.n_adjective, at.n_verb) and at.verb < at.m0_verb < at.m2_verb < at.rel_verb
        assert at.verb < at.m0_adjective < at.m2_adjective == at.rel_adjective


@pytest.mark.parametrize("key", ALL)
def test_one_layout_per_contrast_and_variant(pairs, key):
    """All pairs of a grid have the same positions and lengths, so a cell is one batch."""
    assert len({p.layout.positions for p in pairs[key]}) == 1
    assert len({(len(p.adjective.head_initial), len(p.verb.head_initial)) for p in pairs[key]}) == 1


def test_sentence_lengths(pairs):
    """Bare: equal lengths in C1 to C3, the adjective sentence one word longer elsewhere. With determiners the verb
    sentence of C1 to C3 gains its object's determiner and is the longer one."""
    difference = {key: pairs[key][0].layout.n_adjective - pairs[key][0].layout.n_verb for key in ALL}
    for name in CONTRAST_NAMES:
        short = name in ("C1", "C2", "C3")
        assert difference[name, BARE] == (0 if short else 1), name
        assert difference[name, DET] == (-1 if short else 1), name
    assert {key: pairs[key][0].layout.positions[:3] for key in ALL if key[1] == BARE} == {
        ("C1", BARE): (3, 5, 2), ("C2", BARE): (3, 7, 4), ("C3", BARE): (6, 8, 2), ("C4", BARE): (5, 7, 2), ("C5", BARE): (7, 9, 3),
        ("C1-trained", BARE): (3, 5, 2), ("C2-trained", BARE): (3, 7, 4), ("C3-trained", BARE): (6, 8, 2)}


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("name", ["C1-trained", "C2-trained", "C3-trained"])
def test_trained_contrasts_share_their_words_up_to_the_shared_verb(pairs, name, variant):
    """C1 and C1-trained are identical word for word up to the shared verb, in both sentences; after it the trained
    version's adjective sentence has a further matrix verb and then the verb sentence's object."""
    base = contrast(name).base
    for trained, held_out in zip(pairs[name, variant], pairs[base, variant]):
        verb = trained.layout.verb
        assert (trained.layout.swap, verb, trained.layout.j) == (held_out.layout.swap, held_out.layout.verb, held_out.layout.j)
        assert trained.adjective.head_initial[:verb] == held_out.adjective.head_initial[:verb]
        assert trained.verb.head_initial[:verb] == held_out.verb.head_initial[:verb]
        assert trained.adjective.head_initial[verb] == trained.words["vm"]
        assert trained.adjective.head_initial[verb + 1:] == trained.verb.head_initial[verb:]
        # the head-final strings agree up to word j as well, so every head-final measurement is read after the same head-final prefix
        j = trained.layout.j
        assert trained.adjective.head_final[:j + 2] == held_out.adjective.head_final[:j + 2]
        assert trained.verb.head_final[:j + 1] == held_out.verb.head_final[:j + 1]
