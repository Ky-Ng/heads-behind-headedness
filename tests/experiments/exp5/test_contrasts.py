"""Tests of the eight contrasts (``contrasts``): the README's table, the grammar's frames, the example sentences, the layout."""

from __future__ import annotations

import re

import pytest

from experiments.exp5.config import BARE, CONTRAST_NAMES, DET, README, VARIANTS
from experiments.exp5.contrasts import CONTRASTS, EXAMPLE, WORD_KEYS, Layout, check_structure, contrast, layout
from experiments.exp5.pairs import sample_pairs
from grammar.frame_ids import FRAME_SKELETONS
from grammar.frames import frame
from grammar.lexicon import DETERMINERS, RELATIVIZERS, SINGULAR
from grammar.structure import skeleton

TRAINED_COLUMN = {(False, False): "neither", (True, False): "adjective sentence only", (True, True): "both"}
"""(adjective sentence's frame trained, verb sentence's frame trained) -> the README's wording."""


def readme_rows() -> dict[str, list[str]]:
    """The rows of the table of the README's section "The eight contrasts", by contrast name."""
    text = README.read_text()
    section = text[text.index("## The eight contrasts"):text.index("<!-- contrasts:start -->")]
    rows = [[cell.strip() for cell in line.strip("|").split("|")] for line in section.splitlines() if re.match(r"\| C\d", line)]
    return {row[0]: row[1:] for row in rows}


def test_the_readme_table():
    rows = readme_rows()
    assert tuple(rows) == CONTRAST_NAMES
    for c in CONTRASTS:
        closes, adjective, verb, trained = rows[c.name]
        assert adjective == f"{c.frame_adjective} + adj" and verb == c.frame_verb, c.name
        assert trained == TRAINED_COLUMN[(c.trained_adjective, c.trained_verb)], c.name
        if c.base is None:
            assert closes == c.closes + (f", {c.note}" if c.note else ""), c.name
        else:
            assert closes == c.note and c.note.startswith(f"as {c.base}, inside") and contrast(c.base).closes == c.closes, c.name


def test_frames_are_the_grammars():
    for c in CONTRASTS:
        for frame_id, text, trained in ((c.frame_adjective, c.skeleton_adjective, c.trained_adjective),
                                        (c.frame_verb, c.skeleton_verb, c.trained_verb)):
            assert FRAME_SKELETONS[frame_id] == text == skeleton(frame(frame_id).clause)
            assert frame(frame_id).trained == trained
    assert [(c.name, c.base) for c in CONTRASTS if c.base] == [("C1-trained", "C1"), ("C2-trained", "C2"), ("C3-trained", "C3")]
    # the trained contrasts are the constructions the README names
    assert [frame(contrast(name).frame_verb).construction for name in CONTRAST_NAMES[5:]] == [(1, 2), (2, 1), (2, 1)]


def test_example_has_every_word_and_distinct_open_class_words():
    assert tuple(EXAMPLE) == WORD_KEYS
    open_class = [EXAMPLE[key] for key in WORD_KEYS if key[0] in "nva"]
    assert len(open_class) == 13 == len(set(open_class))
    assert all(EXAMPLE[f"d{k}"] in DETERMINERS[SINGULAR] for k in range(1, 5)) and all(EXAMPLE[f"r{k}"] in RELATIVIZERS for k in (1, 2, 3))


EXAMPLE_SENTENCES = {
    ("C1", BARE): ("dog which angry cat chases vanishes", "dog which hugs cat chases owl"),
    ("C1", DET): ("the dog which angry cat chases vanishes", "the dog which hugs cat chases every owl"),  # the README's "Prompts" row
    ("C2", BARE): ("dog which angry cat who naps chases vanishes", "dog which hugs cat who naps chases owl"),
    ("C3", BARE): ("dog which sees cat who angry owl chases vanishes", "dog which sees cat who hugs owl chases bird"),
    ("C4", BARE): ("dog which cat who angry owl chases follows vanishes", "dog which cat who hugs owl chases vanishes"),
    ("C5", BARE): ("dog sees cat which owl who angry bird chases follows", "dog sees cat which owl who hugs bird chases"),
    ("C1-trained", BARE): ("dog which angry cat chases admires owl who watches bird which vanishes",
                           "dog which hugs cat chases owl who watches bird which vanishes"),
    ("C2-trained", BARE): ("dog which angry cat who naps chases admires owl which vanishes",
                           "dog which hugs cat who naps chases owl which vanishes"),
    ("C3-trained", BARE): ("dog which sees cat who angry owl chases admires bird which vanishes",
                           "dog which sees cat who hugs owl chases bird which vanishes"),
    ("C3-trained", DET): ("the dog which sees this cat who angry owl chases admires the bird which vanishes",
                          "the dog which sees this cat who hugs owl chases the bird which vanishes"),
}


@pytest.mark.parametrize("key", list(EXAMPLE_SENTENCES))
def test_example_sentences(key):
    name, variant = key
    assert tuple(sentence.strings()[0] for sentence in contrast(name).build(EXAMPLE, variant)) == EXAMPLE_SENTENCES[key]


def test_the_readme_examples_are_the_examples():
    """The sentences of the README's sections "Question" and "The pair" are those of C1 with ``EXAMPLE``."""
    readme = README.read_text()
    adjective, verb = contrast("C1").build(EXAMPLE)
    for sentence in (adjective, verb):
        assert f"`{sentence.strings()[0]}`" in readme
    assert "| Adjective sentence | dog | which | **angry** | cat | **chases** | vanishes | `<sep>` | angry | cat | chases | which | dog | vanishes |" in readme
    assert "| Verb sentence | dog | which | **hugs** | cat | **chases** | owl | `<sep>` | cat | hugs | which | dog | owl | chases |" in readme
    assert all(f"`{s.strings()[0]}`" in readme for s in contrast("C1").build(EXAMPLE, DET))


@pytest.mark.parametrize("name", CONTRAST_NAMES)
@pytest.mark.parametrize("variant", VARIANTS)
def test_every_contrast_has_an_example_and_a_layout(name, variant):
    adjective, verb = contrast(name).build(EXAMPLE, variant)
    at = layout(adjective, verb, EXAMPLE)
    assert (at.shared_verb, at.swapped_verb, at.adjective) == ("chases", "hugs", "angry") and at.relativizer in RELATIVIZERS
    assert adjective.head_initial[at.swap - 1] == "angry" and verb.head_initial[at.swap - 1] == "hugs"
    assert adjective.head_initial[at.verb - 1] == verb.head_initial[at.verb - 1] == "chases"


def test_layout_of_c1_is_the_readmes():
    """Section "The pair": swapped word at 3, shared verb at 5; M2 at 9 in the adjective sentence and at 8 in the verb
    sentence, M0 at 7 in both, the relativizer measurement at 9 in both."""
    at = layout(*contrast("C1").build(EXAMPLE), EXAMPLE)
    assert at == Layout(swap=3, verb=5, j=2, n_adjective=6, n_verb=6, m2_adjective=9, m2_verb=8, m0_adjective=7, m0_verb=7, rel_adjective=9,
                        rel_verb=9, shared_verb="chases", swapped_verb="hugs", adjective="angry", noun="cat", relativizer="which")
    assert (at.m2("adjective"), at.m2("verb"), at.m0("adjective"), at.m0("verb"), at.rel("adjective"), at.rel("verb")) == (9, 8, 7, 7, 9, 9)
    assert not hasattr(at, "read_adjective") and not hasattr(at, "read_swapped")  # the names of the first design are gone
    with pytest.raises(KeyError):
        at.m2("original")  # a sentence is named, not a role in a direction


READING_POSITIONS = {
    # (contrast, variant): (n_adjective, n_verb, j), then (adjective sentence, verb sentence) for M2, M0 and the relativizer
    # measurement. Counted by hand in the example sentences of ``EXAMPLE_SENTENCES`` and their translations, with <bos> at 0,
    # the head-initial words at 1 to n, <sep> at n + 1 and head-final word k at n + 2 + k (`|` is where M2 is read):
    #
    # dog which angry cat chases vanishes <sep> angry cat | chases which dog vanishes       cat is at 6 + 2 + 1 = 9
    # dog which hugs cat chases owl <sep> cat | hugs which dog owl chases                    cat is at 6 + 2 + 0 = 8
    ("C1", BARE): ((6, 6, 2), (9, 8), (7, 7), (9, 9)),
    # the dog which angry cat chases vanishes <sep> the angry cat | chases ...               cat is at 7 + 2 + 2 = 11
    # the dog which hugs cat chases every owl <sep> the cat | hugs which ...                 cat is at 8 + 2 + 1 = 11
    ("C1", DET): ((7, 8, 3), (11, 11), (9, 10), (11, 12)),
    # dog which cat who angry owl chases follows vanishes <sep> angry owl | chases ...       owl is at 9 + 2 + 1 = 12
    # dog which cat who hugs owl chases vanishes <sep> owl | hugs who ...                    owl is at 8 + 2 + 0 = 10
    ("C4", BARE): ((9, 8, 2), (12, 10), (10, 9), (12, 11)),
    # the dog sees this cat which every owl who angry bird chases follows <sep> the dog this every angry bird | chases ...
    #                                                                                        bird is at 13 + 2 + 5 = 20
    # the dog sees this cat which every owl who hugs bird chases <sep> the dog this every bird | hugs who ...
    #                                                                                        bird is at 12 + 2 + 4 = 18
    ("C5", DET): ((13, 12, 6), (20, 18), (18, 17), (20, 19)),
    # the dog which angry cat who naps chases admires every owl which vanishes <sep> the naps who angry cat | chases ...
    #                                                                                        cat is at 13 + 2 + 4 = 19
    # the dog which hugs cat who naps chases every owl which vanishes <sep> the naps who cat | hugs which ...
    #                                                                                        cat is at 12 + 2 + 3 = 17
    ("C2-trained", DET): ((13, 12, 5), (19, 17), (17, 16), (19, 18)),
}


@pytest.mark.parametrize("key", list(READING_POSITIONS))
def test_reading_positions_are_the_hand_derived_ones(key):
    name, variant = key
    lengths, m2, m0, rel = READING_POSITIONS[key]
    adjective, verb = contrast(name).build(EXAMPLE, variant)
    at = layout(adjective, verb, EXAMPLE)
    assert (at.n_adjective, at.n_verb, at.j) == lengths
    assert ((at.m2_adjective, at.m2_verb), (at.m0_adjective, at.m0_verb), (at.rel_adjective, at.rel_verb)) == (m2, m0, rel)
    for sentence, n, read, due in ((adjective, at.n_adjective, at.m2_adjective, "chases"), (verb, at.n_verb, at.m2_verb, "hugs")):
        tokens = ["<bos>", *sentence.head_initial, "<sep>", *sentence.head_final]
        assert len(sentence.head_initial) == n and tokens[read] == at.noun and tokens[read + 1] == due, key
    # the two M2 positions are one apart beyond the difference of the lengths: the adjective sentence is one head-final word ahead
    assert at.m2_adjective - at.m2_verb == at.n_adjective - at.n_verb + 1 and at.m0_adjective - at.m0_verb == at.n_adjective - at.n_verb


@pytest.mark.parametrize("name", CONTRAST_NAMES)
@pytest.mark.parametrize("variant", VARIANTS)
def test_the_noun_aligned_facts_hold_for_every_sampled_pair(name, variant):
    """What the redefined M2 and M0 rely on, for the 64 pairs the grids use, written out here from the head-final
    strings and not through ``layout``'s own fields."""
    pairs = sample_pairs(name, variant)
    assert len(pairs) == 64
    for pair in pairs:
        shared, swapped, adjective_word = pair.words["vb"], pair.words["vx"], pair.words["adj"]
        final_adjective, final_verb = list(pair.adjective.head_final), list(pair.verb.head_final)
        j = final_adjective.index(shared)
        noun = final_adjective[j - 1]
        assert j >= 2 and final_adjective[j - 2:j + 1] == [adjective_word, noun, shared], (name, variant, final_adjective)
        assert final_verb[j - 2:j] == [noun, swapped], (name, variant, final_verb)
        assert final_adjective[:j - 2] == final_verb[:j - 2], (name, variant)
        assert noun not in (shared, swapped, adjective_word) and pair.adjective.head_initial[pair.layout.swap] == noun == pair.layout.noun
        at = pair.layout
        assert (at.j, at.m2_adjective, at.m2_verb) == (j, at.n_adjective + 1 + j, at.n_verb + j)
        assert (at.m0_adjective, at.m0_verb, at.rel_adjective, at.rel_verb) == (at.n_adjective + j - 1, at.n_verb + j - 1, at.n_adjective + 1 + j,
                                                                                at.n_verb + 1 + j)
        # what each position has as its last input word and what it predicts
        for sentence, n, m2, m0, due, first in ((pair.adjective, at.n_adjective, at.m2_adjective, at.m0_adjective, shared, adjective_word),
                                                (pair.verb, at.n_verb, at.m2_verb, at.m0_verb, swapped, noun)):
            tokens = ["<bos>", *sentence.head_initial, "<sep>", *sentence.head_final]
            assert (tokens[m2], tokens[m2 + 1], tokens[m0 + 1]) == (noun, due, first)
            assert tokens[:at.swap] == ["<bos>", *pair.adjective.head_initial[:at.swap - 1]]  # the same words before the swapped word
        # everything the two inputs hold before the M0 position's prediction is the same on the head-final side
        assert final_adjective[j - 2] != final_verb[j - 2]


def test_layout_rejects_sentences_that_are_not_a_pair():
    adjective, verb = contrast("C1").build(EXAMPLE)
    other = contrast("C1").build({**EXAMPLE, "n2": "bird"})[1]  # a second earlier position differs
    with pytest.raises(AssertionError):
        layout(adjective, other, EXAMPLE)
    with pytest.raises(AssertionError):
        layout(verb, adjective, EXAMPLE)  # the two sentences in the wrong order
    longer = contrast("C2").build(EXAMPLE)[1]  # the shared verb is at another position
    with pytest.raises(AssertionError):
        layout(adjective, longer, EXAMPLE)


def test_layout_rejects_a_pair_without_the_noun_aligned_facts():
    """A pair whose translations are not `adjective noun shared-verb` against `noun swapped-verb` at j - 2 is refused."""
    from dataclasses import replace

    adjective, verb = contrast("C1").build(EXAMPLE)
    assert layout(adjective, verb, EXAMPLE).noun == "cat"

    def with_final(sentence, final: str):
        words = tuple(final.split())
        assert sorted(words) == sorted(sentence.head_final)  # the same words in another order
        return replace(sentence, head_final=words)

    assert tuple(verb.head_final) == ("cat", "hugs", "which", "dog", "owl", "chases")
    assert tuple(adjective.head_final) == ("angry", "cat", "chases", "which", "dog", "vanishes")
    for broken in ("hugs cat which dog owl chases",    # the swapped verb before the noun
                   "dog hugs which cat owl chases"):   # another noun at j - 2
        with pytest.raises(AssertionError):
            layout(adjective, with_final(verb, broken), EXAMPLE)
    for broken in ("cat angry chases which dog vanishes",  # the noun before the adjective
                   "angry dog chases which cat vanishes"):  # another noun at j - 1
        with pytest.raises(AssertionError):
            layout(with_final(adjective, broken), verb, EXAMPLE)


def test_layout_rejects_a_pair_whose_head_final_words_differ_before_the_adjective():
    """M0 is read at the first head-final word on which the two translations differ, so the words before index j - 2
    must be the same in both. C2 has two of them (``naps who``); with them in another order in one sentence the three
    words at j - 2, j - 1 and j are still the right ones, and the pair is refused all the same."""
    from dataclasses import replace

    adjective, verb = contrast("C2").build(EXAMPLE)
    assert tuple(adjective.head_final) == ("naps", "who", "angry", "cat", "chases", "which", "dog", "vanishes")
    assert tuple(verb.head_final) == ("naps", "who", "cat", "hugs", "which", "dog", "owl", "chases")
    at = layout(adjective, verb, EXAMPLE)
    assert at.j == 4 and adjective.head_final[:at.j - 2] == verb.head_final[:at.j - 2] == ("naps", "who")
    for sentence, final in ((verb, ("who", "naps", "cat", "hugs", "which", "dog", "owl", "chases")),
                            (adjective, ("who", "naps", "angry", "cat", "chases", "which", "dog", "vanishes"))):
        moved = replace(sentence, head_final=final)
        assert final[2:] == tuple(sentence.head_final)[2:]  # only the two words before index j - 2 are exchanged
        with pytest.raises(AssertionError):
            layout(*((adjective, moved) if sentence is verb else (moved, verb)), EXAMPLE)


def test_check_structure_rejects_a_wrong_verb_class_and_a_wrong_controller():
    from dataclasses import replace

    from grammar.lexicalise import Lexicalisation

    c = contrast("C1")
    adjective, _ = c.lexicalisations(EXAMPLE)
    check_structure(c.skeleton_adjective, adjective)
    intransitive = Lexicalisation(adjective.nouns, {**adjective.verbs, "S.subj.rc_ogap": replace(adjective.verbs["S.subj.rc_ogap"], lemma="naps")})
    with pytest.raises(AssertionError):
        check_structure(c.skeleton_adjective, intransitive)
    controller = Lexicalisation(adjective.nouns, {**adjective.verbs, "S.subj.rc_ogap": replace(adjective.verbs["S.subj.rc_ogap"], controller="S.subj")})
    with pytest.raises(AssertionError):
        check_structure(c.skeleton_adjective, controller)


def test_build_rejects_an_unknown_variant():
    with pytest.raises(AssertionError):
        contrast("C1").build(EXAMPLE, "full")
