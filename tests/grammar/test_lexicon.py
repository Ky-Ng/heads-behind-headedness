"""Tests of grammar/lexicon.py: Table 3 of the paper and the probabilities of its caption, asserted literally."""

from __future__ import annotations

from grammar import lexicon
from grammar.structure import V_DP, V_IN

# The word lists of paper Table 3 (nouns and verbs in the singular), copied from the paper.
PAPER_TABLE_3 = {
    "N": "aardvark, bird, cat, dog, elephant, fox, goat, horse, iguana, jaguar, koala, lion, mole, newt, owl, pig, "
         "quail, rabbit, snake, tiger, urchin, vulture, wombat, xerus, yak, zebra",
    "V_in": "arrives, blinks, crawls, dances, exercises, flies, giggles, hides, itches, jumps, kneels, laughs, "
            "meditates, naps, oversleeps, pauses, quivers, rests, sleeps, tiptoes, unwinds, vanishes, waits, wobbles, "
            "yawns, zooms",
    "V_dp": "admires, bites, chases, drags, escorts, follows, grabs, hugs, ignores, joins, kicks, lifts, mocks, nudges, "
            "observes, pushes, questions, rescues, sees, touches, upsets, visits, watches, warns, yanks, zaps",
    "Adj": "angry, big, calm, dark, eager, fancy, gentle, happy, icy, jolly, kind, lazy, mean, nice, odd, proud, quiet, "
           "rude, shy, tiny, ugly, vain, wild, weary, young, zany",
    "Adv": "angrily, boldly, calmly, daily, eagerly, firmly, gently, happily, idly, joyfully, kindly, lazily, meekly, "
           "nicely, oddly, proudly, quietly, rudely, shyly, tenderly, urgently, vainly, wildly, warmly, yearly, "
           "zealously",
    "Det (sg)": "the, this, every",
    "Det (pl)": "the, these, those",
    "REL": "which, who",
}


def code_table_3() -> dict[str, list[str]]:
    return {
        "N": [sg for sg, _ in lexicon.NOUNS],
        "V_in": [sg for sg, _ in lexicon.V_IN_VERBS],
        "V_dp": [sg for sg, _ in lexicon.V_DP_VERBS],
        "Adj": list(lexicon.ADJECTIVES),
        "Adv": list(lexicon.ADVERBS),
        "Det (sg)": list(lexicon.DETERMINERS["sg"]),
        "Det (pl)": list(lexicon.DETERMINERS["pl"]),
        "REL": list(lexicon.RELATIVIZERS),
    }


def test_word_lists_equal_table_3() -> None:
    assert code_table_3() == {name: words.split(", ") for name, words in PAPER_TABLE_3.items()}


def test_class_sizes_of_table_3() -> None:
    assert {name: len(words) for name, words in code_table_3().items()} == {
        "N": 26, "V_in": 26, "V_dp": 26, "Adj": 26, "Adv": 26, "Det (sg)": 3, "Det (pl)": 3, "REL": 2}


def test_probabilities_of_the_table_3_caption() -> None:
    assert (lexicon.P_PLURAL, lexicon.P_DETERMINER, lexicon.P_ADJECTIVE, lexicon.P_ADVERB) == (0.5, 0.75, 0.5, 0.5)
    assert 1 / len(lexicon.RELATIVIZERS) == 0.5         # which / who with equal probability


def test_plural_forms_are_distinct_tokens() -> None:
    """Table 3 caption: "each also has a distinct plural token (cats, chase)"."""
    assert dict(lexicon.NOUNS)["cat"] == "cats" and dict(lexicon.V_DP_VERBS)["chases"] == "chase"
    assert dict(lexicon.NOUNS)["fox"] == "foxes" and dict(lexicon.V_IN_VERBS)["flies"] == "fly"
    for pairs in (lexicon.NOUNS, lexicon.V_IN_VERBS, lexicon.V_DP_VERBS):
        assert all(sg != pl for sg, pl in pairs)


def test_no_word_is_in_two_classes() -> None:
    classes = {
        "N": [w for pair in lexicon.NOUNS for w in pair],
        "V_in": [w for pair in lexicon.V_IN_VERBS for w in pair],
        "V_dp": [w for pair in lexicon.V_DP_VERBS for w in pair],
        "Adj": list(lexicon.ADJECTIVES), "Adv": list(lexicon.ADVERBS),
        "Det": sorted({w for ws in lexicon.DETERMINERS.values() for w in ws}),
        "REL": list(lexicon.RELATIVIZERS),
    }
    words = [w for ws in classes.values() for w in ws]
    assert len(words) == len(set(words)) == 215
    assert {name: len(ws) for name, ws in classes.items()} == {
        "N": 52, "V_in": 52, "V_dp": 52, "Adj": 26, "Adv": 26, "Det": 5, "REL": 2}


def test_verbs_by_class() -> None:
    assert dict(lexicon.VERBS) == {V_IN: lexicon.V_IN_VERBS, V_DP: lexicon.V_DP_VERBS}
    assert (lexicon.SINGULAR, lexicon.PLURAL) == ("sg", "pl") and set(lexicon.DETERMINERS) == {"sg", "pl"}
