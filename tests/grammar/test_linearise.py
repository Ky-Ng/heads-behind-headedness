"""Tests of grammar/linearise.py: the word orders against Table 4 (rules.py), App. A and the research code."""

from __future__ import annotations

import itertools
import random
from functools import lru_cache

from grammar.frames import FRAMES, frame
from grammar.lexicalise import Lexicalisation, NounSlot, VerbSlot, bare_example, lexicalise
from grammar.linearise import (
    HEAD_FINAL, HEAD_INITIAL, OPTIONAL_KINDS, Token, clause_rule, head_final_tokens, head_initial_tokens, noun_rule,
    realise, token_clause, word_of,
)
from grammar.rules import TABLE_4
from grammar.structure import Clause, clause_paths, noun_paths, parse_skeleton

# sha256 of the canonical JSON (conftest.sha256_json) of [[frame_id, english_tokens, zapanese_tokens], ...] for
# the 506 frames in id order, where the token lists are the research code's `lexicalise.english_tokens(clause)`
# and `lexicalise.zapanese_tokens(clause)`: lists of [kind, path].
TEMPLATES_SHA256 = "8fc4ab8dc067450fa612a21c48f0463f2cce55bd5d5ff3ea547d69d49f71c660"

TERMINALS = {"DET": "Det?", "ADJ": "Adj?", "N": "N", "REL": "REL", "ADV": "Adv?"}
NONTERMINALS = ("S", "DP", "DP1", "DP2", "RC")


def test_constants() -> None:
    assert (HEAD_INITIAL, HEAD_FINAL) == ("head_initial", "head_final")
    assert OPTIONAL_KINDS == {"DET", "ADJ", "ADV"}


def test_templates_equal_the_research_code(sha256_json) -> None:
    templates = [[f.frame_id, head_initial_tokens(f.clause), head_final_tokens(f.clause)] for f in FRAMES]
    assert sha256_json(templates) == TEMPLATES_SHA256


# ----------------------------------------------------------------------------- against rules.py

@lru_cache(maxsize=None)
def expansions(symbol: str, budget: int) -> frozenset[tuple[tuple[str, ...], tuple[str, ...]]]:
    """Every (head-initial, head-final) terminal string pair that Table 4 derives from ``symbol``.

    A plain synchronous expansion of the rule table, independent of the tree types and of linearise.py: both
    sides of a rule are expanded with the same choice for each non-terminal. ``budget`` bounds how many relative
    clauses may be nested. ``REL`` and the word classes are left as terminal symbols.
    """
    lhs = "DP" if symbol.startswith("DP") else symbol
    out = set()
    for rule in TABLE_4:
        if rule.lhs != lhs:
            continue
        opens_rc = "RC" in rule.head_initial
        if opens_rc and budget == 0:
            continue
        children = [s for s in rule.head_initial if s in NONTERMINALS]
        choices = [expansions(child, budget - 1 if opens_rc else budget) for child in children]
        for combination in itertools.product(*choices):
            bound = dict(zip(children, combination))
            initial = tuple(t for s in rule.head_initial for t in (bound[s][0] if s in bound else (s,)))
            final = tuple(t for s in rule.head_final for t in (bound[s][1] if s in bound else (s,)))
            out.add((initial, final))
    return frozenset(out)


def terminal_strings(clause: Clause) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The two token sequences of a tree, written with the terminal symbols of Table 4."""
    vclass = {path: c.vclass for path, c in clause_paths(clause)}

    def symbols(tokens: list[Token]) -> tuple[str, ...]:
        return tuple(vclass[path] if kind == "V" else TERMINALS[kind] for kind, path in tokens)

    return symbols(head_initial_tokens(clause)), symbols(head_final_tokens(clause))


def test_linearisers_generate_exactly_the_language_of_table_4() -> None:
    """Frames of depth <= 2 are the 110 sentence types Table 4 derives with at most two nested relative clauses;
    with three, the 506 of the whole table. Both sides of every frame must be one synchronous derivation."""
    assert {terminal_strings(f.clause) for f in FRAMES if f.depth <= 2} == expansions("S", 2)
    assert len(expansions("S", 2)) == 110
    assert {terminal_strings(f.clause) for f in FRAMES} == expansions("S", 3)
    assert len(expansions("S", 3)) == 506


def test_every_structural_rule_of_table_4_is_used() -> None:
    used = set()
    for f in FRAMES[:110]:
        used |= {clause_rule(c) for _, c in clause_paths(f.clause)}
        used |= {noun_rule(n) for _, n in noun_paths(f.clause)}
    assert used == set(TABLE_4[:7])         # the eighth row, REL -> which | who, is lexical


def test_rule_of_each_node() -> None:
    tree = parse_skeleton("N [_ V] V N [_ V N [N V _]]")
    assert [clause_rule(c).description for _, c in clause_paths(tree)] == [
        "transitive", "subject gap, intransitive", "subject gap, transitive", "object gap"]
    assert [noun_rule(n).description for _, n in noun_paths(tree)] == [
        "relative clause", "relative clause", "relative clause", "noun phrase"]
    assert clause_rule(parse_skeleton("N V")).description == "intransitive"


def test_head_final_side_is_a_permutation_of_the_head_initial_side() -> None:
    """Sec 3.1: "the head-final translation is an algorithmic permutation of the head-initial string"."""
    rng = random.Random(0)
    for f in FRAMES:
        initial, final = head_initial_tokens(f.clause), head_final_tokens(f.clause)
        assert sorted(initial) == sorted(final) and len(set(initial)) == len(initial)
        pair = realise(f.clause, lexicalise(f.clause, rng))
        assert sorted(pair.head_initial) == sorted(pair.head_final)
        assert sorted(pair.source) == list(range(len(pair.head_initial)))
        assert all(pair.head_final[j] == pair.head_initial[i] for j, i in enumerate(pair.source))
        assert all(pair.head_final_tokens[j] == pair.head_initial_tokens[i] for j, i in enumerate(pair.source))


# ----------------------------------------------------------------------------- examples of the paper

def sentence(skeleton: str, nouns: list[tuple], verbs: list[tuple]) -> tuple[str, str]:
    """Both sides of a hand-lexicalised tree; nouns and verbs are given in head-initial order of their paths."""
    tree = parse_skeleton(skeleton)
    noun_slots = {path: NounSlot(*words) for (path, _), words in zip(noun_paths(tree), nouns, strict=True)}
    lex = Lexicalisation(noun_slots, {})
    for (path, clause), (lemma, adverb) in zip(clause_paths(tree), verbs, strict=True):
        controller = f"{path}.subj" if clause.subj is not None else path.rsplit(".", 1)[0]
        lex.verbs[path] = VerbSlot(lemma, adverb, controller)
    return realise(tree, lex).strings()


def test_example_of_section_3_2() -> None:
    """'the dog which admires birds chases this cat' is a (1,0)."""
    assert sentence("N [_ V N] V N",
                    [("dog", "sg", "the", None, "which"), ("bird", "pl", None, None), ("cat", "sg", "this", None)],
                    [("chases", None), ("admires", None)]) == (
        "the dog which admires birds chases this cat", "the birds admires which dog this cat chases")


def test_appendix_a_relative_clause_precedes_the_noun_and_determiner_stays_first() -> None:
    """App. A: 'dog [which birds admire]' -> '[birds admire which] dog'; 'the [dog [which this cat hugs]]' ->
    'the [this cat hugs which] dog'."""
    assert sentence("N [N V _] V", [("dog", "sg", None, None, "which"), ("bird", "pl", None, None)],
                    [("sleeps", None), ("admires", None)]) == (
        "dog which birds admire sleeps", "birds admire which dog sleeps")
    assert sentence("N [N V _] V", [("dog", "sg", "the", None, "which"), ("cat", "sg", "this", None)],
                    [("sleeps", None), ("hugs", None)]) == (
        "the dog which this cat hugs sleeps", "the this cat hugs which dog sleeps")


def test_appendix_a_gap_types_collapse_on_the_head_final_side() -> None:
    """App. A: an object-gap and a subject-gap relative clause with the same words have one head-final form."""
    nouns = [("dog", "pl", None, None, "which"), ("bird", "pl", None, None)]
    verbs = [("sleeps", None), ("admires", None)]
    object_gap = sentence("N [N V _] V", nouns, verbs)
    subject_gap = sentence("N [_ V N] V", nouns, verbs)
    assert (object_gap[0], subject_gap[0]) == ("dogs which birds admire sleep", "dogs which admire birds sleep")
    assert object_gap[1] == subject_gap[1] == "birds admire which dogs sleep"


def test_adverb_follows_the_verb_in_english_and_precedes_it_in_zapanese() -> None:
    """Table 3 caption, with an adjective and a relativizer other than ``which``."""
    assert sentence("N [_ V] V N", [("cat", "pl", "these", "big", "who"), ("dog", "sg", None, "shy")],
                    [("chases", "quietly"), ("sleeps", "daily")]) == (
        "these big cats who sleep daily chase quietly shy dog",
        "these daily sleep who big cats shy dog quietly chase")


def test_bare_examples_of_named_frames() -> None:
    """The bare examples of the frames used in the paper's figures, as listed in the research code's frames.csv."""
    examples = {
        "F002": ("the aardvark admires the bird", "the aardvark the bird admires"),
        "F006": ("the aardvark which arrives admires the bird", "the arrives which aardvark the bird admires"),
        "F007": ("the aardvark which bites the bird admires the cat", "the the bird bites which aardvark the cat admires"),
        "F031": ("the aardvark which admires the bird which bites the cat arrives",
                 "the the the cat bites which bird admires which aardvark arrives"),
        "F033": ("the aardvark which the bird which bites the cat admires arrives",
                 "the the the cat bites which bird admires which aardvark arrives"),
        "F037": ("the aardvark which bites the bird which arrives admires the cat",
                 "the the arrives which bird bites which aardvark the cat admires"),
        "F038": ("the aardvark which the bird which arrives bites admires the cat",
                 "the the arrives which bird bites which aardvark the cat admires"),
    }
    for frame_id, expected in examples.items():
        tree = frame(frame_id).clause
        assert realise(tree, bare_example(tree)).strings() == expected


# ----------------------------------------------------------------------------- slots

def test_realise_drops_empty_optional_slots() -> None:
    tree = frame("F006").clause
    lex = Lexicalisation(
        {"S.subj": NounSlot("cat", "pl", None, "big", "who"), "S.obj": NounSlot("dog", "sg", "every", None)},
        {"S": VerbSlot("chases", None, "S.subj"), "S.subj.rc_sgap": VerbSlot("sleeps", "daily", "S.subj")})
    pair = realise(tree, lex)
    assert pair.head_initial_tokens == (
        ("ADJ", "S.subj"), ("N", "S.subj"), ("REL", "S.subj"), ("V", "S.subj.rc_sgap"), ("ADV", "S.subj.rc_sgap"),
        ("V", "S"), ("DET", "S.obj"), ("N", "S.obj"))
    assert pair.head_initial == ("big", "cats", "who", "sleep", "daily", "chase", "every", "dog")
    assert pair.head_final == ("daily", "sleep", "who", "big", "cats", "every", "dog", "chase")
    assert pair.source == (4, 3, 2, 0, 1, 6, 7, 5)


def test_realise_is_the_template_with_words_substituted_for_every_frame() -> None:
    """Each side is its template in order, minus the optional slots whose word is None, with ``word_of`` substituted."""
    rng = random.Random(1)
    for f in FRAMES:
        lex = lexicalise(f.clause, rng)
        pair = realise(f.clause, lex)
        for template, tokens, words in ((head_initial_tokens(f.clause), pair.head_initial_tokens, pair.head_initial),
                                        (head_final_tokens(f.clause), pair.head_final_tokens, pair.head_final)):
            kept = [t for t in template if word_of(t, lex) is not None]
            assert list(tokens) == kept and list(words) == [word_of(t, lex) for t in kept]
            assert {t for t in template if t not in kept} <= {t for t in template if t[0] in OPTIONAL_KINDS}


def test_token_clause() -> None:
    tree = frame("F038").clause                 # N [N [_ V] V _] V N
    clauses = {token: token_clause(token, tree) for token in head_initial_tokens(tree)}
    assert clauses[("N", "S.subj")] == "S" and clauses[("V", "S")] == "S" and clauses[("DET", "S.obj")] == "S"
    assert clauses[("REL", "S.subj")] == "S.subj.rc_ogap"                   # a relativizer opens its clause
    assert clauses[("ADJ", "S.subj.rc_ogap.subj")] == "S.subj.rc_ogap"
    assert clauses[("REL", "S.subj.rc_ogap.subj")] == "S.subj.rc_ogap.subj.rc_sgap"
    assert clauses[("ADV", "S.subj.rc_ogap.subj.rc_sgap")] == "S.subj.rc_ogap.subj.rc_sgap"
    assert set(clauses.values()) == {path for path, _ in clause_paths(tree)}
