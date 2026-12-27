"""The eight verb-closure contrasts of Experiment 5 and the positions each pair is patched and read at.

A contrast is two frames. The **adjective sentence** has an adjective where the **verb sentence** has a transitive
verb (the *swapped word*); every other head-initial word up to the *shared verb* is the same word at the same
position. In the adjective sentence the shared verb closes an inner clause, in the verb sentence an outer one.

This module builds the two sentences of a contrast from one word assignment (:data:`Words`) in either variant, and
:func:`layout` returns the positions and tokens the measurements need, after asserting the properties the design
relies on. The seeded word assignments of the experiment are drawn by ``pairs.py``.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import lru_cache

from experiments.exp5.config import BARE, CONTRAST_NAMES, DET, VARIANTS
from grammar.frame_ids import FRAME_SKELETONS
from grammar.frames import frame
from grammar.lexicalise import Lexicalisation, NounSlot, Rates, VerbSlot, lexicalise
from grammar.lexicon import NOUNS, RELATIVIZERS, SINGULAR, V_DP_VERBS, V_IN_VERBS
from grammar.linearise import SentencePair, realise
from grammar.structure import Clause, parse_skeleton
from grammar.vocab import sequence

Words = Mapping[str, str]
"""Word assignment of a pair, the same for every contrast and variant.

- ``n1`` .. ``n4``: nouns (singular forms), in head-initial order of the sentences that use them.
- ``d1`` .. ``d4``: the determiner of ``n1`` .. ``n4`` in the ``det`` variant.
- ``adj``: the adjective of the adjective sentence; ``vx``: the transitive verb the verb sentence has in its place
  (the *swapped verb*).
- ``vb``: the *shared verb*, transitive.
- ``vy``, ``vc``: further transitive verbs of C3 to C5; ``vm``, ``vo``: the matrix verb of the adjective sentence
  and the verb of the object's relative clause in the trained contrasts.
- ``vin``, ``vin2``: intransitive verbs.
- ``r1``, ``r2``, ``r3``: relativizers, in head-initial order of the relative clauses.
"""

WORD_KEYS: tuple[str, ...] = ("n1", "n2", "n3", "n4", "d1", "d2", "d3", "d4", "adj", "vx", "vb", "vy", "vc", "vm", "vo",
                              "vin", "vin2", "r1", "r2", "r3")
"""Every key of :data:`Words`."""

EXAMPLE: Words = {"n1": "dog", "n2": "cat", "n3": "owl", "n4": "bird", "d1": "the", "d2": "this", "d3": "every", "d4": "the",
                  "adj": "angry", "vx": "hugs", "vb": "chases", "vy": "sees", "vc": "follows", "vm": "admires", "vo": "watches",
                  "vin": "vanishes", "vin2": "naps", "r1": "which", "r2": "who", "r3": "which"}
"""The words of the README's example sentences and of the design figures."""

_NOUNS: frozenset[str] = frozenset(singular for singular, _ in NOUNS)
_TRANSITIVE: frozenset[str] = frozenset(singular for singular, _ in V_DP_VERBS)
_INTRANSITIVE: frozenset[str] = frozenset(singular for singular, _ in V_IN_VERBS)
_FRAME_OF: Mapping[str, str] = {skeleton: frame_id for frame_id, skeleton in FRAME_SKELETONS.items()}
"""Skeleton -> frame id."""


def _noun(lemma: str, adj: str | None = None, rel: str | None = None) -> NounSlot:
    return NounSlot(lemma, SINGULAR, None, adj, rel)


def _verb(lemma: str, controller: str) -> VerbSlot:
    return VerbSlot(lemma, None, controller)


# Each builder returns the lexicalisations of the adjective sentence and of the verb sentence, without determiners.
# The comment gives the two skeletons with the words in place.

def _c1(w: Words) -> tuple[Lexicalisation, Lexicalisation]:
    # n1 [r1 ADJ n2 vb _] vin                      n1 [r1 _ vx n2] vb n3
    a = Lexicalisation({"S.subj": _noun(w["n1"], rel=w["r1"]), "S.subj.rc_ogap.subj": _noun(w["n2"], adj=w["adj"])},
                       {"S": _verb(w["vin"], "S.subj"), "S.subj.rc_ogap": _verb(w["vb"], "S.subj.rc_ogap.subj")})
    v = Lexicalisation({"S.subj": _noun(w["n1"], rel=w["r1"]), "S.subj.rc_sgap.obj": _noun(w["n2"]), "S.obj": _noun(w["n3"])},
                       {"S": _verb(w["vb"], "S.subj"), "S.subj.rc_sgap": _verb(w["vx"], "S.subj")})
    return a, v


def _c2(w: Words) -> tuple[Lexicalisation, Lexicalisation]:
    # n1 [r1 ADJ n2 [r2 _ vin2] vb _] vin          n1 [r1 _ vx n2 [r2 _ vin2]] vb n3
    a = Lexicalisation({"S.subj": _noun(w["n1"], rel=w["r1"]), "S.subj.rc_ogap.subj": _noun(w["n2"], adj=w["adj"], rel=w["r2"])},
                       {"S": _verb(w["vin"], "S.subj"), "S.subj.rc_ogap": _verb(w["vb"], "S.subj.rc_ogap.subj"),
                        "S.subj.rc_ogap.subj.rc_sgap": _verb(w["vin2"], "S.subj.rc_ogap.subj")})
    v = Lexicalisation({"S.subj": _noun(w["n1"], rel=w["r1"]), "S.subj.rc_sgap.obj": _noun(w["n2"], rel=w["r2"]), "S.obj": _noun(w["n3"])},
                       {"S": _verb(w["vb"], "S.subj"), "S.subj.rc_sgap": _verb(w["vx"], "S.subj"),
                        "S.subj.rc_sgap.obj.rc_sgap": _verb(w["vin2"], "S.subj.rc_sgap.obj")})
    return a, v


def _c3(w: Words) -> tuple[Lexicalisation, Lexicalisation]:
    # n1 [r1 _ vy n2 [r2 ADJ n3 vb _]] vin         n1 [r1 _ vy n2 [r2 _ vx n3]] vb n4
    a = Lexicalisation({"S.subj": _noun(w["n1"], rel=w["r1"]), "S.subj.rc_sgap.obj": _noun(w["n2"], rel=w["r2"]),
                        "S.subj.rc_sgap.obj.rc_ogap.subj": _noun(w["n3"], adj=w["adj"])},
                       {"S": _verb(w["vin"], "S.subj"), "S.subj.rc_sgap": _verb(w["vy"], "S.subj"),
                        "S.subj.rc_sgap.obj.rc_ogap": _verb(w["vb"], "S.subj.rc_sgap.obj.rc_ogap.subj")})
    v = Lexicalisation({"S.subj": _noun(w["n1"], rel=w["r1"]), "S.subj.rc_sgap.obj": _noun(w["n2"], rel=w["r2"]),
                        "S.subj.rc_sgap.obj.rc_sgap.obj": _noun(w["n3"]), "S.obj": _noun(w["n4"])},
                       {"S": _verb(w["vb"], "S.subj"), "S.subj.rc_sgap": _verb(w["vy"], "S.subj"),
                        "S.subj.rc_sgap.obj.rc_sgap": _verb(w["vx"], "S.subj.rc_sgap.obj")})
    return a, v


def _c4(w: Words) -> tuple[Lexicalisation, Lexicalisation]:
    # n1 [r1 n2 [r2 ADJ n3 vb _] vc _] vin         n1 [r1 n2 [r2 _ vx n3] vb _] vin
    a = Lexicalisation({"S.subj": _noun(w["n1"], rel=w["r1"]), "S.subj.rc_ogap.subj": _noun(w["n2"], rel=w["r2"]),
                        "S.subj.rc_ogap.subj.rc_ogap.subj": _noun(w["n3"], adj=w["adj"])},
                       {"S": _verb(w["vin"], "S.subj"), "S.subj.rc_ogap": _verb(w["vc"], "S.subj.rc_ogap.subj"),
                        "S.subj.rc_ogap.subj.rc_ogap": _verb(w["vb"], "S.subj.rc_ogap.subj.rc_ogap.subj")})
    v = Lexicalisation({"S.subj": _noun(w["n1"], rel=w["r1"]), "S.subj.rc_ogap.subj": _noun(w["n2"], rel=w["r2"]),
                        "S.subj.rc_ogap.subj.rc_sgap.obj": _noun(w["n3"])},
                       {"S": _verb(w["vin"], "S.subj"), "S.subj.rc_ogap": _verb(w["vb"], "S.subj.rc_ogap.subj"),
                        "S.subj.rc_ogap.subj.rc_sgap": _verb(w["vx"], "S.subj.rc_ogap.subj")})
    return a, v


def _c5(w: Words) -> tuple[Lexicalisation, Lexicalisation]:
    # n1 vy n2 [r1 n3 [r2 ADJ n4 vb _] vc _]       n1 vy n2 [r1 n3 [r2 _ vx n4] vb _]
    a = Lexicalisation({"S.subj": _noun(w["n1"]), "S.obj": _noun(w["n2"], rel=w["r1"]), "S.obj.rc_ogap.subj": _noun(w["n3"], rel=w["r2"]),
                        "S.obj.rc_ogap.subj.rc_ogap.subj": _noun(w["n4"], adj=w["adj"])},
                       {"S": _verb(w["vy"], "S.subj"), "S.obj.rc_ogap": _verb(w["vc"], "S.obj.rc_ogap.subj"),
                        "S.obj.rc_ogap.subj.rc_ogap": _verb(w["vb"], "S.obj.rc_ogap.subj.rc_ogap.subj")})
    v = Lexicalisation({"S.subj": _noun(w["n1"]), "S.obj": _noun(w["n2"], rel=w["r1"]), "S.obj.rc_ogap.subj": _noun(w["n3"], rel=w["r2"]),
                        "S.obj.rc_ogap.subj.rc_sgap.obj": _noun(w["n4"])},
                       {"S": _verb(w["vy"], "S.subj"), "S.obj.rc_ogap": _verb(w["vb"], "S.obj.rc_ogap.subj"),
                        "S.obj.rc_ogap.subj.rc_sgap": _verb(w["vx"], "S.obj.rc_ogap.subj")})
    return a, v


def _c1_trained(w: Words) -> tuple[Lexicalisation, Lexicalisation]:
    # n1 [r1 ADJ n2 vb _] vm n3 [r2 _ vo n4 [r3 _ vin]]      n1 [r1 _ vx n2] vb n3 [r2 _ vo n4 [r3 _ vin]]
    object_nouns = {"S.obj": _noun(w["n3"], rel=w["r2"]), "S.obj.rc_sgap.obj": _noun(w["n4"], rel=w["r3"])}
    object_verbs = {"S.obj.rc_sgap": _verb(w["vo"], "S.obj"), "S.obj.rc_sgap.obj.rc_sgap": _verb(w["vin"], "S.obj.rc_sgap.obj")}
    a = Lexicalisation({"S.subj": _noun(w["n1"], rel=w["r1"]), "S.subj.rc_ogap.subj": _noun(w["n2"], adj=w["adj"]), **object_nouns},
                       {"S": _verb(w["vm"], "S.subj"), "S.subj.rc_ogap": _verb(w["vb"], "S.subj.rc_ogap.subj"), **object_verbs})
    v = Lexicalisation({"S.subj": _noun(w["n1"], rel=w["r1"]), "S.subj.rc_sgap.obj": _noun(w["n2"]), **object_nouns},
                       {"S": _verb(w["vb"], "S.subj"), "S.subj.rc_sgap": _verb(w["vx"], "S.subj"), **object_verbs})
    return a, v


def _c2_trained(w: Words) -> tuple[Lexicalisation, Lexicalisation]:
    # n1 [r1 ADJ n2 [r2 _ vin2] vb _] vm n3 [r3 _ vin]       n1 [r1 _ vx n2 [r2 _ vin2]] vb n3 [r3 _ vin]
    object_nouns = {"S.obj": _noun(w["n3"], rel=w["r3"])}
    object_verbs = {"S.obj.rc_sgap": _verb(w["vin"], "S.obj")}
    a = Lexicalisation({"S.subj": _noun(w["n1"], rel=w["r1"]), "S.subj.rc_ogap.subj": _noun(w["n2"], adj=w["adj"], rel=w["r2"]), **object_nouns},
                       {"S": _verb(w["vm"], "S.subj"), "S.subj.rc_ogap": _verb(w["vb"], "S.subj.rc_ogap.subj"),
                        "S.subj.rc_ogap.subj.rc_sgap": _verb(w["vin2"], "S.subj.rc_ogap.subj"), **object_verbs})
    v = Lexicalisation({"S.subj": _noun(w["n1"], rel=w["r1"]), "S.subj.rc_sgap.obj": _noun(w["n2"], rel=w["r2"]), **object_nouns},
                       {"S": _verb(w["vb"], "S.subj"), "S.subj.rc_sgap": _verb(w["vx"], "S.subj"),
                        "S.subj.rc_sgap.obj.rc_sgap": _verb(w["vin2"], "S.subj.rc_sgap.obj"), **object_verbs})
    return a, v


def _c3_trained(w: Words) -> tuple[Lexicalisation, Lexicalisation]:
    # n1 [r1 _ vy n2 [r2 ADJ n3 vb _]] vm n4 [r3 _ vin]      n1 [r1 _ vy n2 [r2 _ vx n3]] vb n4 [r3 _ vin]
    object_nouns = {"S.obj": _noun(w["n4"], rel=w["r3"])}
    object_verbs = {"S.obj.rc_sgap": _verb(w["vin"], "S.obj")}
    a = Lexicalisation({"S.subj": _noun(w["n1"], rel=w["r1"]), "S.subj.rc_sgap.obj": _noun(w["n2"], rel=w["r2"]),
                        "S.subj.rc_sgap.obj.rc_ogap.subj": _noun(w["n3"], adj=w["adj"]), **object_nouns},
                       {"S": _verb(w["vm"], "S.subj"), "S.subj.rc_sgap": _verb(w["vy"], "S.subj"),
                        "S.subj.rc_sgap.obj.rc_ogap": _verb(w["vb"], "S.subj.rc_sgap.obj.rc_ogap.subj"), **object_verbs})
    v = Lexicalisation({"S.subj": _noun(w["n1"], rel=w["r1"]), "S.subj.rc_sgap.obj": _noun(w["n2"], rel=w["r2"]),
                        "S.subj.rc_sgap.obj.rc_sgap.obj": _noun(w["n3"]), **object_nouns},
                       {"S": _verb(w["vb"], "S.subj"), "S.subj.rc_sgap": _verb(w["vy"], "S.subj"),
                        "S.subj.rc_sgap.obj.rc_sgap": _verb(w["vx"], "S.subj.rc_sgap.obj"), **object_verbs})
    return a, v


@lru_cache(maxsize=None)
def _tree(skeleton: str) -> Clause:
    return parse_skeleton(skeleton)


@lru_cache(maxsize=None)
def _reference(skeleton: str) -> Lexicalisation:
    """What the grammar's own sampler draws for a skeleton, without optional words: the slots a lexicalisation must have."""
    return lexicalise(_tree(skeleton), random.Random(0), Rates(plural=0.0, det=0.0, adj=0.0, adv=0.0))


def check_structure(skeleton: str, lex: Lexicalisation) -> None:
    """Assert that a hand-built lexicalisation has the slots ``grammar.lexicalise`` gives the skeleton.

    The noun paths and verb paths are the same; every verb has the same controller and a verb of the same class
    (transitive or intransitive); every noun is singular and has a relativizer exactly where the skeleton has a
    relative clause.

    Parameters
    ----------
    skeleton : str
    lex : Lexicalisation

    Raises
    ------
    AssertionError

    Examples
    --------
    >>> adjective, verb = _c1(EXAMPLE)
    >>> check_structure("N [N V _] V", adjective)
    >>> try:
    ...     check_structure("N [N V _] V", verb)
    ... except AssertionError:
    ...     print("the verb sentence does not have this skeleton")
    the verb sentence does not have this skeleton
    """
    reference = _reference(skeleton)
    assert set(lex.nouns) == set(reference.nouns), (skeleton, sorted(set(lex.nouns) ^ set(reference.nouns)))
    assert set(lex.verbs) == set(reference.verbs), (skeleton, sorted(set(lex.verbs) ^ set(reference.verbs)))
    for path, slot in lex.verbs.items():
        expected = reference.verbs[path]
        assert slot.controller == expected.controller, (skeleton, path, slot.controller, expected.controller)
        assert (slot.lemma in _TRANSITIVE) == (expected.lemma in _TRANSITIVE), (skeleton, path, slot.lemma)
        assert (slot.lemma in _INTRANSITIVE) == (expected.lemma in _INTRANSITIVE), (skeleton, path, slot.lemma)
    for path, slot in lex.nouns.items():
        assert slot.number == SINGULAR and slot.lemma in _NOUNS, (skeleton, path, slot)
        assert (slot.rel is None) == (reference.nouns[path].rel is None), (skeleton, path, slot)


def with_determiners(lex: Lexicalisation, determiners: Mapping[str, str], bare_noun: str) -> Lexicalisation:
    """The ``det`` variant of a lexicalisation: a determiner on every noun but one.

    Parameters
    ----------
    lex : Lexicalisation
        Without determiners.
    determiners : Mapping[str, str]
        Noun lemma -> its determiner.
    bare_noun : str
        Lemma of the noun inside the swapped clause, which stays bare.

    Returns
    -------
    Lexicalisation

    Examples
    --------
    >>> lex = with_determiners(_c1(EXAMPLE)[1], {"dog": "the", "cat": "this", "owl": "every"}, "cat")
    >>> [(slot.det, slot.lemma) for slot in lex.nouns.values()]
    [('the', 'dog'), (None, 'cat'), ('every', 'owl')]
    """
    nouns = {path: NounSlot(slot.lemma, slot.number, None if slot.lemma == bare_noun else determiners[slot.lemma], slot.adj, slot.rel)
             for path, slot in lex.nouns.items()}
    return Lexicalisation(nouns, lex.verbs)


@dataclass(frozen=True)
class Contrast:
    """Two frames whose sentences differ, up to the shared verb, in one word only.

    Parameters
    ----------
    name : str
        ``C1`` to ``C5``, ``C1-trained`` to ``C3-trained`` (``config.CONTRAST_NAMES``).
    closes_adjective, closes_verb : str
        The clause the shared verb closes in the adjective sentence and in the verb sentence.
    note : str
        What sets the contrast apart from the others with the same two clauses; empty for C1 and C3.
    frame_adjective, frame_verb : str
        Frame ids; the adjective sentence's frame is used with an adjective on one noun.
    skeleton_adjective, skeleton_verb : str
        The frames' skeletons (``grammar.frame_ids``).
    trained_adjective, trained_verb : bool
        Whether the frame is a construction of the paper's training mixture.
    lexicalisations : Callable
        Word assignment -> the lexicalisations of the adjective sentence and of the verb sentence, bare.
    base : str or None
        For a trained contrast, the contrast it shares its words up to the shared verb with.

    Examples
    --------
    >>> c = contrast("C1-trained")
    >>> c.frame_adjective, c.frame_verb, c.trained_adjective, c.trained_verb, c.base
    ('F081', 'F079', True, True, 'C1')
    >>> c.closes
    'relative clause 1 / matrix clause'
    """

    name: str
    closes_adjective: str
    closes_verb: str
    note: str
    frame_adjective: str
    frame_verb: str
    skeleton_adjective: str
    skeleton_verb: str
    trained_adjective: bool
    trained_verb: bool
    lexicalisations: Callable[[Words], tuple[Lexicalisation, Lexicalisation]]
    base: str | None = None

    @property
    def closes(self) -> str:
        """``<clause in the adjective sentence> / <clause in the verb sentence>``, as in the README's table."""
        return f"{self.closes_adjective} / {self.closes_verb}"

    def build(self, words: Words, variant: str = BARE) -> tuple[SentencePair, SentencePair]:
        """The adjective sentence and the verb sentence for one word assignment.

        Parameters
        ----------
        words : Words
        variant : str
            ``"bare"``: no determiners. ``"det"``: determiner ``d<k>`` on noun ``n<k>`` for every noun outside the
            swapped clause, so the same noun has the same determiner in both sentences.

        Returns
        -------
        tuple[SentencePair, SentencePair]
            ``(adjective sentence, verb sentence)``.

        Raises
        ------
        AssertionError
            When a lexicalisation does not have the structure of its skeleton (:func:`check_structure`).

        Examples
        --------
        >>> adjective, verb = contrast("C1").build(EXAMPLE)
        >>> adjective.strings()
        ('dog which angry cat chases vanishes', 'angry cat chases which dog vanishes')
        >>> verb.strings()
        ('dog which hugs cat chases owl', 'cat hugs which dog owl chases')
        >>> [sentence.strings()[0] for sentence in contrast("C1").build(EXAMPLE, "det")]
        ['the dog which angry cat chases vanishes', 'the dog which hugs cat chases every owl']
        >>> [sentence.strings()[0] for sentence in contrast("C1-trained").build(EXAMPLE)]  # doctest: +NORMALIZE_WHITESPACE
        ['dog which angry cat chases admires owl who watches bird which vanishes',
         'dog which hugs cat chases owl who watches bird which vanishes']
        """
        assert variant in VARIANTS, variant
        adjective, verb = self.lexicalisations(words)
        check_structure(self.skeleton_adjective, adjective)
        check_structure(self.skeleton_verb, verb)
        if variant == DET:
            determiners = {words[f"n{k}"]: words[f"d{k}"] for k in range(1, 5)}
            (bare_noun,) = [slot.lemma for slot in adjective.nouns.values() if slot.adj is not None]
            adjective, verb = with_determiners(adjective, determiners, bare_noun), with_determiners(verb, determiners, bare_noun)
        return realise(_tree(self.skeleton_adjective), adjective), realise(_tree(self.skeleton_verb), verb)


CONTRASTS: tuple[Contrast, ...] = (
    Contrast("C1", "relative clause 1", "matrix clause", "",
             "F005", "F007", "N [N V _] V", "N [_ V N] V N", False, False, _c1),
    Contrast("C2", "relative clause 1", "matrix clause", "after an inner clause",
             "F030", "F037", "N [N [_ V] V _] V", "N [_ V N [_ V]] V N", True, False, _c2),
    Contrast("C3", "relative clause 2", "matrix clause", "",
             "F032", "F039", "N [_ V N [N V _]] V", "N [_ V N [_ V N]] V N", True, False, _c3),
    Contrast("C4", "relative clause 2", "relative clause 1", "on the subject",
             "F034", "F033", "N [N [N V _] V _] V", "N [N [_ V N] V _] V", True, True, _c4),
    Contrast("C5", "relative clause 2", "relative clause 1", "on the object",
             "F050", "F049", "N V N [N [N V _] V _]", "N V N [N [_ V N] V _]", True, True, _c5),
    Contrast("C1-trained", "relative clause 1", "matrix clause", "as C1, inside (1,2)",
             "F081", "F079", "N [N V _] V N [_ V N [_ V]]", "N [_ V N] V N [_ V N [_ V]]", True, True, _c1_trained, "C1"),
    Contrast("C2-trained", "relative clause 1", "matrix clause", "as C2, inside (2,1)",
             "F062", "F061", "N [N [_ V] V _] V N [_ V]", "N [_ V N [_ V]] V N [_ V]", True, True, _c2_trained, "C2"),
    Contrast("C3-trained", "relative clause 2", "matrix clause", "as C3, inside (2,1)",
             "F068", "F067", "N [_ V N [N V _]] V N [_ V]", "N [_ V N [_ V N]] V N [_ V]", True, True, _c3_trained, "C3"),
)
"""The eight contrasts, in the order of the README's table: frame ids, skeletons and whether each frame is in the
training mixture, all checked against the grammar when this module is imported."""

for _contrast in CONTRASTS:  # the frame ids are those of the skeletons, and the "trained" flags are the grammar's
    for _frame_id, _skeleton, _trained in ((_contrast.frame_adjective, _contrast.skeleton_adjective, _contrast.trained_adjective),
                                           (_contrast.frame_verb, _contrast.skeleton_verb, _contrast.trained_verb)):
        assert _FRAME_OF[_skeleton] == _frame_id, (_contrast.name, _skeleton, _FRAME_OF[_skeleton], _frame_id)
        assert frame(_frame_id).trained == _trained, (_contrast.name, _frame_id, frame(_frame_id).split)
assert tuple(c.name for c in CONTRASTS) == CONTRAST_NAMES


def contrast(name: str) -> Contrast:
    """The contrast with a given name.

    Examples
    --------
    >>> contrast("C4").closes, contrast("C4").note
    ('relative clause 2 / relative clause 1', 'on the subject')
    """
    return CONTRASTS[CONTRAST_NAMES.index(name)]


@dataclass(frozen=True)
class Layout:
    """The positions and tokens of one pair.

    ``<bos>`` is position 0, the head-initial words are positions 1 to n, ``<sep>`` is n + 1, head-final word ``k``
    (counted from 0) is at position n + 2 + k and is predicted at position n + 1 + k. n differs between the two
    sentences in C4, C5 and the trained contrasts (the adjective sentence is one word longer, in both variants) and,
    in the ``det`` variant, in C1 to C3 (the verb sentence is one word longer: its matrix object takes a determiner).
    Only in C1 to C3 without determiners are the two sentences of one length.

    With ``j`` the head-final index of the shared verb in the adjective sentence, the head-final words of the two
    sentences are the same up to index ``j - 3``, and then::

        head-final word       j - 2        j - 1          j
        adjective sentence    adjective    noun           shared verb
        verb sentence         noun         swapped verb   relativizer

    M2 is read in each sentence where the noun has just been written and the relative clause's verb comes next, so
    the two sentences are aligned by the noun and not by the number of head-final words. M0 is read where word
    ``j - 2`` is predicted, the first head-final word on which the two translations differ. The relativizer
    measurement (the first design's M2) is read where word ``j`` is predicted.

    Parameters
    ----------
    swap : int
        Position of the swapped word (the adjective / the swapped verb), the same in both sentences. The relative
        clause's noun is at ``swap + 1`` in both.
    verb : int
        Position of the shared verb, the same in both sentences. The patched positions are 1 to ``verb``; M1 is read here.
    j : int
        Index of the shared verb in the adjective sentence's head-final string.
    n_adjective, n_verb : int
        Number of head-initial words of the adjective sentence and of the verb sentence.
    m2_adjective : int
        ``n_adjective + 1 + j``: the position of the adjective sentence that predicts head-final word ``j`` (the
        shared verb); the last word of its input is the noun. M2 is read here in the adjective sentence.
    m2_verb : int
        ``n_verb + j``: the position of the verb sentence that predicts head-final word ``j - 1`` (the swapped verb);
        the last word of its input is the same noun. M2 is read here in the verb sentence.
    m0_adjective, m0_verb : int
        ``n + j - 1`` of each sentence: the position that predicts head-final word ``j - 2`` (the adjective in the
        adjective sentence, the noun in the verb sentence). The control M0 is read here.
    rel_adjective, rel_verb : int
        ``n + 1 + j`` of each sentence: the position that predicts head-final word ``j`` (the shared verb in the
        adjective sentence, the relativizer in the verb sentence). The relativizer measurement is read here;
        ``rel_adjective`` is ``m2_adjective`` and ``rel_verb`` is ``m2_verb + 1``.
    shared_verb, swapped_verb, adjective, noun : str
        The shared verb and the swapped verb (the two tokens of M2); the adjective and the relative clause's noun
        (the two tokens of M0).
    relativizer : str
        The relativizer that follows the shared verb in the adjective sentence's translation: with the shared verb,
        the two tokens of the relativizer measurement.

    Examples
    --------
    >>> at = layout(*contrast("C1").build(EXAMPLE), EXAMPLE)
    >>> at.same_positions(layout(*contrast("C1-trained").build(EXAMPLE), EXAMPLE))
    False
    >>> at.positions
    (3, 5, 2, 6, 6)
    >>> at.m2("adjective"), at.m2("verb"), at.m0("verb"), at.rel("verb")
    (9, 8, 7, 9)
    """

    swap: int
    verb: int
    j: int
    n_adjective: int
    n_verb: int
    m2_adjective: int
    m2_verb: int
    m0_adjective: int
    m0_verb: int
    rel_adjective: int
    rel_verb: int
    shared_verb: str
    swapped_verb: str
    adjective: str
    noun: str
    relativizer: str

    @property
    def positions(self) -> tuple[int, int, int, int, int]:
        """``(swap, verb, j, n_adjective, n_verb)``: everything about the layout that does not depend on the words."""
        return self.swap, self.verb, self.j, self.n_adjective, self.n_verb

    def same_positions(self, other: Layout) -> bool:
        """Whether two pairs can be batched: the same positions, whatever the words."""
        return self.positions == other.positions

    def m2(self, sentence: str) -> int:
        """The M2 position of ``"adjective"`` (the adjective sentence) or ``"verb"`` (the verb sentence)."""
        return {"adjective": self.m2_adjective, "verb": self.m2_verb}[sentence]

    def m0(self, sentence: str) -> int:
        """The M0 position of ``"adjective"`` or ``"verb"``."""
        return {"adjective": self.m0_adjective, "verb": self.m0_verb}[sentence]

    def rel(self, sentence: str) -> int:
        """The position of the relativizer measurement in ``"adjective"`` or ``"verb"``."""
        return {"adjective": self.rel_adjective, "verb": self.rel_verb}[sentence]


def layout(adjective: SentencePair, verb: SentencePair, words: Words) -> Layout:
    """Positions and tokens of a pair, with the checks that make it a pair of this experiment.

    Asserted, for either variant:

    - the shared verb occurs once per side in each sentence and is at the same head-initial position in both;
    - exactly one earlier position differs: the adjective in the adjective sentence, the swapped verb in the verb
      sentence; the next position holds the relative clause's noun in both;
    - with ``j`` the head-final index of the shared verb in the adjective sentence: the adjective sentence's head-final
      word ``j`` is the shared verb, its word ``j - 1`` the noun and its word ``j - 2`` the adjective; the verb
      sentence's word ``j - 1`` is the swapped verb and its word ``j - 2`` the same noun; the head-final words before
      index ``j - 2`` are identical in the two sentences;
    - the verb sentence's head-final word ``j`` is a relativizer, the one that follows the shared verb in the
      adjective sentence's translation (the relativizer measurement);
    - at each reading position the last word of the input and the word predicted are the ones :class:`Layout` names.

    Parameters
    ----------
    adjective, verb : SentencePair
        The two sentences of a pair (:meth:`Contrast.build`).
    words : Words
        The word assignment they were built from.

    Returns
    -------
    Layout

    Raises
    ------
    AssertionError

    Examples
    --------
    >>> layout(*contrast("C1").build(EXAMPLE), EXAMPLE)  # doctest: +NORMALIZE_WHITESPACE
    Layout(swap=3, verb=5, j=2, n_adjective=6, n_verb=6, m2_adjective=9, m2_verb=8, m0_adjective=7, m0_verb=7,
           rel_adjective=9, rel_verb=9, shared_verb='chases', swapped_verb='hugs', adjective='angry', noun='cat',
           relativizer='which')
    >>> at = layout(*contrast("C4").build(EXAMPLE, "det"), EXAMPLE)
    >>> at.positions, (at.m2_adjective, at.m2_verb), (at.m0_adjective, at.m0_verb), (at.rel_adjective, at.rel_verb), at.noun
    ((7, 9, 4, 11, 10), (16, 14), (14, 13), (16, 15), 'owl')
    """
    shared, swapped, adj = words["vb"], words["vx"], words["adj"]
    for sentence in (adjective, verb):
        assert sentence.head_initial.count(shared) == 1 and sentence.head_final.count(shared) == 1, sentence.strings()
    assert adjective.head_initial.count(adj) == 1 and verb.head_initial.count(swapped) == 1, (adjective.strings(), verb.strings())
    position = adjective.head_initial.index(shared) + 1
    assert verb.head_initial.index(shared) + 1 == position, (adjective.head_initial, verb.head_initial)
    assert adjective.head_initial_tokens[position - 1][0] == "V" and verb.head_initial_tokens[position - 1][0] == "V"
    differing = [k + 1 for k in range(position) if adjective.head_initial[k] != verb.head_initial[k]]
    assert len(differing) == 1, (adjective.head_initial, verb.head_initial)
    swap = differing[0]
    assert adjective.head_initial[swap - 1] == adj and verb.head_initial[swap - 1] == swapped, (adjective.head_initial, verb.head_initial)
    assert adjective.head_initial_tokens[swap - 1][0] == "ADJ" and verb.head_initial_tokens[swap - 1][0] == "V"
    noun = adjective.head_initial[swap]  # the word after the swapped word: the relative clause's noun, in both sentences
    assert swap + 1 < position and verb.head_initial[swap] == noun and noun in _NOUNS, (adjective.head_initial, verb.head_initial)
    assert adjective.head_initial_tokens[swap][0] == "N" and verb.head_initial_tokens[swap][0] == "N"
    final_adjective, final_verb = tuple(adjective.head_final), tuple(verb.head_final)
    j = final_adjective.index(shared)
    assert 2 <= j < min(len(final_adjective), len(final_verb)) - 1, (j, final_adjective, final_verb)
    # the noun-aligned facts of M2 and M0
    assert final_adjective[j - 2:j + 1] == (adj, noun, shared), (j, final_adjective)
    assert final_verb[j - 2:j] == (noun, swapped), (j, final_verb)
    assert final_adjective[:j - 2] == final_verb[:j - 2], (j, final_adjective, final_verb)
    # the fact of the relativizer measurement
    relativizer = final_adjective[j + 1]
    assert relativizer in RELATIVIZERS and adjective.head_final_tokens[j + 1][0] == "REL", final_adjective
    assert final_verb[j] == relativizer and verb.head_final_tokens[j][0] == "REL", (final_adjective, final_verb)
    n_adjective, n_verb = len(adjective.head_initial), len(verb.head_initial)
    found = Layout(swap, position, j, n_adjective, n_verb, m2_adjective=n_adjective + 1 + j, m2_verb=n_verb + j,
                   m0_adjective=n_adjective + j - 1, m0_verb=n_verb + j - 1, rel_adjective=n_adjective + 1 + j, rel_verb=n_verb + 1 + j,
                   shared_verb=shared, swapped_verb=swapped, adjective=adj, noun=noun, relativizer=relativizer)
    # at a reading position the token is the last word of the input, and the token after it is the word the position predicts
    sequence_adjective, sequence_verb = sequence(adjective.head_initial, adjective.head_final), sequence(verb.head_initial, verb.head_final)
    assert sequence_adjective[found.m2_adjective:found.m2_adjective + 2] == [noun, shared], sequence_adjective
    assert sequence_verb[found.m2_verb:found.m2_verb + 2] == [noun, swapped], sequence_verb
    assert sequence_adjective[found.m0_adjective + 1] == adj and sequence_verb[found.m0_verb + 1] == noun
    assert sequence_adjective[n_adjective + 1:found.m0_adjective + 1] == sequence_verb[n_verb + 1:found.m0_verb + 1]  # <sep> and the same words
    assert sequence_adjective[found.rel_adjective + 1] == shared and sequence_verb[found.rel_verb + 1] == relativizer
    assert swap < position <= min(n_adjective, n_verb) < min(found.m0_adjective, found.m0_verb)
    return found
