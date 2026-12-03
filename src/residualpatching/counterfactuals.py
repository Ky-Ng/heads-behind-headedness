"""Original / counterfactual sentence pairs of one frame with disjoint lexical items (Sec 4.1, "Setup").

Sec 4.1: "For each syntactic frame, we randomly sample two lexicalizations to form an original and
counterfactual pair with disjoint lexical items." A pair is made in two steps.

1. The **original** is drawn with ``grammar.lexicalise.lexicalise`` under one of the :data:`SKELETONS`, which
   say which optional slots are filled. It is redrawn while a noun, verb, adjective or adverb occurs twice in
   it, so that every word of the sentence has one head-initial source position.
2. The **counterfactual** replaces every word of the original (:func:`swap_words`): each noun, verb, adjective
   and adverb by a word of the same class that occurs in neither sentence so far, each determiner by a
   determiner of the same number that the original does not use, each relativizer by the relativizer the
   original does not use. Number is kept, so both sentences have the same slots, the same length and the same
   head-final order. There are three determiners per number and two relativizers, so an original that uses
   all three determiners of a number, or both relativizers, has no counterfactual and is redrawn.

Pair ``i`` of a frame comes from ``random.Random(f"patching:{frame_id}:{i}")``, so the pairs are a function of
the frame, the skeleton and ``i`` alone. The first 32 are the stimuli of Fig 4, Table 2 and Fig 6.
"""

from __future__ import annotations

import random
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from grammar.frames import frame
from grammar.lexicalise import Lexicalisation, NounSlot, Rates, VerbSlot, lexicalise
from grammar.lexicon import ADJECTIVES, ADVERBS, DETERMINERS, NOUNS, RELATIVIZERS, VERBS
from grammar.linearise import SentencePair, realise
from grammar.structure import Clause

SKELETONS: Mapping[str, Rates] = MappingProxyType({
    "det": Rates(plural=0.0, det=1.0, adj=0.0, adv=0.0),
    "full": Rates(plural=0.5, det=1.0, adj=1.0, adv=1.0),
})
"""Modification skeleton -> the rates its originals are drawn with.

A skeleton fixes which optional slots of a frame are filled, so all pairs of a frame share one sequence layout.
``det``: every noun singular with a determiner, no adjective, no adverb; the stimuli of Fig 4 and Fig 6.
``full``: a determiner and an adjective on every noun, an adverb on every verb, each noun plural with
probability 0.5 (number changes no position); the stimuli of Table 2, which has rows for adjectives and
adverbs. Sec 3.2 counts the filled optional slots as part of a frame; in the code a frame is the clause tree
and the skeleton is chosen here."""

MAX_TRIES: int = 1000
"""Draws of an original allowed per pair before giving up. Not stated in the paper; the value of the research
code. The frames of the paper need far fewer. Of the 110 frames with at most two nested relative clauses, all
have 32 pairs under ``det``, and all but F127 and F128 under ``full``. Those are two of the sixteen frames with
six nouns, where few originals leave a determiner free and repeat no word; for them one of the 32 pairs runs
out of tries and :func:`lexical_counterfactual` raises."""


@dataclass(frozen=True)
class CounterfactualPair:
    """An original sentence of a frame and its counterfactual, each in both word orders.

    Parameters
    ----------
    frame_id : str
        Frame of both sentences.
    original : SentencePair
        The sentence whose forward pass is patched into (``x_og`` of Sec 3.3).
    counterfactual : SentencePair
        The sentence whose activations are patched in (``x_cf``). Same slots as the original, no word in common.

    Examples
    --------
    >>> pair = pairs_for_frame("F002", "det", 1)[0]
    >>> pair.original.strings()
    ('this cat rescues every vulture', 'this cat every vulture rescues')
    >>> pair.counterfactual.strings()
    ('the aardvark watches the xerus', 'the aardvark the xerus watches')
    """

    frame_id: str
    original: SentencePair
    counterfactual: SentencePair


def repeats_open_class(lex: Lexicalisation) -> bool:
    """Whether a noun, verb, adjective or adverb occurs twice in a lexicalisation.

    Determiners and relativizers may repeat. Nouns and verbs are compared by lemma, so ``cat`` and ``cats``
    count as a repeat.

    Parameters
    ----------
    lex : Lexicalisation

    Returns
    -------
    bool

    Examples
    --------
    >>> twice = Lexicalisation({"S.subj": NounSlot("cat", "sg", "the", None), "S.obj": NounSlot("cat", "pl", "the", None)},
    ...                        {"S": VerbSlot("chases", None, "S.subj")})
    >>> once = Lexicalisation({"S.subj": NounSlot("cat", "sg", "the", None), "S.obj": NounSlot("dog", "sg", "the", None)},
    ...                       {"S": VerbSlot("chases", None, "S.subj")})
    >>> repeats_open_class(twice), repeats_open_class(once)
    (True, False)
    """
    words = [noun.lemma for noun in lex.nouns.values()] + [verb.lemma for verb in lex.verbs.values()]
    words += [noun.adj for noun in lex.nouns.values() if noun.adj is not None]
    words += [verb.adv for verb in lex.verbs.values() if verb.adv is not None]
    return len(set(words)) != len(words)


def _verb_class(lemma: str) -> str:
    """The class of a verb of Table 3.

    Parameters
    ----------
    lemma : str
        Form with a singular subject.

    Returns
    -------
    str
        ``"V_in"`` or ``"V_dp"``.

    Examples
    --------
    >>> _verb_class("sleeps"), _verb_class("chases")
    ('V_in', 'V_dp')
    """
    return next(vclass for vclass, verbs in VERBS.items() if any(singular == lemma for singular, _ in verbs))


def _pick(rng: random.Random, options: list[str], used: set[str], distinct: bool) -> str | None:
    """Draw one of the options that are not in use.

    Parameters
    ----------
    rng : random.Random
        One ``rng.choice`` when an option is free, no draw otherwise.
    options : list[str]
        Candidates, in the order of the lexicon.
    used : set[str]
        Words that may not be drawn.
    distinct : bool
        Add the drawn word to ``used``, so that it is not drawn again.

    Returns
    -------
    str or None
        ``None`` when every option is in use.

    Examples
    --------
    >>> used = {"the", "this"}
    >>> _pick(random.Random(0), ["the", "this", "every"], used, distinct=True), sorted(used)
    ('every', ['every', 'the', 'this'])
    >>> _pick(random.Random(0), ["the", "this", "every"], used, distinct=True) is None
    True
    """
    free = [option for option in options if option not in used]
    if not free:
        return None
    choice = rng.choice(free)
    if distinct:
        used.add(choice)
    return choice


def swap_words(lex: Lexicalisation, rng: random.Random) -> Lexicalisation | None:
    """Replace every word of a lexicalisation by another word of its class.

    The draws, in order. Per noun, in the order of ``lex.nouns``: ``rng.choice`` among the nouns used by neither
    sentence so far; if the noun has a determiner, ``rng.choice`` among the determiners of its number that the
    original does not use; if it has an adjective, ``rng.choice`` among the adjectives used by neither sentence;
    if it has a relativizer, ``rng.choice`` among the relativizers the original does not use. Then per verb, in
    the order of ``lex.verbs``: ``rng.choice`` among the verbs of its class used by neither sentence; if it has
    an adverb, ``rng.choice`` among the adverbs used by neither sentence. A choice among no words makes no draw;
    the other draws of that noun or verb are still made before ``None`` is returned.

    Parameters
    ----------
    lex : Lexicalisation
        The original. No noun, verb, adjective or adverb may repeat in it (:func:`repeats_open_class`).
    rng : random.Random
        Consumed in the order above.

    Returns
    -------
    Lexicalisation or None
        The counterfactual, with the number and the agreement controllers of the original. ``None`` when the
        original uses all three determiners of some noun's number, or both relativizers.

    Examples
    --------
    >>> from grammar.structure import parse_skeleton
    >>> tree = parse_skeleton("N [_ V] V N")
    >>> original = lexicalise(tree, random.Random("patching:F006:0"), SKELETONS["det"])
    >>> swapped = swap_words(original, random.Random(0))
    >>> original.nouns["S.subj"]
    NounSlot(lemma='owl', number='sg', det='every', adj=None, rel='who')
    >>> swapped.nouns["S.subj"]
    NounSlot(lemma='newt', number='sg', det='the', adj=None, rel='which')
    >>> realise(tree, original).head_initial, realise(tree, swapped).head_initial
    (('every', 'owl', 'who', 'dances', 'warns', 'this', 'elephant'), ('the', 'newt', 'which', 'kneels', 'mocks', 'the', 'jaguar'))

    An original with both relativizers has no counterfactual:

    >>> tree = parse_skeleton("N [_ V] V N [_ V]")
    >>> lex = lexicalise(tree, random.Random(1), SKELETONS["det"])
    >>> [noun.rel for noun in lex.nouns.values()], swap_words(lex, random.Random(0))
    (['who', 'which'], None)
    """
    used_nouns = {noun.lemma for noun in lex.nouns.values()}
    used_determiners = {noun.det for noun in lex.nouns.values() if noun.det is not None}
    used_adjectives = {noun.adj for noun in lex.nouns.values() if noun.adj is not None}
    used_relativizers = {noun.rel for noun in lex.nouns.values() if noun.rel is not None}
    used_verbs = {verb.lemma for verb in lex.verbs.values()}
    used_adverbs = {verb.adv for verb in lex.verbs.values() if verb.adv is not None}

    # Open classes are drawn without repetition inside the counterfactual as well (distinct=True). The closed
    # classes are too small for that: the counterfactual may repeat a determiner or a relativizer.
    nouns: dict[str, NounSlot] = {}
    for path, slot in lex.nouns.items():
        lemma = _pick(rng, [singular for singular, _ in NOUNS], used_nouns, distinct=True)
        det = _pick(rng, list(DETERMINERS[slot.number]), used_determiners, distinct=False) if slot.det is not None else None
        adj = _pick(rng, list(ADJECTIVES), used_adjectives, distinct=True) if slot.adj is not None else None
        rel = _pick(rng, list(RELATIVIZERS), used_relativizers, distinct=False) if slot.rel is not None else None
        if (lemma is None or (slot.det is not None and det is None) or (slot.adj is not None and adj is None)
                or (slot.rel is not None and rel is None)):
            return None
        nouns[path] = NounSlot(lemma, slot.number, det, adj, rel)
    verbs: dict[str, VerbSlot] = {}
    for path, slot in lex.verbs.items():
        lemma = _pick(rng, [singular for singular, _ in VERBS[_verb_class(slot.lemma)]], used_verbs, distinct=True)
        adv = _pick(rng, list(ADVERBS), used_adverbs, distinct=True) if slot.adv is not None else None
        if lemma is None or (slot.adv is not None and adv is None):
            return None
        verbs[path] = VerbSlot(lemma, adv, slot.controller)
    return Lexicalisation(nouns, verbs)


def lexical_counterfactual(frame_id: str, clause: Clause, rng: random.Random, rates: Rates) -> CounterfactualPair:
    """Draw one original and its counterfactual from one random stream.

    Repeats: draw an original (``lexicalise``); start over if an open-class word repeats in it
    (:func:`repeats_open_class`); draw the counterfactual (:func:`swap_words`); start over if there is none.
    The random stream is not reset between attempts.

    Parameters
    ----------
    frame_id : str
        Recorded in the pair.
    clause : Clause
        The frame's clause tree.
    rng : random.Random
    rates : Rates
        Rates of the original's optional slots, a value of :data:`SKELETONS`.

    Returns
    -------
    CounterfactualPair

    Raises
    ------
    RuntimeError
        When :data:`MAX_TRIES` attempts gave no pair.

    Examples
    --------
    >>> from grammar.structure import parse_skeleton
    >>> pair = lexical_counterfactual("F002", parse_skeleton("N V N"), random.Random(0), SKELETONS["full"])
    >>> pair.original.head_initial
    ('those', 'eager', 'zebras', 'escort', 'tenderly', 'those', 'rude', 'jaguars')
    >>> pair.counterfactual.head_initial
    ('these', 'odd', 'dogs', 'question', 'oddly', 'the', 'ugly', 'moles')
    """
    for _ in range(MAX_TRIES):
        original = lexicalise(clause, rng, rates)
        if repeats_open_class(original):
            continue
        counterfactual = swap_words(original, rng)
        if counterfactual is None:
            continue
        pair = CounterfactualPair(frame_id, realise(clause, original), realise(clause, counterfactual))
        assert set(pair.original.head_initial).isdisjoint(pair.counterfactual.head_initial), pair
        assert pair.original.head_initial_tokens == pair.counterfactual.head_initial_tokens, pair
        return pair
    raise RuntimeError(f"no lexical counterfactual for {frame_id} in {MAX_TRIES} tries")


def pairs_for_frame(frame_id: str, skeleton: str, n: int) -> list[CounterfactualPair]:
    """The first ``n`` pairs of a frame under a skeleton.

    Parameters
    ----------
    frame_id : str
        A frame of ``grammar.frames``, e.g. ``"F002"``.
    skeleton : str
        Key of :data:`SKELETONS`.
    n : int
        Number of pairs; the paper uses 32 (Sec 4.1).

    Returns
    -------
    list[CounterfactualPair]
        Pair ``i`` is drawn from ``random.Random(f"patching:{frame_id}:{i}")``. All pairs have the same slots in
        the same order, hence the same length.

    Examples
    --------
    >>> pairs = pairs_for_frame("F006", "det", 32)
    >>> " ".join(pairs[0].original.head_initial), " ".join(pairs[0].counterfactual.head_initial)
    ('every owl who dances warns this elephant', 'the pig which itches mocks the newt')
    >>> sum(pair.original.head_initial[2] == "which" for pair in pairs), len({len(pair.original.head_initial) for pair in pairs})
    (17, 1)
    """
    clause = frame(frame_id).clause
    return [lexical_counterfactual(frame_id, clause, random.Random(f"patching:{frame_id}:{i}"), SKELETONS[skeleton])
            for i in range(n)]
