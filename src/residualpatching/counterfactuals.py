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
from grammar.lexicalise import Lexicalisation, NounSlot, Rates, VerbSlot, lexicalise, noun_form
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
    scored_word: int = 0
    """Index of the head-final word the pair is scored at: 0 (the word after ``<sep>``) unless the pair was built
    around a later DP (:func:`minimal_pair` with a noun path other than the subject)."""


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


# ---------------------------------------------------------------------------------------------------------------------
# Minimal pairs on the matrix subject's determiner (Experiment 4)
# ---------------------------------------------------------------------------------------------------------------------

SUBJECT_PATH: str = "S.subj"
"""Path of the matrix subject in a lexicalisation."""

OBJECT_PATH: str = "S.obj"
"""Path of the matrix object."""

NOUN_PATHS: tuple[str, ...] = (SUBJECT_PATH, OBJECT_PATH)
"""The DPs a minimal pair can be built around."""
"""Noun path of the matrix subject, the noun whose determiner the minimal pairs change."""

DIRECTIONS: tuple[str, ...] = ("det_to_adj", "adj_to_det")
"""The two directions of a minimal pair. ``det_to_adj``: the original has a determiner on the matrix subject and the
counterfactual an adjective instead; ``adj_to_det``: the reverse. Both sentences have the same length."""


def with_noun(lex: Lexicalisation, path: str, det: str | None, adj: str | None) -> Lexicalisation:
    """A copy of a lexicalisation with one noun's determiner and adjective replaced.

    Parameters
    ----------
    lex : Lexicalisation
    path : str
        A key of ``lex.nouns``, e.g. :data:`SUBJECT_PATH` or :data:`OBJECT_PATH`.
    det, adj : str or None
        The new determiner and adjective; ``None`` leaves the slot empty.

    Returns
    -------
    Lexicalisation
        Number, relativizer and every other slot are those of ``lex``.

    Examples
    --------
    >>> from grammar.structure import parse_skeleton
    >>> lex = lexicalise(parse_skeleton("N V N"), random.Random(0), SKELETONS["det"])
    >>> with_noun(lex, OBJECT_PATH, None, "nice").nouns[OBJECT_PATH]
    NounSlot(lemma='zebra', number='sg', det=None, adj='nice', rel=None)
    """
    noun = lex.nouns[path]
    nouns = {**lex.nouns, path: NounSlot(noun.lemma, noun.number, det, adj, noun.rel)}
    return Lexicalisation(nouns, lex.verbs)


def with_subject(lex: Lexicalisation, det: str | None, adj: str | None) -> Lexicalisation:
    """A copy of a lexicalisation with the matrix subject's determiner and adjective replaced (:func:`with_noun`).

    Parameters
    ----------
    lex : Lexicalisation
    det, adj : str or None
        The new determiner and adjective of :data:`SUBJECT_PATH`; ``None`` leaves the slot empty.

    Returns
    -------
    Lexicalisation
        Number, relativizer and every other slot are those of ``lex``.

    Examples
    --------
    >>> from grammar.structure import parse_skeleton
    >>> tree = parse_skeleton("N V N")
    >>> lex = lexicalise(tree, random.Random(0), SKELETONS["det"])
    >>> lex.nouns["S.subj"], with_subject(lex, None, "nice").nouns["S.subj"]
    (NounSlot(lemma='newt', number='sg', det='this', adj=None, rel=None), NounSlot(lemma='newt', number='sg', det=None, adj='nice', rel=None))
    """
    return with_noun(lex, SUBJECT_PATH, det, adj)


def with_rc_adverb(lex: Lexicalisation, adv: str, path: str = SUBJECT_PATH) -> Lexicalisation:
    """A copy of a lexicalisation with an adverb on the verb of one DP's relative clause (the subject's by default).

    Parameters
    ----------
    lex : Lexicalisation
        Its verbs must hold exactly one clause path that starts with ``"S.subj.rc"`` and has no further relative
        clause in it, i.e. the subject's own relative clause (``S.subj.rc_sgap`` or ``S.subj.rc_ogap``).
    adv : str

    Returns
    -------
    Lexicalisation

    Examples
    --------
    >>> from grammar.structure import parse_skeleton
    >>> tree = parse_skeleton("N [_ V N] V N")
    >>> lex = lexicalise(tree, random.Random(0), SKELETONS["det"])
    >>> realise(tree, with_rc_adverb(lex, "gently")).head_initial
    ('this', 'newt', 'who', 'pushes', 'gently', 'the', 'goat', 'mocks', 'every', 'iguana')
    """
    clause, = [p for p in lex.verbs if p.startswith(f"{path}.rc") and p.count(".rc") == path.count(".rc") + 1]
    verb = lex.verbs[clause]
    return Lexicalisation(lex.nouns, {**lex.verbs, clause: VerbSlot(verb.lemma, adv, verb.controller)})


def word_source(sentence: SentencePair, word: int) -> int:
    """The head-initial position (``<bos>`` is 0) a head-final word is a copy of.

    Parameters
    ----------
    sentence : SentencePair
    word : int
        Index into ``sentence.head_final``.

    Returns
    -------
    int
        ``1 + sentence.source[word]``.

    Examples
    --------
    >>> from grammar.structure import parse_skeleton
    >>> tree = parse_skeleton("N V N [_ V N]")
    >>> sentence = realise(tree, lexicalise(tree, random.Random(0), SKELETONS["det"]))
    >>> sentence.head_initial, sentence.head_final
    (('this', 'newt', 'mocks', 'this', 'zebra', 'which', 'questions', 'this', 'elephant'), ('this', 'newt', 'this', 'this', 'elephant', 'questions', 'which', 'zebra', 'mocks'))
    >>> [word_source(sentence, word) for word in (0, 2, 3)]
    [1, 4, 8]
    """
    return 1 + sentence.source[word]


def dp_first_word(sentence: SentencePair, lex: Lexicalisation, path: str) -> int:
    """Index of the first head-final word of one DP: where that DP's translation starts.

    The head-final side keeps the order of the DPs (subject, then object, then the verb), and every word of a DP's
    translation comes from its own head-initial span, so the DP's translation starts at the first head-final word
    whose source is at or after the DP's first head-initial word (its determiner, adjective or noun).

    Parameters
    ----------
    sentence : SentencePair
        Realised from ``lex``.
    lex : Lexicalisation
        Its nouns must not repeat (:func:`repeats_open_class`), so the DP's noun is found by its form.
    path : str
        A key of ``lex.nouns``.

    Returns
    -------
    int
        0 for the matrix subject.

    Examples
    --------
    >>> from grammar.structure import parse_skeleton
    >>> tree = parse_skeleton("N V N [_ V N]")
    >>> lex = lexicalise(tree, random.Random(0), SKELETONS["det"]); sentence = realise(tree, lex)
    >>> dp_first_word(sentence, lex, SUBJECT_PATH), dp_first_word(sentence, lex, OBJECT_PATH)
    (0, 2)
    >>> adjective = with_noun(lex, OBJECT_PATH, None, "nice")
    >>> dp_first_word(realise(tree, adjective), adjective, OBJECT_PATH)
    2
    """
    noun = lex.nouns[path]
    start = sentence.head_initial.index(noun_form(noun.lemma, noun.number)) - (noun.det is not None) - (noun.adj is not None)
    return min(word for word, source in enumerate(sentence.source) if source >= start)


def first_word_source(sentence: SentencePair) -> int:
    """The head-initial position (``<bos>`` at 0) of the word the head-final side starts with.

    Parameters
    ----------
    sentence : SentencePair

    Returns
    -------
    int
        ``1 + sentence.source[0]``: the source position of the first prediction position, ``<sep>``.

    Examples
    --------
    With a determiner on the subject the head-final side starts with it; with an adjective instead, the adjective
    moves behind the relativizer and the head-final side starts with the relative clause's object determiner.

    >>> from grammar.structure import parse_skeleton
    >>> tree = parse_skeleton("N [_ V N] V N")
    >>> lex = lexicalise(tree, random.Random(0), SKELETONS["det"])
    >>> realise(tree, lex).head_initial
    ('this', 'newt', 'who', 'pushes', 'the', 'goat', 'mocks', 'every', 'iguana')
    >>> first_word_source(realise(tree, lex)), first_word_source(realise(tree, with_subject(lex, None, "nice")))
    (1, 5)
    """
    return word_source(sentence, 0)


def minimal_pair(frame_id: str, clause: Clause, direction: str, rng: random.Random, rc_adverb: bool = False,
                 noun_path: str = SUBJECT_PATH) -> CounterfactualPair:
    """Draw one minimal pair: two sentences that differ only in one DP's determiner versus adjective.

    Repeats: draw a sentence under the ``det`` skeleton (every noun singular with a determiner, no adjective, no
    adverb); start over if an open-class word repeats in it (:func:`repeats_open_class`); with ``rc_adverb``, draw
    an adverb (``rng.choice``) for the verb of the DP's relative clause; draw an adjective (``rng.choice``)
    for the DP; start over if the DP's determiner equals the word the adjective sentence's translation of the DP
    starts with (then the two gold tokens at the scored position would be the same word and LogitDif undefined).
    The determiner sentence and the adjective sentence are then the original and the counterfactual in the order
    the direction says. The pair is scored at the first head-final word of the DP (``scored_word``): 0 for the
    subject; for the object, the word after the subject's translation.

    Parameters
    ----------
    frame_id : str
        Recorded in the pair.
    clause : Clause
        The frame's clause tree; its matrix subject must carry a relative clause for the two sentences to start
        their head-final sides with different words (not checked: the constraint below rejects the pair otherwise).
    direction : str
        One of :data:`DIRECTIONS`.
    rng : random.Random
    rc_adverb : bool
        Put an adverb on the verb of the DP's relative clause (the F007 variant of Experiment 4, which moves
        the target one position to the right).
    noun_path : str
        The DP, one of :data:`NOUN_PATHS`; it must carry a relative clause.

    Returns
    -------
    CounterfactualPair
        Original and counterfactual have the same words at every head-initial position but the DP's first.

    Raises
    ------
    ValueError
        For an unknown direction.
    RuntimeError
        When :data:`MAX_TRIES` attempts gave no pair.

    Examples
    --------
    >>> from grammar.structure import parse_skeleton
    >>> pair = minimal_pair("F007", parse_skeleton("N [_ V N] V N"), "det_to_adj", random.Random(0))
    >>> pair.original.strings()
    ('this newt who pushes the goat mocks every iguana', 'this the goat pushes who newt every iguana mocks')
    >>> pair.counterfactual.strings()
    ('eager newt who pushes the goat mocks every iguana', 'the goat pushes who eager newt every iguana mocks')
    >>> reverse = minimal_pair("F007", parse_skeleton("N [_ V N] V N"), "adj_to_det", random.Random(0))
    >>> reverse.original == pair.counterfactual and reverse.counterfactual == pair.original
    True
    >>> adverb = minimal_pair("F007", parse_skeleton("N [_ V N] V N"), "det_to_adj", random.Random(0), rc_adverb=True)
    >>> adverb.counterfactual.strings()
    ('jolly newt who pushes eagerly the goat mocks every iguana', 'the goat eagerly pushes who jolly newt every iguana mocks')

    Around the matrix object of a (0,1) frame the pair is scored at head-final word 2, the first word of the
    object's translation:

    >>> obj = minimal_pair("F010", parse_skeleton("N V N [_ V N]"), "det_to_adj", random.Random(0), noun_path=OBJECT_PATH)
    >>> obj.original.strings()
    ('this pig sees this tiger which admires the dog', 'this pig this the dog admires which tiger sees')
    >>> obj.counterfactual.strings(), obj.scored_word
    (('this pig sees big tiger which admires the dog', 'this pig the dog admires which big tiger sees'), 2)
    """
    if direction not in DIRECTIONS:
        raise ValueError(f"unknown direction {direction!r}; one of {DIRECTIONS}")
    for _ in range(MAX_TRIES):
        drawn = lexicalise(clause, rng, SKELETONS["det"])
        if repeats_open_class(drawn):
            continue
        if rc_adverb:
            drawn = with_rc_adverb(drawn, rng.choice(list(ADVERBS)), noun_path)
        with_det = realise(clause, drawn)
        with_adj = realise(clause, with_noun(drawn, noun_path, None, rng.choice(list(ADJECTIVES))))
        word = dp_first_word(with_det, drawn, noun_path)
        source, target = word_source(with_det, word), word_source(with_adj, word)
        if with_det.head_initial[source - 1] == with_det.head_initial[target - 1]:
            continue
        original, counterfactual = (with_det, with_adj) if direction == "det_to_adj" else (with_adj, with_det)
        assert len(original.head_initial) == len(counterfactual.head_initial), (original, counterfactual)
        differing = [p for p, (a, b) in enumerate(zip(original.head_initial, counterfactual.head_initial), start=1) if a != b]
        assert differing == [source], (differing, source, original, counterfactual)
        return CounterfactualPair(frame_id, original, counterfactual, word)
    raise RuntimeError(f"no minimal pair for {frame_id} ({direction}) in {MAX_TRIES} tries")


def minimal_pairs_for_frame(frame_id: str, direction: str, n: int, rc_adverb: bool = False,
                            noun_path: str = SUBJECT_PATH) -> list[CounterfactualPair]:
    """The first ``n`` minimal pairs of a frame in one direction.

    Parameters
    ----------
    frame_id : str
        A frame of ``grammar.frames`` whose DP at ``noun_path`` carries a relative clause, e.g. ``"F007"`` for the
        subject, ``"F010"`` for the object.
    direction : str
        One of :data:`DIRECTIONS`.
    n : int
    rc_adverb, noun_path : bool, str
        See :func:`minimal_pair`.

    Returns
    -------
    list[CounterfactualPair]
        Pair ``i`` is drawn from ``random.Random(f"minimal:{frame_id}:{i}")`` (``f"minimal:{frame_id}:adv:{i}"``
        with ``rc_adverb``; ``f"minimal:{frame_id}:{noun_path}:{i}"`` / ``...:{noun_path}:adv:{i}`` for a DP other
        than the subject), the same stream for both directions, so the two directions hold the same sentence pairs
        with the roles exchanged. All originals share one layout and all counterfactuals another; every sentence has
        the same length.

    Examples
    --------
    >>> pairs = minimal_pairs_for_frame("F007", "det_to_adj", 32)
    >>> " ".join(pairs[0].original.head_initial), " ".join(pairs[0].counterfactual.head_initial)
    ('this wombat who chases every mole bites the rabbit', 'wild wombat who chases every mole bites the rabbit')
    >>> {first_word_source(pair.original) for pair in pairs}, {first_word_source(pair.counterfactual) for pair in pairs}
    ({1}, {5})
    >>> objects = minimal_pairs_for_frame("F010", "det_to_adj", 32, noun_path=OBJECT_PATH)
    >>> {p.scored_word for p in objects}, {word_source(p.original, 2) for p in objects}, {word_source(p.counterfactual, 2) for p in objects}
    ({2}, {4}, {8})
    """
    clause = frame(frame_id).clause
    stream = f"minimal:{frame_id}" + ("" if noun_path == SUBJECT_PATH else f":{noun_path}") + (":adv" if rc_adverb else "")
    return [minimal_pair(frame_id, clause, direction, random.Random(f"{stream}:{i}"), rc_adverb, noun_path) for i in range(n)]
