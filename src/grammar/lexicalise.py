"""Drawing the words of a clause tree: nouns, verbs, number, determiners, adjectives, adverbs, relativizers (paper Table 3 and its caption).

A clause tree (``structure.py``) fixes the word order. Everything else is drawn here, once per
sentence:

* for every noun: a noun of Table 3 (with replacement, so a sentence may repeat a noun), its
  number, an optional determiner agreeing in number, an optional adjective, and, if the noun
  carries a relative clause, the relativizer ``which`` or ``who``;
* for every clause: a verb of the clause's class and an optional adverb. The verb agrees in
  number with its **controller**: the clause's own subject, or, in a subject-gap relative
  clause, the head noun the clause is attached to.

The result is a :class:`Lexicalisation`: one :class:`NounSlot` per noun path and one
:class:`VerbSlot` per clause path. ``linearise.py`` turns it into the two word sequences.

The order of the random draws in :func:`lexicalise` is part of the dataset definition: the
frozen evaluation sets, the training stream and the counterfactual pairs of the patching
experiments are all reproduced from seeds, so the order must not change.
"""

from __future__ import annotations

import random
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from grammar.lexicon import (
    ADJECTIVES, ADVERBS, DETERMINERS, NOUNS, P_ADJECTIVE, P_ADVERB, P_DETERMINER, P_PLURAL, PLURAL,
    RELATIVIZERS, SINGULAR, VERBS,
)
from grammar.structure import MATRIX, Clause, Noun, clause_paths, noun_paths


@dataclass(frozen=True)
class NounSlot:
    """The words drawn for one noun.

    Parameters
    ----------
    lemma : str
        The singular form (first entry of a ``lexicon.NOUNS`` pair).
    number : str
        ``"sg"`` or ``"pl"``.
    det : str or None
        Determiner, or ``None`` for a noun without one.
    adj : str or None
        Adjective, or ``None``.
    rel : str or None
        Relativizer of the noun's relative clause; ``None`` when the noun has none.

    Examples
    --------
    >>> NounSlot("cat", "pl", "these", None)
    NounSlot(lemma='cat', number='pl', det='these', adj=None, rel=None)
    """

    lemma: str
    number: str
    det: str | None
    adj: str | None
    rel: str | None = None


@dataclass(frozen=True)
class VerbSlot:
    """The words drawn for the verb of one clause.

    Parameters
    ----------
    lemma : str
        The form used with a singular subject (first entry of a ``lexicon.VERBS`` pair).
    adv : str or None
        Adverb, or ``None``.
    controller : str
        Path of the noun the verb agrees with.

    Examples
    --------
    >>> VerbSlot("chases", "quietly", "S.subj").controller
    'S.subj'
    """

    lemma: str
    adv: str | None
    controller: str


@dataclass(frozen=True)
class Lexicalisation:
    """Every word choice of one sentence.

    Parameters
    ----------
    nouns : dict[str, NounSlot]
        Keyed by noun path (``"S.subj"``, ``"S.obj.rc_sgap.obj"``, ...), in head-initial order.
    verbs : dict[str, VerbSlot]
        Keyed by clause path (``"S"``, ``"S.subj.rc_sgap"``, ...), in head-initial order of the clauses.

    Examples
    --------
    >>> from grammar.structure import parse_skeleton
    >>> lex = lexicalise(parse_skeleton("N [_ V] V N"), random.Random(0))
    >>> list(lex.nouns), list(lex.verbs)
    (['S.subj', 'S.obj'], ['S', 'S.subj.rc_sgap'])
    """

    nouns: dict[str, NounSlot]
    verbs: dict[str, VerbSlot]


@dataclass(frozen=True)
class Rates:
    """Probabilities of the optional choices of one sentence.

    Parameters
    ----------
    plural : float
        Probability that a noun is plural.
    det : float
        Probability that a noun takes a determiner.
    adj : float
        Probability that a noun takes an adjective.
    adv : float
        Probability that a verb takes an adverb.

    Examples
    --------
    >>> Rates()
    Rates(plural=0.5, det=0.75, adj=0.5, adv=0.5)
    """

    plural: float = P_PLURAL
    det: float = P_DETERMINER
    adj: float = P_ADJECTIVE
    adv: float = P_ADVERB


RATES: Rates = Rates()
"""The rates of the Table 3 caption; the dataset (training stream and evaluation sets) is drawn with these."""

_NOUN_PLURALS: Mapping[str, str] = MappingProxyType(dict(NOUNS))
"""Noun lemma -> plural form."""
_VERB_PLURALS: Mapping[str, str] = MappingProxyType({sg: pl for verbs in VERBS.values() for sg, pl in verbs})
"""Verb lemma -> form with a plural subject; the verb classes are disjoint, so the lemma identifies the verb."""


def noun_form(lemma: str, number: str) -> str:
    """The token of a noun in a given number.

    Parameters
    ----------
    lemma : str
        Singular form.
    number : str
        ``"sg"`` or ``"pl"``.

    Returns
    -------
    str

    Examples
    --------
    >>> noun_form("fox", "sg"), noun_form("fox", "pl")
    ('fox', 'foxes')
    """
    return lemma if number == SINGULAR else _NOUN_PLURALS[lemma]


def verb_form(lemma: str, number: str) -> str:
    """The token of a verb agreeing with a controller of a given number.

    Parameters
    ----------
    lemma : str
        Form with a singular subject.
    number : str
        Number of the controller, ``"sg"`` or ``"pl"``.

    Returns
    -------
    str

    Examples
    --------
    >>> verb_form("flies", "sg"), verb_form("flies", "pl"), verb_form("chases", "pl")
    ('flies', 'fly', 'chase')
    """
    return lemma if number == SINGULAR else _VERB_PLURALS[lemma]


def controller_of(clause: Clause, path: str) -> str:
    """Path of the noun the verb of a clause agrees with (Table 3 caption).

    Parameters
    ----------
    clause : Clause
    path : str
        Path of ``clause``.

    Returns
    -------
    str
        The clause's own subject; for a subject-gap relative clause, the head noun it is attached to.

    Examples
    --------
    >>> from grammar.structure import parse_skeleton
    >>> tree = parse_skeleton("N [_ V N [N V _]] V")
    >>> {p: controller_of(c, p) for p, c in clause_paths(tree)}  # doctest: +NORMALIZE_WHITESPACE
    {'S': 'S.subj', 'S.subj.rc_sgap': 'S.subj',
     'S.subj.rc_sgap.obj.rc_ogap': 'S.subj.rc_sgap.obj.rc_ogap.subj'}
    """
    if clause.subj is not None:
        return f"{path}.subj"
    return path.rsplit(".", 1)[0]


def lexicalise(clause: Clause, rng: random.Random, rates: Rates = RATES) -> Lexicalisation:
    """Draw the words of a clause tree.

    The tree is visited in head-initial order of its clauses: the verb and adverb of a clause,
    then its subject (and, at once, the relative clause on the subject), then its object (and
    its relative clause). The draws, in order:

    * per clause: ``rng.choice`` of a verb of the clause's class; ``rng.random() < rates.adv``,
      and if true ``rng.choice`` of an adverb;
    * per noun: ``rng.choice`` of a noun; ``rng.random() < rates.plural``;
      ``rng.random() < rates.det``, and if true ``rng.choice`` of a determiner of the noun's
      number; ``rng.random() < rates.adj``, and if true ``rng.choice`` of an adjective; if the
      noun carries a relative clause, ``rng.choice`` of a relativizer.

    The visiting order does not depend on the gap type, so two trees that differ only in gap
    types receive the same words from the same random state.

    Parameters
    ----------
    clause : Clause
        The matrix clause.
    rng : random.Random
        Consumed in the order above.
    rates : Rates
        Defaults to the rates of the Table 3 caption.

    Returns
    -------
    Lexicalisation

    Examples
    --------
    >>> from grammar.structure import parse_skeleton
    >>> lex = lexicalise(parse_skeleton("N [_ V] V N"), random.Random("patching:F006:0"), Rates(0.0, 1.0, 0.0, 0.0))
    >>> lex.nouns["S.subj"], lex.verbs["S.subj.rc_sgap"]
    (NounSlot(lemma='owl', number='sg', det='every', adj=None, rel='who'), VerbSlot(lemma='dances', adv=None, controller='S.subj'))
    """
    lex = Lexicalisation({}, {})
    _draw_clause(clause, MATRIX, rng, rates, lex)
    return lex


def _draw_clause(clause: Clause, path: str, rng: random.Random, rates: Rates, lex: Lexicalisation) -> None:
    """Draw the verb and adverb of one clause, then its nouns, each followed at once by its relative clause.

    Parameters
    ----------
    clause : Clause
    path : str
        Path of ``clause``.
    rng : random.Random
    rates : Rates
    lex : Lexicalisation
        Receives the slots of ``clause`` and of every clause nested in it.

    Returns
    -------
    None

    Examples
    --------
    >>> from grammar.structure import parse_skeleton
    >>> lex = Lexicalisation({}, {})
    >>> _draw_clause(parse_skeleton("N [_ V] V N"), "S", random.Random(0), Rates(0.0, 0.0, 0.0, 0.0), lex)
    >>> list(lex.verbs), list(lex.nouns)
    (['S', 'S.subj.rc_sgap'], ['S.subj', 'S.obj'])
    """
    lemma = rng.choice(VERBS[clause.vclass])[0]
    adv = rng.choice(ADVERBS) if rng.random() < rates.adv else None
    lex.verbs[path] = VerbSlot(lemma, adv, controller_of(clause, path))
    for slot, noun in clause.nouns():
        noun_path = f"{path}.{slot}"
        lex.nouns[noun_path] = _draw_noun(noun, rng, rates)
        if noun.rc is not None:
            _draw_clause(noun.rc, f"{noun_path}.{noun.rc_type}", rng, rates, lex)


def _draw_noun(noun: Noun, rng: random.Random, rates: Rates) -> NounSlot:
    """Draw the words of one noun: noun, number, determiner, adjective, and the relativizer if it has a relative clause.

    Parameters
    ----------
    noun : Noun
    rng : random.Random
    rates : Rates

    Returns
    -------
    NounSlot

    Examples
    --------
    >>> _draw_noun(Noun(), random.Random(0), Rates(0.0, 0.0, 0.0, 0.0))
    NounSlot(lemma='mole', number='sg', det=None, adj=None, rel=None)
    """
    lemma = rng.choice(NOUNS)[0]
    number = PLURAL if rng.random() < rates.plural else SINGULAR
    det = rng.choice(DETERMINERS[number]) if rng.random() < rates.det else None
    adj = rng.choice(ADJECTIVES) if rng.random() < rates.adj else None
    rel = rng.choice(RELATIVIZERS) if noun.rc is not None else None
    return NounSlot(lemma, number, det, adj, rel)


def bare_example(clause: Clause) -> Lexicalisation:
    """The fixed example sentence of a tree, shown in ``frames.csv``: words by position, singular, ``the``, ``which``.

    Nouns are taken from ``lexicon.NOUNS`` in head-initial order of the nouns (``aardvark``,
    ``bird``, ``cat``, ...), verbs from the list of their class in head-initial order of the
    clauses. The choice does not depend on gap types, so trees that differ only in gap types
    get the same words and therefore the same head-final sentence.

    Parameters
    ----------
    clause : Clause

    Returns
    -------
    Lexicalisation

    Examples
    --------
    >>> from grammar.structure import parse_skeleton
    >>> lex = bare_example(parse_skeleton("N [_ V N] V N"))
    >>> [(p, s.lemma, s.rel) for p, s in lex.nouns.items()]
    [('S.subj', 'aardvark', 'which'), ('S.subj.rc_sgap.obj', 'bird', None), ('S.obj', 'cat', None)]
    >>> [(p, s.lemma) for p, s in lex.verbs.items()]
    [('S', 'admires'), ('S.subj.rc_sgap', 'bites')]
    """
    noun_lemmas = iter(lemma for lemma, _ in NOUNS)
    verb_lemmas = {vclass: iter(lemma for lemma, _ in verbs) for vclass, verbs in VERBS.items()}
    nouns = {
        path: NounSlot(next(noun_lemmas), SINGULAR, "the", None, RELATIVIZERS[0] if noun.rc is not None else None)
        for path, noun in noun_paths(clause)
    }
    verbs = {
        path: VerbSlot(next(verb_lemmas[c.vclass]), None, controller_of(c, path))
        for path, c in clause_paths(clause)
    }
    return Lexicalisation(nouns, verbs)
