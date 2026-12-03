"""Word order: the head-initial and the head-final sequence of a clause tree (paper Table 4, App. A).

This module executes the synchronous rules of ``rules.py``. For every clause and every noun
phrase of the tree it picks the Table 4 rule that the node realises, binds each symbol of the
rule to the material it stands for, and emits that material in the order of the rule's
head-initial or head-final right-hand side. The two sides of a sentence are therefore produced
by the same function from the same bindings; they differ only in which right-hand side is read,
and the head-final side is always a permutation of the head-initial side.

A sequence is first built as **tokens**: ``(kind, path)`` pairs, one per word slot, optional
slots included.

    kind    path                       word
    DET     path of the noun           determiner (optional)
    ADJ     path of the noun           adjective (optional)
    N       path of the noun           noun
    REL     path of the head noun      relativizer of the relative clause on that noun
    V       path of the clause         verb
    ADV     path of the clause         adverb (optional)

:func:`realise` substitutes the words of a :class:`~grammar.lexicalise.Lexicalisation`, drops the
optional slots that are empty, and returns both sides at once: the words, the token of every
word, and for every head-final word the head-initial position it is a copy of.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from typing import TypeAlias

from grammar.lexicalise import Lexicalisation, noun_form, verb_form
from grammar.rules import (
    DP_NOUN_PHRASE, DP_RELATIVE_CLAUSE, RC_OBJECT_GAP, RC_SUBJECT_GAP_INTRANSITIVE, RC_SUBJECT_GAP_TRANSITIVE,
    S_INTRANSITIVE, S_TRANSITIVE, Rule,
)
from grammar.structure import MATRIX, OBJECT_GAP, V_DP, V_IN, Clause, Noun

Token: TypeAlias = tuple[str, str]
"""One word slot: ``(kind, path)`` with kind ``DET``, ``ADJ``, ``N``, ``REL``, ``V`` or ``ADV`` (module docstring)."""

HEAD_INITIAL: str = "head_initial"
"""Side name of the English order (the "English" column of Table 4); also the name of the
:class:`~grammar.rules.Rule` field that holds it."""
HEAD_FINAL: str = "head_final"
"""Side name of the Zapanese order (the "Zapanese" column of Table 4); also the name of the
:class:`~grammar.rules.Rule` field that holds it."""
OPTIONAL_KINDS: frozenset[str] = frozenset({"DET", "ADJ", "ADV"})
"""Token kinds whose word may be absent (the symbols marked ``?`` in Table 4)."""


def clause_rule(clause: Clause) -> Rule:
    """The Table 4 rule that a clause realises.

    Parameters
    ----------
    clause : Clause

    Returns
    -------
    Rule
        One of the two ``S`` rules for a clause without a gap, one of the three ``RC`` rules otherwise.

    Examples
    --------
    >>> from grammar.structure import parse_skeleton
    >>> clause_rule(parse_skeleton("N V N")).description, clause_rule(Clause(V_DP, Noun(), None)).description
    ('transitive', 'object gap')
    """
    if clause.gap is None:
        return S_TRANSITIVE if clause.vclass == V_DP else S_INTRANSITIVE
    if clause.gap == OBJECT_GAP:
        return RC_OBJECT_GAP
    return RC_SUBJECT_GAP_INTRANSITIVE if clause.vclass == V_IN else RC_SUBJECT_GAP_TRANSITIVE


def noun_rule(noun: Noun) -> Rule:
    """The Table 4 rule that a noun phrase realises.

    Parameters
    ----------
    noun : Noun

    Returns
    -------
    Rule
        ``DP -> Det? Adj? N`` or the relative-clause rule.

    Examples
    --------
    >>> noun_rule(Noun()).description, noun_rule(Noun(Clause(V_IN))).description
    ('noun phrase', 'relative clause')
    """
    return DP_NOUN_PHRASE if noun.rc is None else DP_RELATIVE_CLAUSE


def _expand(rule: Rule, side: str, parts: Mapping[str, list[Token]]) -> list[Token]:
    """Emit the bound material of a rule in the order of one of its right-hand sides.

    Parameters
    ----------
    rule : Rule
    side : str
        :data:`HEAD_INITIAL` or :data:`HEAD_FINAL`.
    parts : Mapping[str, list[Token]]
        Symbol of the rule (without the ``?`` of an optional symbol) -> the tokens it stands for.
        Must bind exactly the symbols of the rule.

    Returns
    -------
    list[Token]

    Examples
    --------
    >>> parts = {"V_in": [("V", "S")], "Adv": [("ADV", "S")]}
    >>> _expand(RC_SUBJECT_GAP_INTRANSITIVE, HEAD_INITIAL, parts), _expand(RC_SUBJECT_GAP_INTRANSITIVE, HEAD_FINAL, parts)
    ([('V', 'S'), ('ADV', 'S')], [('ADV', 'S'), ('V', 'S')])
    """
    symbols = [symbol.rstrip("?") for symbol in getattr(rule, side)]
    assert sorted(symbols) == sorted(parts), (rule, sorted(parts))
    return [token for symbol in symbols for token in parts[symbol]]


def _clause_tokens(clause: Clause, path: str, side: str) -> list[Token]:
    """Tokens of one clause and everything inside it, in the order of ``side``.

    Parameters
    ----------
    clause : Clause
    path : str
        Path of ``clause``.
    side : str
        :data:`HEAD_INITIAL` or :data:`HEAD_FINAL`.

    Returns
    -------
    list[Token]

    Examples
    --------
    >>> _clause_tokens(Clause(V_DP, None, Noun()), "S.subj.rc_sgap", HEAD_FINAL)  # doctest: +NORMALIZE_WHITESPACE
    [('DET', 'S.subj.rc_sgap.obj'), ('ADJ', 'S.subj.rc_sgap.obj'), ('N', 'S.subj.rc_sgap.obj'),
     ('ADV', 'S.subj.rc_sgap'), ('V', 'S.subj.rc_sgap')]
    """
    rule = clause_rule(clause)
    verb, adverb = [("V", path)], [("ADV", path)]
    if rule is S_TRANSITIVE:                    # S -> DP1 V_dp Adv? DP2 | DP1 DP2 Adv? V_dp
        parts = {"DP1": _noun_tokens(clause.subj, f"{path}.subj", side), "V_dp": verb, "Adv": adverb,
                 "DP2": _noun_tokens(clause.obj, f"{path}.obj", side)}
    elif rule is S_INTRANSITIVE:                # S -> DP V_in Adv? | DP Adv? V_in
        parts = {"DP": _noun_tokens(clause.subj, f"{path}.subj", side), "V_in": verb, "Adv": adverb}
    elif rule is RC_SUBJECT_GAP_INTRANSITIVE:   # RC -> V_in Adv? | Adv? V_in
        parts = {"V_in": verb, "Adv": adverb}
    elif rule is RC_SUBJECT_GAP_TRANSITIVE:     # RC -> V_dp Adv? DP | DP Adv? V_dp
        parts = {"V_dp": verb, "Adv": adverb, "DP": _noun_tokens(clause.obj, f"{path}.obj", side)}
    else:                                       # RC -> DP V_dp Adv? | DP Adv? V_dp   (object gap)
        parts = {"DP": _noun_tokens(clause.subj, f"{path}.subj", side), "V_dp": verb, "Adv": adverb}
    return _expand(rule, side, parts)


def _noun_tokens(noun: Noun, path: str, side: str) -> list[Token]:
    """Tokens of one noun phrase and the relative clause on it, in the order of ``side``.

    Parameters
    ----------
    noun : Noun
    path : str
        Path of ``noun``.
    side : str
        :data:`HEAD_INITIAL` or :data:`HEAD_FINAL`.

    Returns
    -------
    list[Token]

    Examples
    --------
    >>> _noun_tokens(Noun(Clause(V_IN)), "S.subj", HEAD_FINAL)  # doctest: +NORMALIZE_WHITESPACE
    [('DET', 'S.subj'), ('ADV', 'S.subj.rc_sgap'), ('V', 'S.subj.rc_sgap'), ('REL', 'S.subj'),
     ('ADJ', 'S.subj'), ('N', 'S.subj')]
    """
    rule = noun_rule(noun)
    parts = {"Det": [("DET", path)], "Adj": [("ADJ", path)], "N": [("N", path)]}
    if rule is DP_RELATIVE_CLAUSE:              # DP -> Det? Adj? N REL RC | Det? RC REL Adj? N
        parts["REL"] = [("REL", path)]          # REL -> which | who, the same word on both sides
        parts["RC"] = _clause_tokens(noun.rc, f"{path}.{noun.rc_type}", side)
    return _expand(rule, side, parts)           # else DP -> Det? Adj? N | Det? Adj? N


@lru_cache(maxsize=None)
def _templates(clause: Clause) -> tuple[tuple[Token, ...], tuple[Token, ...]]:
    """Both token sequences of a tree, computed once per tree.

    Parameters
    ----------
    clause : Clause
        The matrix clause.

    Returns
    -------
    tuple[tuple[Token, ...], tuple[Token, ...]]
        ``(head-initial tokens, head-final tokens)``, optional slots included.

    Examples
    --------
    >>> from grammar.structure import parse_skeleton
    >>> _templates(parse_skeleton("N V"))  # doctest: +NORMALIZE_WHITESPACE
    ((('DET', 'S.subj'), ('ADJ', 'S.subj'), ('N', 'S.subj'), ('V', 'S'), ('ADV', 'S')),
     (('DET', 'S.subj'), ('ADJ', 'S.subj'), ('N', 'S.subj'), ('ADV', 'S'), ('V', 'S')))
    """
    return tuple(_clause_tokens(clause, MATRIX, HEAD_INITIAL)), tuple(_clause_tokens(clause, MATRIX, HEAD_FINAL))


def head_initial_tokens(clause: Clause) -> list[Token]:
    """The English (head-initial) token sequence of a tree, optional slots included.

    Parameters
    ----------
    clause : Clause
        The matrix clause.

    Returns
    -------
    list[Token]

    Examples
    --------
    >>> from grammar.structure import parse_skeleton
    >>> head_initial_tokens(parse_skeleton("N V N"))  # doctest: +NORMALIZE_WHITESPACE
    [('DET', 'S.subj'), ('ADJ', 'S.subj'), ('N', 'S.subj'), ('V', 'S'), ('ADV', 'S'),
     ('DET', 'S.obj'), ('ADJ', 'S.obj'), ('N', 'S.obj')]
    """
    return list(_templates(clause)[0])


def head_final_tokens(clause: Clause) -> list[Token]:
    """The Zapanese (head-final) token sequence of a tree, optional slots included.

    Parameters
    ----------
    clause : Clause
        The matrix clause.

    Returns
    -------
    list[Token]
        A permutation of :func:`head_initial_tokens`.

    Examples
    --------
    >>> from grammar.structure import parse_skeleton
    >>> head_final_tokens(parse_skeleton("N V N"))  # doctest: +NORMALIZE_WHITESPACE
    [('DET', 'S.subj'), ('ADJ', 'S.subj'), ('N', 'S.subj'), ('DET', 'S.obj'), ('ADJ', 'S.obj'), ('N', 'S.obj'),
     ('ADV', 'S'), ('V', 'S')]
    """
    return list(_templates(clause)[1])


def word_of(token: Token, lex: Lexicalisation) -> str | None:
    """The word a token stands for in one sentence, inflected; ``None`` for an empty optional slot.

    Parameters
    ----------
    token : Token
    lex : Lexicalisation

    Returns
    -------
    str or None

    Examples
    --------
    >>> from grammar.lexicalise import NounSlot, VerbSlot
    >>> lex = Lexicalisation({"S.subj": NounSlot("cat", "pl", "these", None)}, {"S": VerbSlot("sleeps", None, "S.subj")})
    >>> [word_of((kind, "S.subj"), lex) for kind in ("DET", "ADJ", "N")], word_of(("V", "S"), lex), word_of(("ADV", "S"), lex)
    (['these', None, 'cats'], 'sleep', None)
    """
    kind, path = token
    if kind in ("V", "ADV"):
        verb = lex.verbs[path]
        return verb.adv if kind == "ADV" else verb_form(verb.lemma, lex.nouns[verb.controller].number)
    noun = lex.nouns[path]
    if kind == "N":
        return noun_form(noun.lemma, noun.number)
    return {"DET": noun.det, "ADJ": noun.adj, "REL": noun.rel}[kind]


@dataclass(frozen=True)
class SentencePair:
    """One sentence in both orders, word by word, with the alignment between the two sides.

    Parameters
    ----------
    head_initial : tuple[str, ...]
        English words.
    head_final : tuple[str, ...]
        Zapanese words: a permutation of ``head_initial``.
    head_initial_tokens : tuple[Token, ...]
        The slot of every English word.
    head_final_tokens : tuple[Token, ...]
        The slot of every Zapanese word.
    source : tuple[int, ...]
        ``source[j]`` is the index in ``head_initial`` of the word that ``head_final[j]`` is a copy of.

    Examples
    --------
    >>> import random
    >>> from grammar.lexicalise import Rates, lexicalise
    >>> from grammar.structure import parse_skeleton
    >>> tree = parse_skeleton("N [_ V] V N")
    >>> pair = realise(tree, lexicalise(tree, random.Random(2), Rates(plural=0.0, det=0.0, adj=0.0, adv=0.0)))
    >>> pair.head_initial, pair.head_final, pair.source
    (('lion', 'who', 'itches', 'bites', 'tiger'), ('itches', 'who', 'lion', 'tiger', 'bites'), (2, 1, 0, 4, 3))
    >>> pair.strings()
    ('lion who itches bites tiger', 'itches who lion tiger bites')
    """

    head_initial: tuple[str, ...]
    head_final: tuple[str, ...]
    head_initial_tokens: tuple[Token, ...]
    head_final_tokens: tuple[Token, ...]
    source: tuple[int, ...]

    def strings(self) -> tuple[str, str]:
        """Both sides as space-separated strings; the ``source`` and ``target`` columns of the dataset.

        Returns
        -------
        tuple[str, str]
            ``(head-initial sentence, head-final sentence)``.

        Examples
        --------
        >>> SentencePair(("cats", "sleep"), ("cats", "sleep"), (("N", "S.subj"), ("V", "S")), (("N", "S.subj"), ("V", "S")), (0, 1)).strings()
        ('cats sleep', 'cats sleep')
        """
        return " ".join(self.head_initial), " ".join(self.head_final)


def realise(clause: Clause, lex: Lexicalisation) -> SentencePair:
    """Both sides of a lexicalised tree, with the head-initial source of every head-final word.

    Parameters
    ----------
    clause : Clause
        The matrix clause.
    lex : Lexicalisation
        Words for every slot of ``clause``.

    Returns
    -------
    SentencePair

    Examples
    --------
    >>> from grammar.lexicalise import NounSlot, VerbSlot, bare_example
    >>> from grammar.structure import parse_skeleton
    >>> tree = parse_skeleton("N [N V _] V")
    >>> realise(tree, bare_example(tree)).strings()
    ('the aardvark which the bird admires arrives', 'the the bird admires which aardvark arrives')

    Empty optional slots are dropped on both sides:

    >>> lex = Lexicalisation({"S.subj": NounSlot("cat", "pl", "these", None), "S.obj": NounSlot("dog", "sg", None, "big")},
    ...                      {"S": VerbSlot("chases", "quietly", "S.subj")})
    >>> pair = realise(parse_skeleton("N V N"), lex)
    >>> pair.head_initial, pair.head_final
    (('these', 'cats', 'chase', 'quietly', 'big', 'dog'), ('these', 'cats', 'big', 'dog', 'quietly', 'chase'))
    >>> pair.head_final_tokens
    (('DET', 'S.subj'), ('N', 'S.subj'), ('ADJ', 'S.obj'), ('N', 'S.obj'), ('ADV', 'S'), ('V', 'S'))
    """
    initial_template, final_template = _templates(clause)
    words = {token: word_of(token, lex) for token in initial_template}
    empty = {token for token, word in words.items() if word is None and token[0] in OPTIONAL_KINDS}
    initial = tuple(token for token in initial_template if token not in empty)
    final = tuple(token for token in final_template if token not in empty)
    index = {token: i for i, token in enumerate(initial)}
    return SentencePair(
        head_initial=tuple(words[token] for token in initial),
        head_final=tuple(words[token] for token in final),
        head_initial_tokens=initial,
        head_final_tokens=final,
        source=tuple(index[token] for token in final),
    )


def token_clause(token: Token, clause: Clause) -> str:
    """Path of the clause a token belongs to.

    A verb and its adverb belong to their clause; a determiner, adjective and noun to the clause
    the noun is an argument of; a relativizer to the relative clause it opens.

    Parameters
    ----------
    token : Token
    clause : Clause
        The matrix clause of the tree the token comes from (needed for the gap type of a
        relativizer's clause).

    Returns
    -------
    str

    Examples
    --------
    >>> from grammar.structure import parse_skeleton
    >>> tree = parse_skeleton("N [_ V N] V")
    >>> [token_clause(t, tree) for t in (("V", "S"), ("N", "S.subj"), ("REL", "S.subj"), ("N", "S.subj.rc_sgap.obj"))]
    ['S', 'S', 'S.subj.rc_sgap', 'S.subj.rc_sgap']
    """
    kind, path = token
    if kind in ("V", "ADV"):
        return path
    if kind != "REL":
        return path.rsplit(".", 1)[0]
    node = clause
    segments = path.split(".")[1:]
    for slot in segments[::2]:      # a noun path alternates noun slot, gap type, noun slot, ...
        noun = node.subj if slot == "subj" else node.obj
        node = noun.rc
    return f"{path}.{node.gap}"

