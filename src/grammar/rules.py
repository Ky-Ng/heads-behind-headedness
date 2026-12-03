"""The synchronous context-free grammar of paper Sec 3.1: Table 4 (full) and Table 1 (without Adj / Adv). Data only.

Each rule has one left-hand side and two right-hand sides over the same symbols: the head-initial
(English) order and the head-final (Zapanese) order. The two orders differ only in where the head
of a phrase sits: a verb precedes its object and its adverb in English and follows them in
Zapanese; a relative clause follows its noun in English and precedes it in Zapanese. A symbol
ending in ``?`` is optional. ``linearise.py`` executes these rules: it reads the order of every
phrase from this table.

Symbols: ``S`` sentence, ``DP`` determiner phrase (``DP1`` subject and ``DP2`` object of a
transitive sentence), ``RC`` relative clause, ``REL`` relativizer, ``Det`` determiner, ``Adj``
adjective, ``N`` noun, ``V_in`` intransitive verb, ``V_dp`` transitive verb, ``Adv`` adverb.
The lexicon of the terminal classes is Table 3 (``lexicon.py``).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Rule:
    """One row of Table 4: a synchronous rule.

    Parameters
    ----------
    lhs : str
        Left-hand side.
    head_initial : tuple[str, ...]
        Right-hand side in English order.
    head_final : tuple[str, ...]
        Right-hand side in Zapanese order: the same symbols, permuted.
    description : str
        The "Description" column of Table 4.

    Examples
    --------
    >>> RC_OBJECT_GAP.lhs, RC_OBJECT_GAP.head_initial, RC_OBJECT_GAP.head_final
    ('RC', ('DP', 'V_dp', 'Adv?'), ('DP', 'Adv?', 'V_dp'))
    """

    lhs: str
    head_initial: tuple[str, ...]
    head_final: tuple[str, ...]
    description: str


S_TRANSITIVE: Rule = Rule("S", ("DP1", "V_dp", "Adv?", "DP2"), ("DP1", "DP2", "Adv?", "V_dp"), "transitive")
"""Table 4 row 1. The object follows the verb in English and precedes it in Zapanese."""
S_INTRANSITIVE: Rule = Rule("S", ("DP", "V_in", "Adv?"), ("DP", "Adv?", "V_in"), "intransitive")
"""Table 4 row 2."""
DP_NOUN_PHRASE: Rule = Rule("DP", ("Det?", "Adj?", "N"), ("Det?", "Adj?", "N"), "noun phrase")
"""Table 4 row 3. The same order on both sides."""
DP_RELATIVE_CLAUSE: Rule = Rule(
    "DP", ("Det?", "Adj?", "N", "REL", "RC"), ("Det?", "RC", "REL", "Adj?", "N"), "relative clause")
"""Table 4 row 4. The relative clause adjoins to the noun phrase, so the determiner stays first on both sides (App. A)."""
RC_SUBJECT_GAP_INTRANSITIVE: Rule = Rule("RC", ("V_in", "Adv?"), ("Adv?", "V_in"), "subject gap, intransitive")
"""Table 4 row 5."""
RC_SUBJECT_GAP_TRANSITIVE: Rule = Rule("RC", ("V_dp", "Adv?", "DP"), ("DP", "Adv?", "V_dp"), "subject gap, transitive")
"""Table 4 row 6."""
RC_OBJECT_GAP: Rule = Rule("RC", ("DP", "V_dp", "Adv?"), ("DP", "Adv?", "V_dp"), "object gap")
"""Table 4 row 7. Its head-final side equals that of row 6: without case markers the two gap types collapse (App. A)."""
REL: Rule = Rule("REL", ("which | who",), ("which | who",), "relativizer")
"""Table 4 row 8. The relativizer is the same word on both sides."""

TABLE_4: tuple[Rule, ...] = (
    S_TRANSITIVE, S_INTRANSITIVE, DP_NOUN_PHRASE, DP_RELATIVE_CLAUSE,
    RC_SUBJECT_GAP_INTRANSITIVE, RC_SUBJECT_GAP_TRANSITIVE, RC_OBJECT_GAP, REL,
)
"""The full synchronous CFG in the row order of Table 4."""

OMITTED_IN_TABLE_1: frozenset[str] = frozenset({"Adj?", "Adv?"})
"""The optional symbols that Table 1 leaves out ("Optional adjectives and adverbs are omitted")."""

TABLE_1: tuple[Rule, ...] = tuple(
    Rule(
        rule.lhs,
        tuple(s for s in rule.head_initial if s not in OMITTED_IN_TABLE_1),
        tuple(s for s in rule.head_final if s not in OMITTED_IN_TABLE_1),
        rule.description.split(",")[0],
    )
    for rule in TABLE_4
)
"""Table 1: Table 4 without ``Adj?`` and ``Adv?``; the two subject-gap rows are both described as "subject gap"."""
