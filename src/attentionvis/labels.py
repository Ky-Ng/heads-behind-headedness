"""The word class printed under each head-initial token in the right panel of Fig 7 (Sec 5)."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

from grammar.linearise import SentencePair

WORD_CLASSES: Mapping[str, str] = MappingProxyType({"DET": "det", "ADJ": "adj", "N": "noun", "REL": "rel", "V": "verb",
                                                    "ADV": "adv"})
"""Kind of a grammar token (``grammar.linearise.Token``) -> the word class as printed in Fig 7: determiner,
adjective, noun, relativizer, verb, adverb. The abbreviations are the ones in the paper's panels."""


def word_classes(pair: SentencePair) -> tuple[str, ...]:
    """The word class of every position from ``<bos>`` to the last head-initial word.

    Parameters
    ----------
    pair : SentencePair
        From ``grammar.linearise.realise``.

    Returns
    -------
    tuple[str, ...]
        One entry per position of ``<bos> HEAD-INITIAL``; the entry of ``<bos>`` is the empty string.

    Examples
    --------
    The sentence of Fig 7a, ``the dog chases this cat``.

    >>> from grammar.frames import frame
    >>> from grammar.lexicalise import Lexicalisation, NounSlot, VerbSlot
    >>> from grammar.linearise import realise
    >>> lex = Lexicalisation({"S.subj": NounSlot("dog", "sg", "the", None), "S.obj": NounSlot("cat", "sg", "this", None)},
    ...                      {"S": VerbSlot("chases", None, "S.subj")})
    >>> word_classes(realise(frame("F002").clause, lex))
    ('', 'det', 'noun', 'verb', 'det', 'noun')
    """
    return ("", *(WORD_CLASSES[kind] for kind, _ in pair.head_initial_tokens))
