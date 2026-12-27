"""The disjoint vocabulary, and the conversion of the paper's token ids to it.

All sentences are drawn and encoded with the paper's code (``grammar``, ``training.batches``) and converted afterwards.
The two vocabularies therefore see the same sentences, in the same order, at the same position offsets.
"""

from __future__ import annotations

from functools import lru_cache

import torch
from jaxtyping import Int
from torch import Tensor

from experiments.exp6.config import DISJOINT, SHARED
from grammar.vocab import SEP_ID, SPECIAL_TOKENS, VOCAB, Vocabulary, lexicon_words

SOURCE_SUFFIX: str = "_en"
"""Ending of the tokens of head-initial words."""
TARGET_SUFFIX: str = "_zp"
"""Ending of the tokens of head-final words."""

DISJOINT_VOCAB: Vocabulary = Vocabulary((
    *SPECIAL_TOKENS,
    *(word + SOURCE_SUFFIX for word in sorted(lexicon_words())),
    *(word + TARGET_SUFFIX for word in sorted(lexicon_words())),
))
"""``<pad>`` 0, ``<bos>`` 1, ``<sep>`` 2, the 215 words as source tokens (3-217), the same 215 as target tokens (218-432).
The 53 words of the paper's vocabulary that never occur in the data are left out."""


def vocabulary(name: str) -> Vocabulary:
    """The vocabulary called ``name``.

    Examples
    --------
    >>> len(vocabulary("shared")), len(vocabulary("disjoint"))
    (271, 433)
    """
    return {SHARED: VOCAB, DISJOINT: DISJOINT_VOCAB}[name]


@lru_cache(maxsize=1)
def _tables() -> tuple[Tensor, Tensor]:
    """Paper id -> disjoint id, for the tokens up to ``<sep>`` and after it; -1 for a word the data never use."""
    source = torch.full((len(VOCAB),), -1, dtype=torch.long)
    target = source.clone()
    for token in SPECIAL_TOKENS:
        source[VOCAB.id(token)] = target[VOCAB.id(token)] = DISJOINT_VOCAB.id(token)
    for word in lexicon_words():
        source[VOCAB.id(word)] = DISJOINT_VOCAB.id(word + SOURCE_SUFFIX)
        target[VOCAB.id(word)] = DISJOINT_VOCAB.id(word + TARGET_SUFFIX)
    return source, target


def convert(ids: Int[Tensor, "batch sequence"], name: str) -> Int[Tensor, "batch sequence"]:
    """Sequences in the paper's token ids -> the same sequences in the ids of the vocabulary ``name``.

    Examples
    --------
    >>> ids = torch.tensor([VOCAB.encode(["<bos>", "cats", "sleep", "<sep>", "cats", "sleep", "<pad>"])])
    >>> DISJOINT_VOCAB.decode(convert(ids, "disjoint")[0].tolist())
    ['<bos>', 'cats_en', 'sleep_en', '<sep>', 'cats_zp', 'sleep_zp', '<pad>']
    >>> convert(ids, "shared") is ids
    True
    """
    if name == SHARED:
        return ids
    if name != DISJOINT:
        raise ValueError(f"unknown vocabulary {name!r}")
    source, target = (table.to(ids.device) for table in _tables())
    after_separator = (ids == SEP_ID).cumsum(dim=1) > 0
    converted = torch.where(after_separator, target[ids], source[ids])
    if bool((converted < 0).any()):
        raise ValueError("a word outside the lexicon has no disjoint token")
    return converted
