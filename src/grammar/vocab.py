"""The vocabulary and the sequence template ``<bos> head-initial <sep> head-final`` (paper Sec 2.2).

A training or evaluation sequence is the head-initial (English) sentence followed by its
head-final (Zapanese) translation, one token per word:

    position   0       1 .. n          n + 1    n + 2 .. 2n + 1
    token      <bos>   head-initial    <sep>    head-final

There is no end-of-sequence token: the translation has exactly as many words as the source.

Token ids are those of the trained checkpoints: ``<pad>`` 0, ``<bos>`` 1, ``<sep>`` 2, then every
word in sorted order from id 3. The words are the 215 word forms of Table 3 (``lexicon.py``) and
53 words that never occur in the data (``unused_words.py``), 268 in all, so the vocabulary has
271 entries.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from grammar.lexicon import ADJECTIVES, ADVERBS, DETERMINERS, NOUNS, RELATIVIZERS, VERBS
from grammar.unused_words import UNUSED_WORDS

PAD: str = "<pad>"
"""Padding token; id 0. Not part of the template of Sec 2.2: it fills a batch behind the shorter sequences."""
BOS: str = "<bos>"
"""First token of every sequence (Sec 2.2 template); id 1."""
SEP: str = "<sep>"
"""Separator between the head-initial sentence and its head-final translation (Sec 2.2 template); id 2."""
SPECIAL_TOKENS: tuple[str, ...] = (PAD, BOS, SEP)
"""The special tokens in id order. There is no ``<unk>``, and no ``<eos>`` although Sec 2.2 writes the template
with one."""


@dataclass(frozen=True)
class Vocabulary:
    """A word-level vocabulary: token <-> id.

    Parameters
    ----------
    tokens : tuple[str, ...]
        Every token; the id of a token is its index.

    Raises
    ------
    ValueError
        If a token occurs twice.

    Examples
    --------
    >>> v = Vocabulary(("<pad>", "<bos>", "<sep>", "cats", "sleep"))
    >>> len(v), v.encode(["<bos>", "cats", "sleep"]), v.decode([3, 4])
    (5, [1, 3, 4], ['cats', 'sleep'])
    """

    tokens: tuple[str, ...]
    _ids: Mapping[str, int] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Reject duplicate tokens and build the token -> id index.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If a token occurs twice.

        Examples
        --------
        >>> Vocabulary(("<pad>", "cats", "cats"))
        Traceback (most recent call last):
        ValueError: vocabulary tokens must be unique
        """
        object.__setattr__(self, "tokens", tuple(self.tokens))
        if len(set(self.tokens)) != len(self.tokens):
            raise ValueError("vocabulary tokens must be unique")
        object.__setattr__(self, "_ids", {token: i for i, token in enumerate(self.tokens)})

    def __len__(self) -> int:
        """Number of tokens.

        Returns
        -------
        int

        Examples
        --------
        >>> len(VOCAB)
        271
        """
        return len(self.tokens)

    def id(self, token: str) -> int:
        """Id of one token.

        Parameters
        ----------
        token : str

        Returns
        -------
        int

        Raises
        ------
        KeyError
            For a token outside the vocabulary.

        Examples
        --------
        >>> VOCAB.id("aardvark"), VOCAB.id("who")
        (3, 240)
        """
        return self._ids[token]

    def encode(self, tokens: Sequence[str]) -> list[int]:
        """Ids of a token sequence.

        Parameters
        ----------
        tokens : Sequence[str]

        Returns
        -------
        list[int]

        Examples
        --------
        >>> VOCAB.encode(sequence(["cats", "sleep"], ["cats", "sleep"]))
        [1, 26, 190, 2, 26, 190]
        """
        return [self._ids[token] for token in tokens]

    def decode(self, ids: Sequence[int]) -> list[str]:
        """Tokens of an id sequence.

        Parameters
        ----------
        ids : Sequence[int]

        Returns
        -------
        list[str]

        Examples
        --------
        >>> VOCAB.decode([1, 26, 190, 2])
        ['<bos>', 'cats', 'sleep', '<sep>']
        """
        return [self.tokens[i] for i in ids]


def lexicon_words() -> frozenset[str]:
    """Every word form of Table 3: both numbers of every noun and verb, adjectives, adverbs, determiners, relativizers.

    Returns
    -------
    frozenset[str]
        215 words: 52 noun forms, 104 verb forms, 26 adjectives, 26 adverbs, 5 determiners, 2 relativizers.

    Examples
    --------
    >>> len(lexicon_words()), sorted(lexicon_words())[:3]
    (215, ['aardvark', 'aardvarks', 'admire'])
    """
    words = [form for pair in NOUNS for form in pair]
    words += [form for verbs in VERBS.values() for pair in verbs for form in pair]
    words += [*ADJECTIVES, *ADVERBS, *RELATIVIZERS]
    words += [determiner for determiners in DETERMINERS.values() for determiner in determiners]
    return frozenset(words)


VOCAB: Vocabulary = Vocabulary((*SPECIAL_TOKENS, *sorted(lexicon_words() | set(UNUSED_WORDS))))
"""The vocabulary of the trained models: the special tokens, then the 268 words sorted (ids 3 to 270): the 215
word forms of Table 3 and the 53 of ``unused_words.py``. Equal to ``tokenizer.json`` of the checkpoints
(``tests/grammar/test_vocab.py``)."""
PAD_ID: int = VOCAB.id(PAD)
"""Id of ``<pad>``: 0."""
BOS_ID: int = VOCAB.id(BOS)
"""Id of ``<bos>``: 1."""
SEP_ID: int = VOCAB.id(SEP)
"""Id of ``<sep>``: 2."""


def sequence(head_initial: Sequence[str], head_final: Sequence[str]) -> list[str]:
    """The token sequence of one sentence pair: ``<bos> head-initial <sep> head-final``.

    Parameters
    ----------
    head_initial : Sequence[str]
        English words.
    head_final : Sequence[str]
        Zapanese words.

    Returns
    -------
    list[str]

    Examples
    --------
    >>> sequence(["the", "dog", "chases", "cats"], ["the", "dog", "cats", "chases"])
    ['<bos>', 'the', 'dog', 'chases', 'cats', '<sep>', 'the', 'dog', 'cats', 'chases']
    """
    return [BOS, *head_initial, SEP, *head_final]


def sequence_length(n_words: int) -> int:
    """Number of tokens of the sequence of a sentence with ``n_words`` words per side.

    Parameters
    ----------
    n_words : int

    Returns
    -------
    int
        ``2 * n_words + 2``: both sides, ``<bos>`` and ``<sep>``.

    Examples
    --------
    >>> sequence_length(4)
    10
    """
    return len(sequence([""] * n_words, [""] * n_words))

