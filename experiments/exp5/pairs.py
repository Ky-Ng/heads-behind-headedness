"""The seeded sentence pairs of Experiment 5: pair ``i`` has one word assignment for every contrast and variant.

:func:`pair_words` draws the words of pair ``i`` from one deterministic stream, ``random.Random("exp5:<i>")``, and the
determiner of each noun from a stream keyed by ``i`` and the noun, ``random.Random("exp5:<i>:<noun>")``. Nothing else
is random: a contrast and a variant only choose which of the words are used and where. So C1 and C1-trained are the
same words at the same positions up to the shared verb, and a noun has the same determiner wherever it appears.

All nouns are singular, there are no adverbs, and the open-class words of a pair (nouns, verbs, the adjective) are
distinct, so no open-class word occurs twice in a sentence.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass

from experiments.exp5.config import BARE, DIRECTIONS, N_PAIRS, VERB_INTO_ADJ
from experiments.exp5.contrasts import WORD_KEYS, Contrast, Layout, Words, contrast, layout
from grammar.lexicon import ADJECTIVES, DETERMINERS, NOUNS, RELATIVIZERS, SINGULAR, V_DP_VERBS, V_IN_VERBS
from grammar.linearise import SentencePair
from grammar.vocab import sequence

STREAM: str = "exp5"
"""Prefix of the seeds of the word streams."""

OPEN_CLASS_KEYS: tuple[str, ...] = ("n1", "n2", "n3", "n4", "adj", "vx", "vb", "vy", "vc", "vm", "vo", "vin", "vin2")
"""The keys of ``contrasts.Words`` that hold open-class words; their values are distinct within a pair."""


def pair_words(i: int) -> Words:
    """The word assignment of pair ``i``.

    The draws from ``random.Random("exp5:<i>")``, in order: four nouns without replacement (``n1`` .. ``n4``); six
    transitive verbs without replacement (``vb``, ``vx``, ``vy``, ``vc``, ``vm``, ``vo``); two intransitive verbs
    without replacement (``vin``, ``vin2``); one adjective; three relativizers, each ``which`` or ``who``
    (``r1``, ``r2``, ``r3``). Then determiner ``d<k>`` of noun ``n<k>`` from ``random.Random("exp5:<i>:<noun>")``,
    uniform over the three singular determiners. The order is part of the definition of the pairs.

    Parameters
    ----------
    i : int

    Returns
    -------
    Words
        Every key of ``contrasts.WORD_KEYS``.

    Examples
    --------
    >>> words = pair_words(0)
    >>> [words[key] for key in ("n1", "n2", "adj", "vx", "vb", "r1")]
    ['iguana', 'dog', 'zany', 'kicks', 'touches', 'who']
    >>> words == pair_words(0), words == pair_words(1)
    (True, False)
    """
    rng = random.Random(f"{STREAM}:{i}")
    nouns = rng.sample([singular for singular, _ in NOUNS], 4)
    transitive = rng.sample([singular for singular, _ in V_DP_VERBS], 6)
    intransitive = rng.sample([singular for singular, _ in V_IN_VERBS], 2)
    adjective = rng.choice(ADJECTIVES)
    relativizers = [rng.choice(RELATIVIZERS) for _ in range(3)]
    determiners = [random.Random(f"{STREAM}:{i}:{noun}").choice(DETERMINERS[SINGULAR]) for noun in nouns]
    words = {"n1": nouns[0], "n2": nouns[1], "n3": nouns[2], "n4": nouns[3],
             "d1": determiners[0], "d2": determiners[1], "d3": determiners[2], "d4": determiners[3],
             "adj": adjective, "vx": transitive[1], "vb": transitive[0], "vy": transitive[2], "vc": transitive[3],
             "vm": transitive[4], "vo": transitive[5], "vin": intransitive[0], "vin2": intransitive[1],
             "r1": relativizers[0], "r2": relativizers[1], "r3": relativizers[2]}
    assert tuple(words) == WORD_KEYS
    assert len({words[key] for key in OPEN_CLASS_KEYS}) == len(OPEN_CLASS_KEYS), words
    return words


@dataclass(frozen=True)
class Pair:
    """One sentence pair of a contrast and variant.

    Parameters
    ----------
    index : int
        ``i``: the pair's number, which fixes its words.
    contrast : str
        Name of the contrast (``config.CONTRAST_NAMES``).
    variant : str
        ``"bare"`` or ``"det"``.
    words : Words
        :func:`pair_words` of ``index``.
    adjective, verb : SentencePair
        The adjective sentence and the verb sentence.
    layout : Layout
        Their positions and the tokens of the measurements (``contrasts.layout``).

    Examples
    --------
    >>> pair = sample_pairs("C1", n_pairs=1)[0]
    >>> pair.adjective.strings()
    ('iguana who zany dog touches waits', 'zany dog touches who iguana waits')
    >>> pair.verb.strings()
    ('iguana who kicks dog touches tiger', 'dog kicks who iguana tiger touches')
    >>> pair.original("adj_into_verb") is pair.verb, pair.counterfactual("adj_into_verb") is pair.adjective
    (True, True)
    >>> pair.tokens("verb_into_adj")[0]
    ('<bos>', 'iguana', 'who', 'zany', 'dog', 'touches', 'waits', '<sep>', 'zany', 'dog', 'touches', 'who', 'iguana', 'waits')
    """

    index: int
    contrast: str
    variant: str
    words: Words
    adjective: SentencePair
    verb: SentencePair
    layout: Layout

    def original(self, direction: str) -> SentencePair:
        """The sentence patched into: the adjective sentence in ``verb_into_adj``, the verb sentence in ``adj_into_verb``."""
        assert direction in DIRECTIONS, direction
        return self.adjective if direction == VERB_INTO_ADJ else self.verb

    def counterfactual(self, direction: str) -> SentencePair:
        """The sentence patched from: the verb sentence in ``verb_into_adj``, the adjective sentence in ``adj_into_verb``."""
        assert direction in DIRECTIONS, direction
        return self.verb if direction == VERB_INTO_ADJ else self.adjective

    def tokens(self, direction: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """The original and the counterfactual of a direction as ``<bos> head-initial <sep> head-final``; index = position."""
        return tuple(tuple(sequence(sentence.head_initial, sentence.head_final))
                     for sentence in (self.original(direction), self.counterfactual(direction)))


def build_pair(which: Contrast, words: Words, variant: str = BARE, index: int = -1) -> Pair:
    """A pair of a contrast from any word assignment, with every check of ``contrasts.layout``.

    Parameters
    ----------
    which : Contrast
    words : Words
    variant : str
    index : int
        ``-1`` for a pair that is not drawn by :func:`pair_words` (``contrasts.EXAMPLE``).

    Returns
    -------
    Pair

    Examples
    --------
    >>> from experiments.exp5.contrasts import EXAMPLE
    >>> build_pair(contrast("C5"), EXAMPLE, "det").verb.strings()[0]
    'the dog sees this cat which every owl who hugs bird chases'
    """
    adjective, verb = which.build(words, variant)
    return Pair(index, which.name, variant, words, adjective, verb, layout(adjective, verb, words))


def sample_pairs(contrast_name: str, variant: str = BARE, n_pairs: int = N_PAIRS) -> tuple[Pair, ...]:
    """Pairs ``0 .. n_pairs - 1`` of a contrast in a variant.

    Parameters
    ----------
    contrast_name : str
        ``C1`` .. ``C5``, ``C1-trained`` .. ``C3-trained``.
    variant : str
        ``"bare"`` or ``"det"``.
    n_pairs : int

    Returns
    -------
    tuple[Pair, ...]
        All with the same positions (``Layout.positions``), so a grid runs them as one batch.

    Raises
    ------
    AssertionError
        When a pair fails a check of ``contrasts.layout``, or two pairs differ in their positions.

    Examples
    --------
    >>> pairs = sample_pairs("C1-trained", "det", 3)
    >>> pairs[0].verb.strings()[0]
    'this iguana who kicks dog touches this tiger which pushes the jaguar who waits'
    >>> {pair.layout.positions for pair in pairs}
    {(4, 6, 3, 15, 14)}
    >>> [pair.words for pair in pairs] == [pair.words for pair in sample_pairs("C4", "bare", 3)]
    True
    """
    which = contrast(contrast_name)
    pairs = tuple(build_pair(which, pair_words(i), variant, i) for i in range(n_pairs))
    assert_one_layout(pairs)
    return pairs


def assert_one_layout(pairs: Sequence[Pair]) -> None:
    """Assert that the pairs share their positions and that both sentences of all of them have one length each.

    Examples
    --------
    >>> assert_one_layout(sample_pairs("C2", "det", 4))
    """
    first = pairs[0]
    for pair in pairs:
        assert pair.layout.same_positions(first.layout), (first.layout, pair.layout)
        assert len(pair.adjective.head_final) == len(first.adjective.head_final) == first.layout.n_adjective
        assert len(pair.verb.head_final) == len(first.verb.head_final) == first.layout.n_verb
