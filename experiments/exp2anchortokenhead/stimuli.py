"""The sentences of the three interventions on the Anchor Token Head (Sec 5).

All three experiments draw their sentences the same way. Sentence ``i`` of a frame and a modification skeleton
is drawn with the grammar's lexicaliser from ``random.Random(config.SEED_TEMPLATE.format(...))``: every noun
singular, the optional slots filled as the skeleton says, each relativizer ``which`` or ``who`` with equal
odds. It is redrawn from the same generator while a noun, verb, adjective or adverb occurs twice in it, or
while its words other than the relativizers equal those of an earlier sentence. The sentences of a frame and
skeleton are therefore distinct, share one layout, and the first ``n`` of them do not depend on how many are
drawn.

- The replacement experiments use sentences ``0 .. 63`` of a frame as recipients and ``64 .. 95`` as donors
  (:func:`sample`, ``bare`` skeleton).
- The swap experiment uses the first 128 sentences with the relativizers set afterwards so that neighbouring
  relative clauses use different words (:func:`sample_alternating`): a swapped relativizer word would show.

The frames are the 110 frames with at most two nested relative clauses (:data:`INTERVENTION_FRAMES`), the frames
of the twelve constructions of Sec 3.2.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
import torch
from jaxtyping import Int
from torch import Tensor

from experiments.exp2anchortokenhead.anchors import Position, annotate
from experiments.exp2anchortokenhead.config import MAX_DRAWS, SEED_TEMPLATE, SKELETONS
from grammar.frames import FRAMES, Frame, frame
from grammar.lexicalise import Lexicalisation, Rates, lexicalise
from grammar.lexicon import RELATIVIZERS
from grammar.linearise import HEAD_INITIAL, head_initial_tokens, realise
from grammar.structure import Clause
from grammar.vocab import VOCAB, sequence
from residualpatching.counterfactuals import repeats_open_class

INTERVENTION_FRAMES: tuple[Frame, ...] = tuple(f for f in FRAMES if f.depth <= 2)
"""The 110 frames with at most two nested relative clauses, in id order: 86 of the constructions the model was
trained on and 24 of the held-out constructions (Sec 3.2). These are the "110 frames" of Sec 5; the grammar's
other 396 frames have three nested relative clauses and are used only to evaluate the trained model. The donor
bank of the replacement experiments covers all 110; a frame's index in this tuple identifies it there."""


@dataclass(frozen=True)
class Sentences:
    """Sentences of one frame and one skeleton: one layout, one length.

    Parameters
    ----------
    frame_id : str
    skeleton : str
        A key of ``config.SKELETONS``.
    tokens : tuple[tuple[str, ...], ...]
        ``[sentence][position]``: ``<bos> head-initial <sep> head-final``.
    ids : Int[Tensor, "sentence seq"]
        ``VOCAB.encode`` of ``tokens``.
    annotation : tuple[Position, ...]
        ``anchors.annotate`` of the shared layout.

    Examples
    --------
    >>> sentences = sample("F031", 3)
    >>> len(sentences), tuple(sentences.ids.shape)
    (3, (3, 18))
    >>> " ".join(sentences.tokens[0])
    '<bos> cat which drags snake which observes fox vanishes <sep> fox observes which snake drags which cat vanishes'
    >>> sentences.head_initial
    (1, 2, 3, 4, 5, 6, 7, 8)
    """

    frame_id: str
    skeleton: str
    tokens: tuple[tuple[str, ...], ...]
    ids: Int[Tensor, "sentence seq"]
    annotation: tuple[Position, ...]

    def __len__(self) -> int:
        """Number of sentences.

        Returns
        -------
        int

        Examples
        --------
        >>> len(sample("F002", 5))
        5
        """
        return len(self.tokens)

    @property
    def head_initial(self) -> tuple[int, ...]:
        """Positions of the head-initial words, ``1 .. n``.

        Returns
        -------
        tuple[int, ...]

        Examples
        --------
        >>> sample("F002", 1).head_initial
        (1, 2, 3)
        """
        return tuple(p.index for p in self.annotation if p.side == HEAD_INITIAL)

    def keep(self, mask: Sequence[bool] | np.ndarray) -> Sentences:
        """The sentences a boolean mask selects, same layout.

        Parameters
        ----------
        mask : Sequence[bool] or np.ndarray
            One entry per sentence.

        Returns
        -------
        Sentences

        Examples
        --------
        >>> kept = sample("F002", 4).keep([True, False, True, False])
        >>> len(kept), kept.tokens[1] == sample("F002", 4).tokens[2]
        (2, True)
        """
        rows = [i for i, chosen in enumerate(np.asarray(mask, dtype=bool).tolist()) if chosen]
        return replace(self, tokens=tuple(self.tokens[i] for i in rows), ids=self.ids[rows])


def draw(frame_id: str, n: int, skeleton: str = "bare") -> list[Lexicalisation]:
    """The lexicalisations of the first ``n`` sentences of a frame and skeleton.

    Parameters
    ----------
    frame_id : str
        One of :data:`INTERVENTION_FRAMES`.
    n : int
    skeleton : str
        A key of ``config.SKELETONS``.

    Returns
    -------
    list[Lexicalisation]
        ``draw(f, n)`` is a prefix of ``draw(f, m)`` for ``m > n``.

    Raises
    ------
    RuntimeError
        When a sentence is not found within ``config.MAX_DRAWS`` draws. The smallest frame, F001 (``N V``),
        has 676 bare sentences.

    Examples
    --------
    >>> first = draw("F031", 2)[0]
    >>> [(path, slot.lemma, slot.rel) for path, slot in first.nouns.items()]
    [('S.subj', 'cat', 'which'), ('S.subj.rc_sgap.obj', 'snake', 'which'), ('S.subj.rc_sgap.obj.rc_sgap.obj', 'fox', None)]
    >>> draw("F031", 2) == draw("F031", 5)[:2]
    True
    """
    clause = frame(frame_id).clause
    det, adj, adv = SKELETONS[skeleton]
    rates = Rates(plural=0.0, det=det, adj=adj, adv=adv)
    drawn: list[Lexicalisation] = []
    seen: set[tuple[str, ...]] = set()
    for index in range(n):
        rng = random.Random(SEED_TEMPLATE.format(frame_id=frame_id, skeleton=skeleton, index=index))
        for _ in range(MAX_DRAWS):
            lex = lexicalise(clause, rng, rates)
            if repeats_open_class(lex):
                continue
            # compared without the relativizers, so that two sentences never differ in their relativizers only
            content = tuple(word for word in realise(clause, lex).head_initial if word not in RELATIVIZERS)
            if content not in seen:
                seen.add(content)
                drawn.append(lex)
                break
        else:
            raise RuntimeError(f"could not draw sentence {index} of {frame_id} ({skeleton})")
    return drawn


def with_relativizers(clause: Clause, lex: Lexicalisation, words: Sequence[str]) -> Lexicalisation:
    """A lexicalisation with its relativizers replaced.

    Parameters
    ----------
    clause : Clause
        The matrix clause of the frame.
    lex : Lexicalisation
    words : Sequence[str]
        One relativizer per relative clause, in the head-initial order of the relativizers.

    Returns
    -------
    Lexicalisation
        Every other word unchanged.

    Examples
    --------
    >>> tree = frame("F031").clause
    >>> changed = with_relativizers(tree, draw("F031", 1)[0], ("which", "who"))
    >>> " ".join(realise(tree, changed).head_initial)
    'cat which drags snake who observes fox vanishes'
    """
    paths = [path for kind, path in head_initial_tokens(clause) if kind == "REL"]
    nouns = dict(lex.nouns)
    for path, word in zip(paths, words, strict=True):
        nouns[path] = replace(nouns[path], rel=word)
    return Lexicalisation(nouns, dict(lex.verbs))


def sentences(frame_id: str, skeleton: str, lexicalisations: Sequence[Lexicalisation]) -> Sentences:
    """Lexicalisations of one frame and skeleton as token sequences with their annotation.

    Parameters
    ----------
    frame_id : str
    skeleton : str
        Recorded in the result.
    lexicalisations : Sequence[Lexicalisation]
        At least one; all must fill the same optional slots.

    Returns
    -------
    Sentences

    Raises
    ------
    ValueError
        When the lexicalisations do not share one layout.

    Examples
    --------
    >>> sentences("F002", "bare", draw("F002", 2)).tokens[1]
    ('<bos>', 'wombat', 'follows', 'jaguar', '<sep>', 'wombat', 'jaguar', 'follows')
    """
    clause = frame(frame_id).clause
    pairs = [realise(clause, lex) for lex in lexicalisations]
    if any(pair.head_initial_tokens != pairs[0].head_initial_tokens for pair in pairs):
        raise ValueError(f"sentences of {frame_id} do not share one layout")
    tokens = tuple(tuple(sequence(pair.head_initial, pair.head_final)) for pair in pairs)
    ids = torch.tensor([VOCAB.encode(row) for row in tokens], dtype=torch.long)
    return Sentences(frame_id, skeleton, tokens, ids, annotate(clause, pairs[0]))


def sample(frame_id: str, n: int, skeleton: str = "bare") -> Sentences:
    """The first ``n`` sentences of a frame and skeleton, relativizers as drawn.

    Parameters
    ----------
    frame_id : str
    n : int
    skeleton : str

    Returns
    -------
    Sentences

    Examples
    --------
    >>> " ".join(sample("F006", 1).tokens[0])
    '<bos> quail which exercises rescues vulture <sep> exercises which quail vulture rescues'
    >>> tuple(sample("F033", 2, "det").ids.shape), tuple(sample("F033", 2, "full").ids.shape)
    ((2, 24), (2, 36))
    """
    return sentences(frame_id, skeleton, draw(frame_id, n, skeleton))


def sample_alternating(frame_id: str, n: int, skeleton: str = "bare") -> Sentences:
    """The first ``n`` sentences of a frame and skeleton with alternating relativizers.

    The other words are those of :func:`sample`. In the even sentences the relative clauses use ``which``,
    ``who``, ``which``, ... in head-initial order; in the odd sentences ``who``, ``which``, ``who``, ...

    Parameters
    ----------
    frame_id : str
    n : int
    skeleton : str

    Returns
    -------
    Sentences

    Examples
    --------
    >>> [" ".join(row[1:9]) for row in sample_alternating("F031", 2).tokens]
    ['cat which drags snake who observes fox vanishes', 'aardvark who kicks fox which sees urchin zooms']
    """
    clause = frame(frame_id).clause
    n_relativizers = sum(kind == "REL" for kind, _ in head_initial_tokens(clause))
    lexicalisations = []
    for row, lex in enumerate(draw(frame_id, n, skeleton)):
        words = tuple(RELATIVIZERS[(row + k) % 2] for k in range(n_relativizers))
        lexicalisations.append(with_relativizers(clause, lex, words))
    return sentences(frame_id, skeleton, lexicalisations)
