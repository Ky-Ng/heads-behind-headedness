"""Anchor tokens: which token "opens" the clause each head-initial word belongs to (Sec 5, "Setup"; Fig 7).

Sec 5: "We identify a set of anchor tokens -- <bos>, matrix verb, and relativers -- which 'open' a matrix subject,
matrix object, and relative clauses respectively. Each token attends to its corresponding anchor token."

The rule, read off the clause tree of a frame (not off measured attention):

- A word inside a relative clause has that clause's **relativizer** as its anchor. The relativizer belongs to
  the clause it opens, so it is its own anchor. The noun a relative clause modifies belongs to the clause
  outside; a verb that closes a clause after a nested clause (``see`` in ``which birds who fly see``, Fig 7c)
  has its own clause's relativizer as anchor, not the nearer one.
- A word of the matrix subject outside any relative clause has ``<bos>`` as its anchor.
- The **matrix verb** is its own anchor, and the anchor of everything of the matrix clause after it
  (its adverb, the matrix object).

Every head-initial word thus has one anchor token, and in a frame of depth at most 2 the anchor is of one of
the six classes of ``config.ANCHOR_CLASSES``. The class says on which side of the matrix clause the word is
(subject, or verb and object) and how many relative clauses contain it (0, 1 or 2).

:func:`annotate` gives one :class:`Position` per position of ``<bos> head-initial <sep> head-final``;
:func:`anchor_positions` says where the anchor token of each class stands.

The rule is not read off the model. ``anchor_attention.py`` measures how far the attention of layer 1 head 0
follows it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from experiments.exp2anchortokenhead.config import (
    BOS_ANCHOR, MATRIX_VERB_ANCHOR, OBJECT_RELATIVIZER_1, OBJECT_RELATIVIZER_2, SUBJECT_RELATIVIZER_1, SUBJECT_RELATIVIZER_2,
)
from grammar.linearise import HEAD_FINAL, HEAD_INITIAL, SentencePair, Token, token_clause
from grammar.structure import MATRIX, Clause
from grammar.vocab import BOS, SEP
from residualpatching.sites import PARTS_OF_SPEECH

BOS_TOKEN: Token = ("BOS", "")
"""The anchor of the matrix subject, written as a token: ``<bos>`` is no word slot of the grammar."""

MATRIX_VERB_TOKEN: Token = ("V", MATRIX)
"""The matrix verb's token."""


def anchor_token(token: Token, clause: Clause) -> Token:
    """The anchor token of a head-initial word.

    Parameters
    ----------
    token : Token
        ``(kind, path)`` of a word slot of ``clause`` (``grammar.linearise``).
    clause : Clause
        The matrix clause of the frame.

    Returns
    -------
    Token
        :data:`BOS_TOKEN`, :data:`MATRIX_VERB_TOKEN`, or ``("REL", path of the modified noun)``.

    Examples
    --------
    ``N [N [_ V] V _] V N``: the frame of ``the dog which birds who fly see chases this cat`` (Fig 7c).

    >>> from grammar.frames import frame
    >>> tree = frame("F038").clause
    >>> anchor_token(("N", "S.subj"), tree), anchor_token(("V", "S"), tree), anchor_token(("N", "S.obj"), tree)
    (('BOS', ''), ('V', 'S'), ('V', 'S'))
    >>> anchor_token(("REL", "S.subj"), tree), anchor_token(("N", "S.subj.rc_ogap.subj"), tree)
    (('REL', 'S.subj'), ('REL', 'S.subj'))
    >>> anchor_token(("V", "S.subj.rc_ogap.subj.rc_sgap"), tree), anchor_token(("V", "S.subj.rc_ogap"), tree)  # fly, see
    (('REL', 'S.subj.rc_ogap.subj'), ('REL', 'S.subj'))
    """
    owner = token_clause(token, clause)
    if owner != MATRIX:
        return ("REL", owner.rsplit(".", 1)[0])  # the clause path is the modified noun's path plus the gap type
    return BOS_TOKEN if token[1].startswith(f"{MATRIX}.subj") else MATRIX_VERB_TOKEN


def anchor_class(anchor: Token) -> str:
    """The class of an anchor token: one of ``config.ANCHOR_CLASSES``.

    Parameters
    ----------
    anchor : Token
        From :func:`anchor_token`.

    Returns
    -------
    str

    Raises
    ------
    ValueError
        For the relativizer of a relative clause nested more than two deep (no frame of depth at most 2 has one).

    Examples
    --------
    >>> anchor_class(("BOS", "")), anchor_class(("V", "S")), anchor_class(("REL", "S.subj"))
    ('<bos>', 'matrix verb', 'matrix subject relativizer 1')
    >>> anchor_class(("REL", "S.obj.rc_sgap.obj"))
    'matrix object relativizer 2'
    """
    if anchor == BOS_TOKEN:
        return BOS_ANCHOR
    if anchor == MATRIX_VERB_TOKEN:
        return MATRIX_VERB_ANCHOR
    level = anchor[1].count(".rc_") + 1
    if level > 2:
        raise ValueError(f"relativizer at nesting level {level}: {anchor}")
    on_subject = anchor[1].startswith(f"{MATRIX}.subj")
    if level == 1:
        return SUBJECT_RELATIVIZER_1 if on_subject else OBJECT_RELATIVIZER_1
    return SUBJECT_RELATIVIZER_2 if on_subject else OBJECT_RELATIVIZER_2


@dataclass(frozen=True)
class Position:
    """One position of a sequence ``<bos> head-initial <sep> head-final``.

    Parameters
    ----------
    index : int
        Sequence position; ``<bos>`` is 0.
    side : str
        ``"<bos>"``, ``"head_initial"``, ``"<sep>"`` or ``"head_final"``: the two markers are their own sides.
    token : Token, optional
        The word slot ``(kind, path)``; ``None`` for the markers. The same on both sides for a word and its copy.
    part_of_speech : str, optional
        ``determiner``, ``adjective``, ``noun``, ``relativizer``, ``verb`` or ``adverb``; ``None`` for the markers.
    anchor : int, optional
        Head-initial words only: the sequence position of the word's anchor token (0 for ``<bos>``).
    anchor_class : str, optional
        Head-initial words only: the class of that anchor token (``config.ANCHOR_CLASSES``).
    source : int, optional
        Head-final words only: the sequence position of the head-initial word this word is a copy of.

    Examples
    --------
    >>> word = Position(3, "head_initial", ("V", "S"), "verb", anchor=3, anchor_class="matrix verb")
    >>> word.is_anchor, Position(0, "<bos>").is_anchor
    (True, False)
    """

    index: int
    side: str
    token: Token | None = None
    part_of_speech: str | None = None
    anchor: int | None = None
    anchor_class: str | None = None
    source: int | None = None

    @property
    def is_anchor(self) -> bool:
        """Whether the position is an anchor token among the words: a relativizer or the matrix verb.

        Returns
        -------
        bool
            True when the word is its own anchor. ``<bos>``, the third kind of anchor token, is not a word.

        Examples
        --------
        >>> Position(2, "head_initial", ("REL", "S.subj"), "relativizer", anchor=2).is_anchor
        True
        """
        return self.anchor is not None and self.anchor == self.index


def annotate(clause: Clause, sentence: SentencePair) -> tuple[Position, ...]:
    """One :class:`Position` per sequence position of a sentence.

    The result depends on the frame and on which optional slots the sentence fills, not on its words: it is the
    same for all sentences of one frame and skeleton.

    Parameters
    ----------
    clause : Clause
        The matrix clause of the sentence's frame.
    sentence : SentencePair
        ``grammar.linearise.realise(clause, lexicalisation)``.

    Returns
    -------
    tuple[Position, ...]
        ``2n + 2`` positions for ``n`` words per side; ``result[i].index == i``.

    Examples
    --------
    The frame of ``cat which drags snake who observes fox vanishes`` (Fig 7b, Fig 8), here with a determiner on every noun:

    >>> from grammar.frames import frame
    >>> from grammar.lexicalise import bare_example
    >>> from grammar.linearise import realise
    >>> tree = frame("F031").clause
    >>> annotation = annotate(tree, realise(tree, bare_example(tree)))   # the aardvark which admires the bird which ...
    >>> [(p.index, p.part_of_speech, p.anchor) for p in annotation[1:6]]
    [(1, 'determiner', 0), (2, 'noun', 0), (3, 'relativizer', 3), (4, 'verb', 3), (5, 'determiner', 3)]
    >>> annotation[3].anchor_class, annotation[11].anchor_class, annotation[12].side
    ('matrix subject relativizer 1', 'matrix verb', '<sep>')
    >>> annotation[-1].side, annotation[-1].token, annotation[-1].source   # the last head-final word copies the matrix verb
    ('head_final', ('V', 'S'), 11)
    """
    tokens = sentence.head_initial_tokens
    n = len(tokens)
    position_of: dict[Token, int] = {BOS_TOKEN: 0} | {token: i for i, token in enumerate(tokens, 1)}
    words = []
    for i, token in enumerate(tokens, 1):
        anchor = anchor_token(token, clause)
        words.append(Position(i, HEAD_INITIAL, token, PARTS_OF_SPEECH[token[0]], position_of[anchor], anchor_class(anchor)))
    copies = [Position(n + 2 + j, HEAD_FINAL, token, PARTS_OF_SPEECH[token[0]], source=1 + sentence.source[j])
              for j, token in enumerate(sentence.head_final_tokens)]
    return (Position(0, BOS), *words, Position(n + 1, SEP), *copies)


def anchor_positions(annotation: Sequence[Position]) -> dict[str, int]:
    """Sequence position of the anchor token of each anchor class present in a layout.

    Parameters
    ----------
    annotation : Sequence[Position]

    Returns
    -------
    dict[str, int]
        Anchor class -> position; ``<bos>`` is always present, at 0.

    Examples
    --------
    >>> from grammar.frames import frame
    >>> from grammar.lexicalise import Rates, lexicalise
    >>> from grammar.linearise import realise
    >>> import random
    >>> tree = frame("F031").clause   # N which V N who V N V
    >>> bare = lexicalise(tree, random.Random(0), Rates(plural=0.0, det=0.0, adj=0.0, adv=0.0))
    >>> anchor_positions(annotate(tree, realise(tree, bare)))
    {'<bos>': 0, 'matrix subject relativizer 1': 2, 'matrix subject relativizer 2': 5, 'matrix verb': 8}
    """
    return {BOS_ANCHOR: 0} | {p.anchor_class: p.index for p in annotation if p.is_anchor}
