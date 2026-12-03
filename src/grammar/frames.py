"""The frame table: every clause tree of the dataset with its id, its construction and its split (paper Sec 3.2).

A **frame** is one clause tree: the verb class of every clause, which nouns carry a relative
clause, and the gap type of every relative clause. Optional determiners, adjectives and adverbs,
number and the words themselves are not part of a frame; they are drawn per sentence
(``lexicalise.py``). A construction ``(s, o)`` holds between 1 and 36 frames; (1,0), for example,
is the three frames F006 (subject-gap intransitive relative clause on the subject), F007
(subject-gap transitive) and F008 (object-gap).

Sec 3.2 defines a frame as "a specific instance of a pair (e.g. (1,0)) with optional determiners,
adjectives, and adverbs slots (e.g. 'Det Adj Noun [REL Adj Noun Verb] Verb Adv Noun')". The frame
of the code is the tree alone, ``N [N V _] V N`` for that example.

The table has 506 frames: 110 with at most two nested relative clauses (the nine transitive and
three intransitive constructions) and 396 with three, used only for evaluation. Ids are frozen in
``frame_ids.py``.

Whether a frame is trained or held out depends on the training mixture (``constructions.py``).
``Frame.split`` and ``Frame.trained`` are properties and answer for the paper's mixture, the one
every analysed model was trained on. For another mixture of the sweep use
``constructions.split_of(frame.clause, mixture)``, or :func:`frames_by_split` and
:func:`stream_buckets`, which take the mixture as an argument.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from types import MappingProxyType

from grammar.constructions import (
    PAPER_MIXTURE, TRAIN, Construction, construction_of, split_of, split_order, stream_bucket, stream_weights,
)
from grammar.frame_ids import FRAME_SKELETONS
from grammar.lexicalise import bare_example
from grammar.linearise import head_initial_tokens, realise
from grammar.structure import Clause, parse_skeleton
from grammar.vocab import sequence_length


@dataclass(frozen=True)
class Frame:
    """One frame: a clause tree and its frozen id.

    Parameters
    ----------
    frame_id : str
        ``F001`` ... ``F888`` (``frame_ids.py``).
    clause : Clause
        The matrix clause of the tree.

    Examples
    --------
    >>> f = frame("F007"); f.construction, f.depth, f.split, f.trained
    ((1, 0), 1, 'subj1_obj0', False)
    >>> f.bare_example
    ('the aardvark which bites the bird admires the cat', 'the the bird bites which aardvark the cat admires')
    """

    frame_id: str
    clause: Clause

    @property
    def construction(self) -> Construction:
        """The construction ``(s, o)`` of the frame (``o`` is ``None`` for an intransitive frame).

        Returns
        -------
        Construction

        Examples
        --------
        >>> frame("F002").construction, frame("F031").construction
        ((0, 0), (2, None))
        """
        return construction_of(self.clause)

    @property
    def depth(self) -> int:
        """Largest number of relative clauses nested inside one another: 0 to 3.

        Returns
        -------
        int

        Examples
        --------
        >>> frame("F002").depth, frame("F493").depth
        (0, 3)
        """
        return self.clause.depth()

    @property
    def bare_example(self) -> tuple[str, str]:
        """The fixed example sentence of the frame, ``(head-initial, head-final)``: singular nouns with ``the``, no adjective or adverb.

        Returns
        -------
        tuple[str, str]

        Examples
        --------
        >>> frame("F002").bare_example
        ('the aardvark admires the bird', 'the aardvark the bird admires')
        """
        return realise(self.clause, bare_example(self.clause)).strings()

    @property
    def longest_sequence(self) -> int:
        """Tokens of the longest sequence of the frame: both sides with every optional slot filled, ``<bos>`` and ``<sep>``.

        Returns
        -------
        int

        Examples
        --------
        >>> frame("F002").longest_sequence      # <bos> Det Adj N V Adv Det Adj N <sep> ... (8 words per side)
        18
        """
        return sequence_length(len(head_initial_tokens(self.clause)))

    @property
    def split(self) -> str:
        """The split of the frame under the paper's training mixture (``constructions.PAPER_MIXTURE``).

        For another mixture use ``constructions.split_of(frame.clause, mixture)``.

        Returns
        -------
        str
            ``"train"``, the name of a held-out construction, or a depth-3 split.

        Examples
        --------
        >>> frame("F002").split, frame("F006").split, frame("F003").split, frame("F493").split
        ('train', 'subj1_obj0', 'intransitive_subj1', 'rc_rc_rc_matrix_subject')
        >>> frame("F006").split == TRAIN, frame("F002").split == TRAIN
        (False, True)
        """
        return split_of(self.clause, PAPER_MIXTURE)

    @property
    def trained(self) -> bool:
        """Whether the frame is a training frame of the paper's training mixture.

        Returns
        -------
        bool

        Examples
        --------
        >>> frame("F031").trained, frame("F007").trained
        (True, False)
        """
        return self.split == TRAIN


FRAMES: tuple[Frame, ...] = tuple(Frame(frame_id, parse_skeleton(text)) for frame_id, text in FRAME_SKELETONS.items())
"""Every frame in id order: the 110 of depth <= 2 (``F001`` ... ``F140``) that make up the twelve constructions
of Sec 3.2, then the 396 of depth 3 (``F493`` ... ``F888``)."""

_BY_ID: Mapping[str, Frame] = MappingProxyType({f.frame_id: f for f in FRAMES})
"""Frame id -> frame."""


def frame(frame_id: str) -> Frame:
    """The frame with a given id.

    Parameters
    ----------
    frame_id : str

    Returns
    -------
    Frame

    Raises
    ------
    KeyError
        For an id that is not a frame of the dataset (e.g. ``F021``, see ``frame_ids.py``).

    Examples
    --------
    >>> from grammar.structure import skeleton
    >>> skeleton(frame("F038").clause)
    'N [N [_ V] V _] V N'
    """
    return _BY_ID[frame_id]


@lru_cache(maxsize=None)
def frames_by_split(mixture: frozenset[Construction] = PAPER_MIXTURE) -> Mapping[str, tuple[Frame, ...]]:
    """The frames of every split of a mixture, splits in evaluation order, frames in id order.

    Parameters
    ----------
    mixture : frozenset[Construction]

    Returns
    -------
    Mapping[str, tuple[Frame, ...]]
        Keys are ``constructions.split_order(mixture)``.

    Examples
    --------
    >>> {split: len(fs) for split, fs in frames_by_split().items()}  # doctest: +NORMALIZE_WHITESPACE
    {'train': 86, 'subj1_obj1': 9, 'subj0_obj1': 3, 'subj1_obj0': 3, 'subj2_obj0': 6, 'intransitive_subj1': 3,
     'rc_rc_rc_matrix_subject': 132, 'rc_rc_rc_matrix_object': 120, 'rc_rc_rc_matrix_both': 144}
    """
    return MappingProxyType({
        split: tuple(f for f in FRAMES if split_of(f.clause, mixture) == split) for split in split_order(mixture)
    })


@lru_cache(maxsize=None)
def stream_buckets(mixture: frozenset[Construction] = PAPER_MIXTURE) -> Mapping[str, tuple[Frame, ...]]:
    """The training frames of every bucket of the training stream, buckets in ``constructions.stream_weights`` order.

    Parameters
    ----------
    mixture : frozenset[Construction]

    Returns
    -------
    Mapping[str, tuple[Frame, ...]]
        One bucket per trained transitive construction and one for the trained intransitive frames.

    Examples
    --------
    >>> {bucket: len(fs) for bucket, fs in stream_buckets().items()}
    {'subj0_obj0': 1, 'subj0_obj2': 6, 'subj1_obj2': 18, 'subj2_obj1': 18, 'subj2_obj2': 36, 'intransitive': 7}
    """
    train = frames_by_split(mixture)[TRAIN]
    return MappingProxyType({
        bucket: tuple(f for f in train if stream_bucket(f.clause) == bucket) for bucket in stream_weights(mixture)
    })


@lru_cache(maxsize=None)
def _frames_by_head_final_example() -> Mapping[str, tuple[str, ...]]:
    """Frame ids grouped by the head-final side of their bare example.

    Returns
    -------
    Mapping[str, tuple[str, ...]]
        Head-final bare example -> ids of the frames that have it, in id order.

    Examples
    --------
    >>> _frames_by_head_final_example()["the the bird bites which aardvark the cat admires"]
    ('F007', 'F008')
    """
    groups: dict[str, list[str]] = {}
    for f in FRAMES:
        groups.setdefault(f.bare_example[1], []).append(f.frame_id)
    return MappingProxyType({example: tuple(ids) for example, ids in groups.items()})


def head_final_twins(frame_id: str) -> tuple[str, ...]:
    """The other frames whose head-final side has the same word order as this frame's.

    Subject-gap and object-gap transitive relative clauses have the same head-final order
    (Table 4 rows 6 and 7, App. A), so frames that differ only in such gap types translate to
    the same head-final skeleton. The mapping from head-initial to head-final strings is still
    one to one.

    Parameters
    ----------
    frame_id : str

    Returns
    -------
    tuple[str, ...]
        Frame ids, in id order, without ``frame_id`` itself.

    Examples
    --------
    >>> head_final_twins("F007"), head_final_twins("F031"), head_final_twins("F002")
    (('F008',), ('F032', 'F033', 'F034'), ())
    """
    twins = _frames_by_head_final_example()[frame(frame_id).bare_example[1]]
    return tuple(other for other in twins if other != frame_id)
