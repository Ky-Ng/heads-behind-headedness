"""Constructions (s, o), training mixtures, the train / held-out split rule and the training-stream weights (paper Sec 3.2).

A transitive sentence is the **construction** ``(s, o)``: the relative-clause nesting degree at
the matrix subject and at the matrix object. Degree 0 is a noun without a relative clause, 1 a
noun with one relative clause, 2 a noun whose relative clause contains a noun with another
relative clause. An intransitive sentence has only a subject and is written ``(s, None)``.
With degrees 0 to 2 there are nine transitive and three intransitive constructions.

Sec 3.2 words the pair as "s is the number of relative clauses attached to the subject and o is
the number of relative clauses attached to object". In the code a noun carries at most one
relative clause, and s and o count how deep relative clauses are nested at the noun, as in the
caption of Table 5 ("relative clauses nested at").

A **training mixture** is the set of transitive constructions a model is trained on. The data
are partitioned by construction: every frame of a trained construction is a training frame,
every frame of another construction is held out and evaluated as its own split. The intransitive
constructions are split the same way for every mixture (degrees 0 and 2 trained, degree 1 held
out). Frames with three nested relative clauses are never trained; they form three evaluation
splits for the "structure generalization" test of Sec 3.2.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import TypeAlias

from grammar.structure import V_DP, Clause, Noun

Construction: TypeAlias = tuple[int, int | None]
"""The pair ``(s, o)`` of Sec 3.2: nesting degree at the matrix subject and the matrix object; ``o`` is ``None``
for an intransitive sentence."""

DEGREES: tuple[int, ...] = (0, 1, 2)
"""Nesting degrees of the dataset proper (Sec 3.2: "up to two relative clauses")."""
TRANSITIVE_CONSTRUCTIONS: tuple[Construction, ...] = tuple((s, o) for s in DEGREES for o in DEGREES)
"""The nine transitive constructions (0,0) ... (2,2) of Sec 3.2, subject-major."""
INTRANSITIVE_CONSTRUCTIONS: tuple[Construction, ...] = tuple((s, None) for s in DEGREES)
"""The three intransitive constructions of Sec 3.2: no relative clause, one, two."""

PAPER_MIXTURE: frozenset[Construction] = frozenset({(0, 0), (0, 2), (1, 2), (2, 1), (2, 2)})
"""The training mixture of the analysed models (Sec 3.2 "Training Results"). Held out: (0,1), (1,0), (1,1), (2,0)."""

SWEEP_MIXTURES: Mapping[str, frozenset[Construction]] = MappingProxyType({
    "00_22": frozenset({(0, 0), (2, 2)}),
    "00_11_22": frozenset({(0, 0), (1, 1), (2, 2)}),
    "00_02_12_22": frozenset({(0, 0), (0, 2), (1, 2), (2, 2)}),
    "00_02_12_21_22": PAPER_MIXTURE,
    "00_02_12_20_21_22": frozenset({(0, 0), (0, 2), (1, 2), (2, 0), (2, 1), (2, 2)}),
})
"""The five training mixtures of the sweep behind Sec 3.2 "Training Results" ("sweeping across variations of
training data"), keyed by :func:`mixture_name`. The fourth is :data:`PAPER_MIXTURE`, the mixture Sec 3.2 reports
for the analysed models; the fifth adds (2,0) to it. The paper does not list the other four; they are the
mixtures the research code trained with this lexicon. Results per mixture belong to the training package."""

INTRANSITIVE_TRAINED: frozenset[int] = frozenset({0, 2})
"""Subject degrees of the intransitive constructions that are trained, in every mixture; degree 1 is held out.
Not stated in the paper, which names transitive constructions only; the value of the research code."""
INTRANSITIVE_WEIGHT: float = 0.10
"""Share of the training stream given to intransitive sentences; the trained transitive constructions share the
rest equally. Not stated in the paper, which gives the mixture as a set without weights; the value of the
research code."""

TRAIN: str = "train"
"""Split name of the training frames."""
INTRANSITIVE_BUCKET: str = "intransitive"
"""Name of the one stream bucket that holds every trained intransitive frame."""
DEPTH3_SPLITS: tuple[str, ...] = ("rc_rc_rc_matrix_subject", "rc_rc_rc_matrix_object", "rc_rc_rc_matrix_both")
"""Evaluation splits of the frames with three nested relative clauses, by where the three-deep nesting sits:
on the matrix subject, on the matrix object, or on both. The paper has no names for them (Sec 3.2 mentions deeper
nesting once, as "(3,2)"); these are the split and file names of the research code, which the evaluation files
and the stored results use."""
HELD_OUT_ORDER: tuple[Construction, ...] = ((1, 1), (0, 1), (1, 0), (0, 0), (0, 2), (1, 2), (2, 0), (2, 1), (2, 2))
"""Order in which held-out transitive constructions are listed: the three with at most one relative clause per
noun first, then the rest subject-major. Not from the paper: this is the order of the evaluation files of the
research code, kept so that evaluation subsets, and the indices of evaluation examples, line up with the stored
results."""


def nesting_degree(noun: Noun | None) -> int:
    """Relative-clause nesting degree at a noun.

    Parameters
    ----------
    noun : Noun or None
        ``None`` (a gap) counts as 0.

    Returns
    -------
    int
        0 without a relative clause; otherwise 1 plus the degree of the noun inside the relative clause.

    Examples
    --------
    >>> from grammar.structure import parse_skeleton
    >>> tree = parse_skeleton("N [_ V N [N V _]] V N [_ V]")
    >>> nesting_degree(tree.subj), nesting_degree(tree.obj), nesting_degree(Noun())
    (2, 1, 0)
    """
    if noun is None or noun.rc is None:
        return 0
    return 1 + max(nesting_degree(noun.rc.subj), nesting_degree(noun.rc.obj))


def construction_of(clause: Clause) -> Construction:
    """The construction ``(s, o)`` of a sentence.

    Parameters
    ----------
    clause : Clause
        The matrix clause.

    Returns
    -------
    Construction
        ``o`` is ``None`` for an intransitive matrix clause.

    Examples
    --------
    >>> from grammar.structure import parse_skeleton
    >>> construction_of(parse_skeleton("N [_ V N] V N")), construction_of(parse_skeleton("N [_ V N [_ V]] V"))
    ((1, 0), (2, None))
    """
    return (nesting_degree(clause.subj), nesting_degree(clause.obj) if clause.vclass == V_DP else None)


def construction_label(construction: Construction) -> str:
    """A construction as written in the paper: ``(1,0)``, or ``intransitive (1)``.

    Parameters
    ----------
    construction : Construction

    Returns
    -------
    str

    Examples
    --------
    >>> construction_label((0, 2)), construction_label((2, None))
    ('(0,2)', 'intransitive (2)')
    """
    s, o = construction
    return f"intransitive ({s})" if o is None else f"({s},{o})"


def split_name(construction: Construction) -> str:
    """Name of the split (and stream bucket, and evaluation files) of one construction.

    Parameters
    ----------
    construction : Construction

    Returns
    -------
    str

    Examples
    --------
    >>> split_name((1, 0)), split_name((1, None))
    ('subj1_obj0', 'intransitive_subj1')
    """
    s, o = construction
    return f"intransitive_subj{s}" if o is None else f"subj{s}_obj{o}"


def mixture_name(mixture: frozenset[Construction]) -> str:
    """Short name of a training mixture: its constructions as digit pairs, sorted.

    Parameters
    ----------
    mixture : frozenset[Construction]
        Transitive constructions.

    Returns
    -------
    str

    Examples
    --------
    >>> mixture_name(PAPER_MIXTURE)
    '00_02_12_21_22'
    """
    return "_".join(f"{s}{o}" for s, o in sorted(mixture))


def split_of(clause: Clause, mixture: frozenset[Construction] = PAPER_MIXTURE) -> str:
    """The split of a frame under a training mixture.

    Parameters
    ----------
    clause : Clause
        The matrix clause of the frame.
    mixture : frozenset[Construction]
        The trained transitive constructions.

    Returns
    -------
    str
        :data:`TRAIN`; or :func:`split_name` of the construction for a held-out frame; or one of
        :data:`DEPTH3_SPLITS` for a frame with three nested relative clauses.

    Examples
    --------
    >>> from grammar.structure import parse_skeleton
    >>> [split_of(parse_skeleton(s)) for s in ("N V N", "N [_ V] V N", "N [_ V] V", "N [_ V N [_ V]] V")]
    ['train', 'subj1_obj0', 'intransitive_subj1', 'train']
    >>> split_of(parse_skeleton("N [_ V N [_ V N [_ V]]] V N [_ V]"))
    'rc_rc_rc_matrix_subject'
    >>> split_of(parse_skeleton("N [_ V] V N [_ V]"), SWEEP_MIXTURES["00_11_22"])
    'train'
    """
    s, o = construction = construction_of(clause)
    if clause.depth() >= 3:
        subject, object_, both = DEPTH3_SPLITS
        return both if s == 3 and o == 3 else subject if s == 3 else object_
    if o is None:
        return TRAIN if s in INTRANSITIVE_TRAINED else split_name(construction)
    return TRAIN if construction in mixture else split_name(construction)


def stream_bucket(clause: Clause) -> str:
    """The training-stream bucket of a trained frame: its construction, or the shared intransitive bucket.

    Parameters
    ----------
    clause : Clause
        The matrix clause of a training frame.

    Returns
    -------
    str

    Examples
    --------
    >>> from grammar.structure import parse_skeleton
    >>> stream_bucket(parse_skeleton("N V N")), stream_bucket(parse_skeleton("N V"))
    ('subj0_obj0', 'intransitive')
    """
    construction = construction_of(clause)
    return INTRANSITIVE_BUCKET if construction[1] is None else split_name(construction)


def stream_weights(mixture: frozenset[Construction] = PAPER_MIXTURE) -> dict[str, float]:
    """Sampling weight of every bucket of the training stream.

    One bucket per trained transitive construction, all with equal weight, so that every trained
    construction gets the same share of the stream whatever its number of frames; plus the
    intransitive bucket at :data:`INTRANSITIVE_WEIGHT`.

    Parameters
    ----------
    mixture : frozenset[Construction]

    Returns
    -------
    dict[str, float]
        Bucket name -> weight, the transitive constructions sorted, the intransitive bucket last.
        The order is part of the stream definition (``random.Random.choices`` reads it).

    Examples
    --------
    >>> stream_weights()  # doctest: +NORMALIZE_WHITESPACE
    {'subj0_obj0': 0.18, 'subj0_obj2': 0.18, 'subj1_obj2': 0.18, 'subj2_obj1': 0.18, 'subj2_obj2': 0.18,
     'intransitive': 0.1}
    >>> stream_weights(SWEEP_MIXTURES["00_22"])
    {'subj0_obj0': 0.45, 'subj2_obj2': 0.45, 'intransitive': 0.1}
    """
    weight = (1.0 - INTRANSITIVE_WEIGHT) / len(mixture)
    weights = {split_name(construction): round(weight, 10) for construction in sorted(mixture)}
    weights[INTRANSITIVE_BUCKET] = INTRANSITIVE_WEIGHT
    return weights


def split_order(mixture: frozenset[Construction] = PAPER_MIXTURE) -> tuple[str, ...]:
    """Every split of a mixture, in the order of the evaluation: train, held-out constructions, depth 3.

    Parameters
    ----------
    mixture : frozenset[Construction]

    Returns
    -------
    tuple[str, ...]
        :data:`TRAIN`, the held-out transitive constructions in :data:`HELD_OUT_ORDER`, the held-out
        intransitive construction, then :data:`DEPTH3_SPLITS`.

    Examples
    --------
    >>> split_order()  # doctest: +NORMALIZE_WHITESPACE
    ('train', 'subj1_obj1', 'subj0_obj1', 'subj1_obj0', 'subj2_obj0', 'intransitive_subj1',
     'rc_rc_rc_matrix_subject', 'rc_rc_rc_matrix_object', 'rc_rc_rc_matrix_both')
    """
    held_out = [split_name(c) for c in HELD_OUT_ORDER if c not in mixture]
    held_out += [split_name(c) for c in INTRANSITIVE_CONSTRUCTIONS if c[0] not in INTRANSITIVE_TRAINED]
    return (TRAIN, *held_out, *DEPTH3_SPLITS)
