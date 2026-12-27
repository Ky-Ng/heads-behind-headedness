"""Constants of Experiment 4: the Det / Adj minimal pairs on the matrix subject. Data only.

The question. In ``N [_ V N] V N`` the head-final side starts with the subject's determiner when there is one
(``every lion who grabs the elephant ...`` -> ``every the elephant grabs who lion ...``) and with the relative
clause's object determiner when the subject carries an adjective instead (``nice lion who grabs the elephant ...``
-> ``the elephant grabs who nice lion ...``). The first prediction position, ``<sep>``, must therefore point at
position 1 or at position 5. Where between the embedding and layer 3 is that decided, and at which positions?

Two readings. (A) ``<sep>`` reads the category of position 1 itself and assembles the pointer: only position 1
and ``<sep>`` carry the fact. (B) layers 0-1 write the fact into other head-initial positions (the noun, the
relativizer, the relative clause's determiner) and ``<sep>`` reads it from there: positions other than 1 and
``<sep>`` carry it too.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from grammar.datasets import EVAL_OFFSETS
from residualpatching.counterfactuals import DIRECTIONS, OBJECT_PATH, SUBJECT_PATH
from residualpatching.metrics import MIN_PAIRS

N_PAIRS: int = 32
"""Minimal pairs per frame and direction, as in Sec 4.1 of the paper."""

OFFSETS: tuple[int, ...] = EVAL_OFFSETS
"""Position offsets at which every grid is run: the paper's evaluation offsets 0, 50 and 99. Offset 0 is the main
figure; the others check that the routing does not depend on the absolute positions."""

MAIN_OFFSET: int = 0
"""Offset of the main figures and of the verdict."""

DIRECTIONS_RUN: tuple[str, ...] = DIRECTIONS
"""Both directions of a minimal pair: ``det_to_adj`` (original has the determiner) and ``adj_to_det``."""


@dataclass(frozen=True)
class Construction:
    """One skeleton of the generalisation set.

    Parameters
    ----------
    frame_id : str
        Frame of ``grammar.frames`` whose matrix subject carries a relative clause.
    skeleton : str
        Its clause tree in the skeleton notation, for the figure titles.
    note : str
        Why it is in the set.
    noun_path : str
        The DP the minimal pair is built around (``counterfactuals.NOUN_PATHS``): the matrix subject, or the matrix
        object for the (0,1) construction, where the pair is scored at the object's first head-final word.

    Examples
    --------
    >>> CONSTRUCTIONS[0]
    Construction(frame_id='F007', skeleton='N [_ V N] V N', note='primary: (1,0) held out, subject-gap transitive; target is the RC object determiner (position 5)', noun_path='S.subj')
    """

    frame_id: str
    skeleton: str
    note: str
    noun_path: str = SUBJECT_PATH


CONSTRUCTIONS: tuple[Construction, ...] = (
    Construction("F007", "N [_ V N] V N", "primary: (1,0) held out, subject-gap transitive; target is the RC object determiner (position 5)"),
    Construction("F006", "N [_ V] V N", "(1,0) held out, subject-gap intransitive; target is the RC verb (position 4), moved by layer 2"),
    Construction("F008", "N [N V _] V N", "(1,0) held out, object gap; target is the RC subject determiner (position 4)"),
    Construction("F061", "N [_ V N [_ V]] V N [_ V]", "(2,1) in the training mixture; same subject side as F007 plus nesting; target position 5"),
    Construction("F010", "N V N [_ V N]", "(0,1) held out; the pair differs at the matrix object's determiner (position 4) and is scored at the "
                 "object's first head-final word (word 2, query <sep> + 2, after the subject's translation); target is the RC object "
                 "determiner (position 8)", OBJECT_PATH),
)
"""The generalisation set, primary frame first. The F007 variant with an adverb in the relative clause is drawn with
another skeleton and is not a frame of its own; it is added by its runner."""

CARRIES: float = 0.5
"""A cell (site, position) carries the fact when its mean LogitDif over the kept pairs is at least this: the paper's
cutoff, applied to LogitDif as decided for this experiment (flip rate is reported as the secondary measure)."""

PARTIAL: float = 0.2
"""Cells at or above this and below :data:`CARRIES` are listed as partial, so that a distributed but weak signal is not
hidden by the cutoff."""

MIN_KEPT: int = MIN_PAIRS
"""A grid with fewer correctly translated pairs than this is not reported (``residualpatching.metrics.MIN_PAIRS``)."""

TITLE: str = 'Residual Stream Patching, {frame} {direction}, offset {offset}: Predict {which} Head-Final Word "{counterfactual}" (pos {target}) vs. "{original}" (pos {source})'
"""Title of a heat map: the frame, the direction and the offset, then pair 0's two gold tokens at the scored position
(``which`` is ``First`` at ``<sep>``, else the ordinal of the head-final word) with their head-initial positions."""

FOLDER: Path = Path(__file__).resolve().parent
"""This experiment's folder."""

RESULTS: Path = FOLDER / "results"
"""Outputs of the runners: heat maps as PNG and PDF, the values behind them, and LogitDif of every pair."""


def construction_name(frame_id: str, rc_adverb: bool = False, noun_path: str = SUBJECT_PATH) -> str:
    """The name a run is reported and its files are named under: the frame, with ``adv`` appended for the adverb
    variant and the DP's last path segment (``obj``) for a DP other than the subject.

    Examples
    --------
    >>> construction_name("F007"), construction_name("F007", rc_adverb=True), construction_name("F010", noun_path=OBJECT_PATH)
    ('F007', 'F007adv', 'F010obj')
    """
    return frame_id + ("" if noun_path == SUBJECT_PATH else noun_path.rsplit(".", 1)[-1]) + ("adv" if rc_adverb else "")
