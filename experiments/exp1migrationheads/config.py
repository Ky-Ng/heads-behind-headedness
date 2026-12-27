"""Constants of Experiment 1, Discovering Migration Heads (Sec 4, Fig 4, Table 2, Fig 6). Data only."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from grammar.lexicalise import Lexicalisation, NounSlot, VerbSlot

# ---------------------------------------------------------------------------------------------------------------------
# Stimuli (Sec 4.1 "Setup")
#
# The model is not chosen here: every runner loads the checkpoint that ``residualpatching.model.checkpoint_dir`` finds,
# by default the paper's (seed 42, step 75,000). The head indices of Sec 4.2 (layer 2 head 1, layer 3 head 0) are
# those of that seed.
# ---------------------------------------------------------------------------------------------------------------------

N_PAIRS: int = 32
"""Original / counterfactual pairs per frame (Sec 4.1: "We repeat this process with 32 instances per frame")."""

FRAMES: tuple[str, ...] = ("F002", "F009", "F045", "F006", "F012", "F053", "F037", "F061", "F101", "F001", "F003", "F029")
"""The twelve frames pooled in Table 2 and in the depth-budget summary of Sec 4.1.

The shortest frame of each of the nine transitive constructions ``(s, o)`` of Sec 3.2, in the order (0,0), (0,1),
(0,2), (1,0), (1,1), (1,2), (2,0), (2,1), (2,2), then the shortest intransitive frame with 0, 1 and 2 nested relative
clauses at the subject. Seven are in the training mixture; F009, F006, F012, F037 and F003 are held out. The paper
does not list them. The order is the order in which the positions are pooled, which fixes the last bits of the
pooled means."""

FIG4_SKELETON: str = "det"
"""Skeleton (``residualpatching.counterfactuals.SKELETONS``) of the pairs of Fig 4: every noun singular with a
determiner, no adjective, no adverb."""

FIG6_SKELETON: str = "det"
"""Skeleton of the pairs of Fig 6: the one of Fig 4."""

FULL_SKELETON: str = "full"
"""Skeleton of the pairs of Table 2 and of the depth-budget summary: a determiner and an adjective on every noun,
an adverb on every verb, each noun plural with probability 0.5. It is what gives Table 2 its rows for adjectives
and adverbs and backs "adjectives, and adverbs migrate mostly by layer 2" (Sec 4.1)."""

# ---------------------------------------------------------------------------------------------------------------------
# Fig 4: residual-stream patching (Sec 4.1)
# ---------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Panel:
    """One panel of Fig 4: the heat map of one prediction position of one frame.

    Parameters
    ----------
    name : str
        File name of the panel under ``results/``, without suffix.
    frame_id : str
        Frame whose 32 pairs are patched.
    prediction_position : int
        Position in ``<bos> head-initial <sep> head-final`` whose next-token logits are scored; it predicts the
        token at ``prediction_position + 1``.
    predicted : str
        What that position predicts, as worded in the panel's title.
    quoted_layer : int
        Layer whose LogitDif at the prediction position the caption of the panel quotes.

    Examples
    --------
    >>> FIG4_PANELS[0]
    Panel(name='fig4a_determiner', frame_id='F002', prediction_position=8, predicted='Head-Final Determiner', quoted_layer=3)
    """

    name: str
    frame_id: str
    prediction_position: int
    predicted: str
    quoted_layer: int


FIG4_EXAMPLES: Mapping[str, tuple[Lexicalisation, Lexicalisation]] = MappingProxyType({
    # the dog chases this cat | every bird hugs those owls
    "F002": (
        Lexicalisation({"S.subj": NounSlot("dog", "sg", "the", None), "S.obj": NounSlot("cat", "sg", "this", None)},
                       {"S": VerbSlot("chases", None, "S.subj")}),
        Lexicalisation({"S.subj": NounSlot("bird", "sg", "every", None), "S.obj": NounSlot("owl", "pl", "those", None)},
                       {"S": VerbSlot("hugs", None, "S.subj")}),
    ),
    # the dog which jumps chases this cat | every bird who sleeps hugs those owls
    "F006": (
        Lexicalisation({"S.subj": NounSlot("dog", "sg", "the", None, "which"), "S.obj": NounSlot("cat", "sg", "this", None)},
                       {"S": VerbSlot("chases", None, "S.subj"), "S.subj.rc_sgap": VerbSlot("jumps", None, "S.subj")}),
        Lexicalisation({"S.subj": NounSlot("bird", "sg", "every", None, "who"), "S.obj": NounSlot("owl", "pl", "those", None)},
                       {"S": VerbSlot("hugs", None, "S.subj"), "S.subj.rc_sgap": VerbSlot("sleeps", None, "S.subj")}),
    ),
})
"""Frame -> the hand-written (original, counterfactual) sentence pair that labels the columns of its panels and
gives the words of their titles.

The F002 pair is the pair of the schematic, Fig 3. The pairs only illustrate the positions: every cell of Fig 4 is
a mean over the 32 sampled pairs of the frame, which have other words. The counterfactual's object is plural
(``those owls``); the sampled pairs are all singular, so ``those`` and ``owls`` occur in none of them."""

FIG4_PANELS: tuple[Panel, ...] = (
    Panel("fig4a_determiner", "F002", 8, "Head-Final Determiner", 3),
    Panel("fig4b_relativizer", "F006", 10, "Head-Final Relativizer", 2),
    Panel("fig4c_verb", "F002", 10, "Head-Final Matrix Verb", 2),
    Panel("fig4d_noun", "F002", 9, "Head-Final Noun", 2),
)
"""The four panels of Fig 4 in the paper's order.

4a: position 8 of F002 predicts the object's determiner (source position 4); the caption quotes layer 3.
4b: position 10 of F006 predicts the relativizer (source position 3); layer 2.
4c: position 10 of F002 predicts the matrix verb (source position 3); layer 2.
4d: position 9 of F002 predicts the object noun (source position 5); layer 2.
F002 is the frame of the trained construction (0,0); F006 is a frame of the held-out construction (1,0)."""

FIG4_TITLE: str = 'Residual Stream Patching: Predict {predicted} "{counterfactual}" vs. "{original}"'
"""Title of a panel: what is predicted, then the example's counterfactual word against its original word."""

# ---------------------------------------------------------------------------------------------------------------------
# Table 2: single-head patching by part of speech (Sec 4.2)
# ---------------------------------------------------------------------------------------------------------------------

MIGRATION_LAYERS: tuple[int, ...] = (2, 3)
"""Layers of the Migration Heads (Sec 4.1: "the second to last (layer 2) and last layer (layer 3)"), in the column
order of Table 2. Layers are counted from 0."""

TABLE2_ROWS: Mapping[str, str] = MappingProxyType({
    "relativizer": "Relativizer", "determiner": "Determiner", "noun": "Noun", "adjective": "Adjective", "verb": "Verb",
    "adverb": "Adverb",
})
"""Part of speech (``residualpatching.sites.PARTS_OF_SPEECH``) -> its row label, in the row order of Table 2."""

HEAD_SET_TITLES: Mapping[str, str] = MappingProxyType({"h0": "Head 0", "h1": "Head 1", "both": "Both"})
"""Head set (``residualpatching.heads.HEAD_SETS``) -> its column header in Table 2, in column order."""

BOLD_ABOVE: float = 0.5
"""A cell of Table 2 is bold when its mean LogitDif exceeds this (caption: "bold indicates LogitDif > 0.5")."""

# ---------------------------------------------------------------------------------------------------------------------
# Fig 6: single-head patching along one sentence (Sec 4.2)
# ---------------------------------------------------------------------------------------------------------------------

FIG6_FRAME: str = "F007"
"""Frame of Fig 6: a transitive relative clause at the subject, ``N [_ V N] V N``, construction (1,0), held out.
It has nine head-final words: three determiners, one relativizer, three nouns, two verbs."""

FIG6_PANELS: tuple[int, ...] = (3, 2)
"""Layers of the two panels of Fig 6, top to bottom."""

FIG6_TITLE: str = "Migration Head Ensemble Dynamics"
"""Title of Fig 6."""

FIG6_ORIGINAL: tuple[str, ...] = ("the", "dog", "who", "admires", "every", "bird", "chases", "this", "cat")
"""Head-initial example sentence of F007 shown above Fig 6 and, in head-final order, under its x axis."""

FIG6_COUNTERFACTUAL: tuple[str, ...] = ("this", "mouse", "which", "hugs", "the", "owl", "pursues", "every", "fox")
"""Head-initial counterfactual example under the x axis of Fig 6.

Like the examples of Fig 4 it only illustrates the positions; the plotted values are means over the 32 sampled
pairs. ``mouse`` and ``pursues`` are not words of the grammar (Table 3), so this is not a sentence the model can be
run on. It is kept because it is what the figure of the paper shows."""

WORD_CLASSES: Mapping[str, tuple[str, str]] = MappingProxyType({
    "determiner": ("Determiner", "#dbe9fb"), "relativizer": ("Relativizer", "#fde3c8"), "content": ("Content word", "#d9f0e3"),
})
"""Word class -> (legend name, background colour of its positions in Fig 6): blue, orange, green. Nouns, verbs,
adjectives and adverbs are content words (Sec 4.1)."""


@dataclass(frozen=True)
class Line:
    """How the LogitDif of one head set is drawn in Fig 6.

    Parameters
    ----------
    label : str
        Name in the legend.
    style : str
        Line style (matplotlib): ``"-"`` solid, ``":"`` dotted.
    marker : str or None
        Marker at each position: ``"o"`` circle, ``"s"`` square, ``None`` for no marker.
    width : float
        Line width in points.
    marker_face : str
        Fill colour of the marker.

    Examples
    --------
    >>> LINES["h1"]
    Line(label='Head 1', style=':', marker='s', width=1.4, marker_face='white')
    """

    label: str
    style: str
    marker: str | None
    width: float
    marker_face: str


LINES: Mapping[str, Line] = MappingProxyType({
    "both": Line("Both heads", "-", None, 2.0, "white"),
    "h0": Line("Head 0", ":", "o", 1.4, "black"),
    "h1": Line("Head 1", ":", "s", 1.4, "white"),
})
"""Head set -> its line in Fig 6, in drawing and legend order: both heads solid, head 0 dotted with filled circles,
head 1 dotted with white squares (the caption's "dotted line with solid circle" and "dotted line with white
square"). All lines are black."""

LINE_SHIFT: float = 0.08
"""Horizontal distance between the three lines of Fig 6 at one position, so that their error bars do not overlap:
the lines of ``LINES`` are drawn at ``-LINE_SHIFT``, 0 and ``+LINE_SHIFT``."""

FIG6_SIZE: tuple[float, float] = (6.5, 5.5)
"""Width and height of Fig 6 in inches."""

FIG6_Y_LIMITS: tuple[float, float] = (-0.15, 1.12)
"""Range of the LogitDif axis of both panels of Fig 6."""

FIG6_Y_TICKS: tuple[float, ...] = (0.0, 0.5, 1.0)
"""Ticks of the LogitDif axis of Fig 6."""

FIG6_FONT_SIZES: Mapping[str, int] = MappingProxyType({
    "title": 10, "subtitle": 8, "legend": 7, "x_ticks": 7, "y_ticks": 8, "axis_label": 10, "row_names": 7, "layer": 8,
})
"""Text element of Fig 6 -> font size in points; the sizes of the heat maps of Fig 4 (10 pt title and axis labels,
8 pt y ticks, 7 pt x ticks), all in regular weight and black."""

# ---------------------------------------------------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------------------------------------------------

FOLDER: Path = Path(__file__).resolve().parent
"""This experiment's folder."""

RESULTS: Path = FOLDER / "results"
"""Tracked outputs of the four runners: figures as PDF and PNG, tables, and the numbers behind them."""

# ---------------------------------------------------------------------------------------------------------------------
# Seed robustness of Fig 4: the same residual-stream patching on other seeds and on checkpoints along training
# ---------------------------------------------------------------------------------------------------------------------

ROBUSTNESS_STEPS: tuple[int, ...] = tuple(range(5_000, 75_001, 5_000))
"""Optimiser steps of the checkpoints a training run saves (``training.config.CHECKPOINT_EVERY``, up to
``TOTAL_STEPS``): the points along training at which the seed-robustness analysis patches each seed."""

ROBUSTNESS_HUB_SEEDS: tuple[int, ...] = (42, 43, 44, 45, 46)
"""Seeds of the paper's sweep whose runs are on the Hugging Face Hub (``residualpatching.model.hub_checkpoint``); the
default seeds of ``run_seed_robustness.py``. Seed 42 at step 75,000 is the paper's model."""

ROBUSTNESS_OUT: Path = FOLDER.parents[1] / "artifacts" / "seed_robustness"
"""Default output folder of the seed-robustness analysis, under the repository's untracked ``artifacts/``."""
