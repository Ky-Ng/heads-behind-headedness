"""Constants of Experiment 2, the Anchor Token Head (Sec 5, Figs 7 and 8). Data only.

The head and its six anchor classes, the three hand-written sentences of Fig 7, the sentences and counts of the
three interventions on the head's output (one mean, six class means, the swap of two relativizers' values), the
sentence of Fig 8, and the paths.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from grammar.lexicalise import Lexicalisation, NounSlot, VerbSlot

# ---------------------------------------------------------------------------------------------------------------------
# The head and its anchor tokens (Sec 5, "Setup")
# ---------------------------------------------------------------------------------------------------------------------

LAYER: int = 1
"""Layer of the Anchor Token Head, counted from 0 (Sec 5: "the attention head at layer 1 head 0")."""

HEAD: int = 0
"""Head index of the Anchor Token Head within its layer, counted from 0."""

BOS_ANCHOR: str = "<bos>"
"""Anchor class of ``<bos>``, the anchor token of the matrix subject (Sec 5, "Setup")."""

MATRIX_VERB_ANCHOR: str = "matrix verb"
"""Anchor class of the matrix verb, the anchor token of itself and of the matrix object."""

SUBJECT_RELATIVIZER_1: str = "matrix subject relativizer 1"
"""Anchor class of the relativizer that opens the relative clause on the matrix subject."""

SUBJECT_RELATIVIZER_2: str = "matrix subject relativizer 2"
"""Anchor class of the relativizer that opens the relative clause nested inside the one on the matrix subject."""

OBJECT_RELATIVIZER_1: str = "matrix object relativizer 1"
"""Anchor class of the relativizer that opens the relative clause on the matrix object."""

OBJECT_RELATIVIZER_2: str = "matrix object relativizer 2"
"""Anchor class of the relativizer that opens the relative clause nested inside the one on the matrix object."""

ANCHOR_CLASSES: tuple[str, ...] = (BOS_ANCHOR, MATRIX_VERB_ANCHOR, SUBJECT_RELATIVIZER_1, SUBJECT_RELATIVIZER_2,
                                   OBJECT_RELATIVIZER_1, OBJECT_RELATIVIZER_2)
"""The six anchor tokens of Sec 5: "positions <bos>, matrix verb, matrix subject relativizer 1, matrix subject
relativizer 2, matrix object relativizer 1, matrix object relativizer 2", in that order. A frame of depth at
most 2 has no other anchor token. The class of a head-initial word is the class of its anchor token, which is
the side of the matrix clause it is on (subject, or verb and object) and the number of relative clauses around
it (0, 1 or 2)."""

# ---------------------------------------------------------------------------------------------------------------------
# Fig 7: the attention pattern on three hand-written sentences
# ---------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Fig7Panel:
    """One panel of Fig 7: a single hand-written sentence, not a mean over sampled sentences.

    The sentence is given as a frame of the grammar and a lexicalisation, the words, number and optional modifiers
    of every slot of the frame (``grammar.lexicalise``). ``grammar.linearise.realise`` turns the two into the
    head-initial sentence and its head-final translation.

    Parameters
    ----------
    name : str
        File name of the panel under ``results/``, without suffix.
    frame_id : str
        Frame of the sentence (``grammar.frames.frame``).
    lexicalisation : Lexicalisation
        The words of the sentence.
    panel_gap : float
        Space between the attention matrix and the panel of lines (``attentionvis.figure.draw_attention``).

    Examples
    --------
    >>> from grammar.frames import frame
    >>> from grammar.linearise import realise
    >>> " ".join(realise(frame(FIG7A.frame_id).clause, FIG7A.lexicalisation).head_initial)
    'the dog chases this cat'
    """

    name: str
    frame_id: str
    lexicalisation: Lexicalisation
    panel_gap: float


FIG7A: Fig7Panel = Fig7Panel(
    "fig7a_dog_this_cat", "F002",
    Lexicalisation({"S.subj": NounSlot("dog", "sg", "the", None), "S.obj": NounSlot("cat", "sg", "this", None)},
                   {"S": VerbSlot("chases", None, "S.subj")}),
    panel_gap=0.24)
"""Fig 7a, ``the dog chases this cat``: no relative clause. Frame F002 is the only frame of construction (0,0),
which is in the training mixture. With six tokens both panels are narrow and the label of the colour bar would run
into the right panel at the default gap of 0.12, so this panel is drawn with 0.24."""

FIG7B: Fig7Panel = Fig7Panel(
    "fig7b_cat_snake_fox", "F031",
    Lexicalisation({"S.subj": NounSlot("cat", "sg", None, None, "which"),
                    "S.subj.rc_sgap.obj": NounSlot("snake", "sg", None, None, "who"),
                    "S.subj.rc_sgap.obj.rc_sgap.obj": NounSlot("fox", "sg", None, None)},
                   {"S": VerbSlot("vanishes", None, "S.subj"),
                    "S.subj.rc_sgap": VerbSlot("drags", None, "S.subj"),
                    "S.subj.rc_sgap.obj.rc_sgap": VerbSlot("observes", None, "S.subj.rc_sgap.obj")}),
    panel_gap=0.12)
"""Fig 7b, ``cat which drags snake who observes fox vanishes``: two subject-gap relative clauses, the second on
the object of the first, without determiners. Frame F031 is intransitive with two relative clauses at the matrix
subject and is in the training mixture. Fig 8 uses the same sentence (``FIG8_SENTENCE``)."""

FIG7C: Fig7Panel = Fig7Panel(
    "fig7c_dog_birds_cat", "F038",
    Lexicalisation({"S.subj": NounSlot("dog", "sg", "the", None, "which"),
                    "S.subj.rc_ogap.subj": NounSlot("bird", "pl", None, None, "who"),
                    "S.obj": NounSlot("cat", "sg", "this", None)},
                   {"S": VerbSlot("chases", None, "S.subj"),
                    "S.subj.rc_ogap": VerbSlot("sees", None, "S.subj.rc_ogap.subj"),
                    "S.subj.rc_ogap.subj.rc_sgap": VerbSlot("flies", None, "S.subj.rc_ogap.subj")}),
    panel_gap=0.12)
"""Fig 7c, ``the dog which birds who fly see chases this cat``: the relative clause ``who fly`` is centre-embedded
in the object-gap relative clause ``which birds see``. Frame F038 belongs to construction (2,0), which is held out
from training. The matrix nouns have determiners; ``birds`` is a bare plural, so both verbs it controls
(``sees``, ``flies``) appear in their plural-subject forms ``see`` and ``fly``."""

FIG7_PANELS: tuple[Fig7Panel, ...] = (FIG7A, FIG7B, FIG7C)
"""The panels of Fig 7 in the order of the paper."""

# ---------------------------------------------------------------------------------------------------------------------
# Sentences of the three interventions
# ---------------------------------------------------------------------------------------------------------------------

SKELETONS: Mapping[str, tuple[float, float, float]] = MappingProxyType({
    "bare": (0.0, 0.0, 0.0),
    "det": (1.0, 0.0, 0.0),
    "adj": (0.0, 1.0, 0.0),
    "adv": (0.0, 0.0, 1.0),
    "full": (1.0, 1.0, 1.0),
})
"""Modification skeleton -> (determiner, adjective, adverb) rate of its sentences. Every rate is 0 or 1, so all
sentences of one frame and skeleton have the same layout. Every noun is singular. ``bare`` (nouns, verbs and
relativizers only) is the skeleton of the two replacement experiments; the swap experiment runs all five.
Not stated in the paper; the values of the research code."""

SEED_TEMPLATE: str = "anchor-head-function:{frame_id}:{skeleton}:0.0:0:{index}"
"""Seed string of ``random.Random`` for sentence ``index`` of a frame and skeleton. The two fixed fields are
the plural rate (0.0) and the seed (0) of the research code, kept so that the sentences are the ones the
reported numbers were computed on."""

MAX_DRAWS: int = 10_000
"""Draws allowed for one sentence before giving up (a sentence is redrawn while it repeats a noun, verb,
adjective or adverb, or equals an earlier sentence up to its relativizers). The value of the research code."""

# ---------------------------------------------------------------------------------------------------------------------
# Interventions 1 and 2: the head's output replaced by a mean (Sec 5, "necessity" and "shared across constructions")
# ---------------------------------------------------------------------------------------------------------------------

REPLACEMENT_SKELETON: str = "bare"
"""Skeleton of the donor and recipient sentences of both replacement experiments."""

N_RECIPIENTS: int = 64
"""Sentences ``0 .. 63`` of a frame are the recipients: the sentences whose head output is replaced.
24 held-out frames x 64 = 1,536 (Sec 5: "1,536 held out frames"); 86 trained frames x 64 = 5,504."""

N_DONORS: int = 32
"""Sentences ``64 .. 95`` of the same frame are its donors: the sentences the means are taken over.
A donor sentence is therefore never a recipient sentence."""

# ---------------------------------------------------------------------------------------------------------------------
# Intervention 3: swapping the values of two relativizers (Sec 5, Fig 8)
# ---------------------------------------------------------------------------------------------------------------------

SWAP_FRAMES: Mapping[str, tuple[str, str]] = MappingProxyType({
    "F031": (SUBJECT_RELATIVIZER_1, SUBJECT_RELATIVIZER_2),
    "F032": (SUBJECT_RELATIVIZER_1, SUBJECT_RELATIVIZER_2),
    "F033": (SUBJECT_RELATIVIZER_1, SUBJECT_RELATIVIZER_2),
    "F034": (SUBJECT_RELATIVIZER_1, SUBJECT_RELATIVIZER_2),
    "F039": (SUBJECT_RELATIVIZER_1, SUBJECT_RELATIVIZER_2),
    "F047": (OBJECT_RELATIVIZER_1, OBJECT_RELATIVIZER_2),
    "F049": (OBJECT_RELATIVIZER_1, OBJECT_RELATIVIZER_2),
    "F017": (SUBJECT_RELATIVIZER_1, OBJECT_RELATIVIZER_1),
    "F125": (SUBJECT_RELATIVIZER_1, OBJECT_RELATIVIZER_1),
})
"""Frame -> the two anchor classes whose values are swapped. These nine frames are all the swap was run on:
five with two relative clauses stacked on the matrix subject, two with two stacked on the matrix object, two
with one relative clause on each (F017 in construction (1,1), F125 in (2,2))."""

SWAP_SKELETONS: tuple[str, ...] = ("bare", "det", "adj", "adv", "full")
"""Skeletons of the swap experiment, in run order."""

SWAP_OFFSETS: tuple[int, ...] = (0, 1, 10, 37, 80)
"""Position offsets the swap is run at. The model was trained with random offsets (Sec 3.2); every other
experiment on the toy model runs at offset 0."""

N_SWAP_SENTENCES: int = 128
"""Sentences drawn per frame and skeleton; those the model translates correctly at every offset are swapped."""

SWAP_CONDITIONS: tuple[str, ...] = ("swap", "same class", "random")
"""What the readers of the two relativizers receive in place of each relativizer's value. ``swap``: the value
of the sentence's other relativizer. ``same class``: the value of the same relativizer in another sentence
(control). ``random``: the own value plus a random direction whose effect on the residual stream is as large
as the swap's (control)."""

RANDOM_SEED: int = 11
"""Seed of the ``torch.Generator`` of the ``random`` control, one generator per frame, drawn from in the order
of ``SWAP_SKELETONS`` and ``SWAP_OFFSETS``."""

FIG8_FRAME: str = "F031"
"""Frame of the example sentence of Fig 8 (and of Fig 7b)."""

FIG8_SENTENCE: tuple[str, ...] = ("cat", "which", "drags", "snake", "who", "observes", "fox", "vanishes")
"""The head-initial sentence of Fig 8. It is sentence 0 of ``FIG8_FRAME`` under the ``bare`` skeleton of the swap
experiment, and the sentence of Fig 7b (``FIG7B``)."""

# ---------------------------------------------------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------------------------------------------------

FOLDER: Path = Path(__file__).resolve().parent
"""This experiment's folder."""

RESULTS: Path = FOLDER / "results"
"""Tracked results: the three panels of Fig 7 (``fig7*.pdf``, ``fig7*.png``) with their values
(``fig7_attention.md``), one Markdown page and one CSV file for the attention to the anchor tokens over the 110
frames and for each intervention, and the example of Fig 8."""

ARTIFACTS: Path = FOLDER / "artifacts"
"""Bulky intermediates (gitignored): the donor bank ``donor_bank.npz`` written by ``run_donor_bank.py``."""

BANK_FILE: str = "donor_bank.npz"
"""File name of the donor bank under ``ARTIFACTS``."""
