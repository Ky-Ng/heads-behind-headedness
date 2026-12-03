"""How much the Anchor Token Head attends to the anchor tokens, over the 110 frames (Sec 5, "Setup").

Sec 5: "Each token attends to its corresponding anchor token." Fig 7 shows this on three hand-written sentences.
This module measures it on the frames of the interventions. For each of the 110 frames it runs the donor
sentences of the replacement experiments (sentences 64 to 95 of the ``bare`` skeleton that the model translates
correctly, ``bank.donors``) at position offset 0 and reads the attention pattern of layer 1 head 0
(``blocks.1.attn.hook_pattern``). For the head-initial words of each anchor class (``anchors.py`` assigns the
class by a rule on the clause tree) it records

- the mean attention to the anchor token of each of the six classes, the word's own among them, and
- at how many positions the most-attended token is the word's own anchor token.

The anchor tokens that are words (the matrix verb, the relativizers) are among the positions: their own anchor is
themselves.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from jaxtyping import Float

from experiments.exp2anchortokenhead.anchors import Position, anchor_positions
from experiments.exp2anchortokenhead.bank import donors
from experiments.exp2anchortokenhead.config import ANCHOR_CLASSES, HEAD, LAYER
from experiments.exp2anchortokenhead.stimuli import INTERVENTION_FRAMES
from grammar.linearise import HEAD_INITIAL
from residualpatching.headoutput import read_head

if TYPE_CHECKING:  # imported lazily elsewhere: importing transformer_lens takes several seconds
    from transformer_lens import TransformerBridge


@dataclass(frozen=True)
class ClassAttention:
    """The attention of the head-initial words of one anchor class in the sentences of one frame.

    Parameters
    ----------
    frame_id : str
    anchor_class : str
        The anchor class of the words (``config.ANCHOR_CLASSES``).
    n_positions : int
        Positions measured: sentences times the words of the class.
    n_most_attended : int
        Of those, the positions whose most-attended token is the word's own anchor token.
    to_anchor_tokens : tuple[float | None, ...]
        Aligned with ``config.ANCHOR_CLASSES``: the mean attention, over the positions, to the anchor token of
        each class; ``None`` for a class whose anchor token the frame does not have. A token that comes after a
        word gets no attention from it.

    Examples
    --------
    >>> measured = ClassAttention("F002", "matrix verb", 64, 64, (0.01, 0.95, None, None, None, None))
    >>> measured.to_anchor
    0.95
    """

    frame_id: str
    anchor_class: str
    n_positions: int
    n_most_attended: int
    to_anchor_tokens: tuple[float | None, ...]

    @property
    def to_anchor(self) -> float:
        """Mean attention of the words to their own anchor token.

        Returns
        -------
        float

        Examples
        --------
        >>> ClassAttention("F002", "<bos>", 32, 32, (0.9, 0.0, None, None, None, None)).to_anchor
        0.9
        """
        return self.to_anchor_tokens[ANCHOR_CLASSES.index(self.anchor_class)]


def attention_by_class(frame_id: str, pattern: Float[np.ndarray, "sentence query key"],
                       annotation: Sequence[Position]) -> list[ClassAttention]:
    """Summarise an attention pattern on sentences of one layout by the anchor class of the querying word.

    Parameters
    ----------
    frame_id : str
        Recorded in the result.
    pattern : Float[np.ndarray, "sentence query key"]
        The head's attention probabilities on full sequences (``headoutput.read_head``).
    annotation : Sequence[Position]
        ``anchors.annotate`` of the layout.

    Returns
    -------
    list[ClassAttention]
        One per anchor class that a head-initial word of the layout has, in the order of ``config.ANCHOR_CLASSES``.

    Examples
    --------
    ``N V N`` (F002) in one sentence: the subject attends to ``<bos>``; the verb attends to itself; the object
    attends 0.75 to the subject and 0.25 to the verb, so its most-attended token is not its anchor token.

    >>> from experiments.exp2anchortokenhead.stimuli import sample
    >>> pattern = np.zeros((1, 8, 8))
    >>> pattern[0, 1, 0], pattern[0, 2, 2], pattern[0, 3, 1], pattern[0, 3, 2] = 1.0, 1.0, 0.75, 0.25
    >>> for measured in attention_by_class("F002", pattern, sample("F002", 1).annotation):
    ...     print(measured)
    ClassAttention(frame_id='F002', anchor_class='<bos>', n_positions=1, n_most_attended=1, to_anchor_tokens=(1.0, 0.0, None, None, None, None))
    ClassAttention(frame_id='F002', anchor_class='matrix verb', n_positions=2, n_most_attended=1, to_anchor_tokens=(0.0, 0.625, None, None, None, None))
    """
    keys = anchor_positions(annotation)
    measured = []
    for anchor_class in ANCHOR_CLASSES:
        words = [p.index for p in annotation if p.side == HEAD_INITIAL and p.anchor_class == anchor_class]
        if not words:
            continue
        rows = pattern[:, words]  # [sentence, word, key]
        most_attended = int((rows.argmax(-1) == keys[anchor_class]).sum())
        to_tokens = tuple(float(rows[:, :, keys[c]].mean()) if c in keys else None for c in ANCHOR_CLASSES)
        measured.append(ClassAttention(frame_id, anchor_class, rows.shape[0] * rows.shape[1], most_attended, to_tokens))
    return measured


def measure_frames(bridge: TransformerBridge, frame_ids: Sequence[str] | None = None) -> list[ClassAttention]:
    """Measure the head's attention to the anchor tokens on the donor sentences of every frame.

    Parameters
    ----------
    bridge : TransformerBridge
        From ``residualpatching.model.load_bridge``.
    frame_ids : Sequence[str], optional
        Default: all 110 frames of ``stimuli.INTERVENTION_FRAMES``, which is what ``run_anchor_attention.py``
        measures. A subset is for the tests and the examples.

    Returns
    -------
    list[ClassAttention]
        Per frame, in the order given, one per anchor class of the frame.

    Examples
    --------
    F049 is ``N V N [N [_ V N] V _]``: the inner relative clause is centre-embedded in the one on the matrix
    object. Its three words attend most to the outer relativizer, not to their own.

    >>> from residualpatching.model import load_bridge
    >>> inner = measure_frames(load_bridge(), ["F049"])[-1]  # doctest: +SKIP
    >>> inner.anchor_class, inner.n_positions, inner.n_most_attended  # doctest: +SKIP
    ('matrix object relativizer 2', 96, 0)
    >>> [None if value is None else round(value, 2) for value in inner.to_anchor_tokens]  # doctest: +SKIP
    [0.0, 0.01, None, None, 0.91, 0.09]
    """
    measured: list[ClassAttention] = []
    for frame_id in ([f.frame_id for f in INTERVENTION_FRAMES] if frame_ids is None else frame_ids):
        sentences = donors(bridge, frame_id)
        pattern = read_head(bridge, sentences.ids, LAYER, HEAD).pattern.numpy()
        measured += attention_by_class(frame_id, pattern, sentences.annotation)
    return measured
