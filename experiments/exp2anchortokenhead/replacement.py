"""Replacing the Anchor Token Head's output by a mean (Sec 5: the "necessity" and the "shared across constructions" experiments).

Sec 5: "To test for necessity, we replace the value vector of each anchor token with the average of all value
vector of anchor tokens (<bos>, relativizers, and matrix verb). [...] Secondly, we test whether the value vector
from each anchor token is shared across constructions. Specifically, we approximate all 6 anchor tokens value
vectors [...] by their average across 110 randomly selected frames. We then replace each anchor tokens value
vector on 1,536 held out frames to see if translation behavior remains."

What the code replaces is the head's **output** ``z`` (``blocks.1.attn.hook_z`` of head 0) at **every
head-initial word position** of a recipient sentence, anchor tokens and other words alike. A word's output is the
attention-weighted sum of the value vectors of the tokens it attends to, so it is close to its anchor token's
value vector where the word attends mostly to its anchor token. ``results/anchor_attention.md`` gives the
measured attention per anchor class; it is not mostly on the anchor token for the inner relative clause of a
centre-embedded stack on the matrix object. The value vectors themselves are not overwritten.

- Intervention 1, :func:`one_mean`: every position receives the same vector, the mean output over the whole
  donor bank.
- Intervention 2, :func:`class_mean`: a position receives the mean output of its anchor class (six vectors), taken
  over the donor sentences of the 109 other frames.

Recipients (:func:`recipients`) are sentences 0 to 63 of a frame, ``bare`` skeleton, that the model translates
correctly; the donors are other sentences (``bank.py``). The score (:func:`exact_match`) is whole-sentence exact
match of the head-final side: with the replacement in place, every head-final word must be the model's top
prediction. Attention patterns, values, layer 1 head 1, and the head's output at ``<bos>``, ``<sep>`` and the
head-final positions are untouched.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
from jaxtyping import Bool, Float

from experiments.exp2anchortokenhead.bank import DonorBank, anchor_class_index, class_means, mean_output
from experiments.exp2anchortokenhead.config import HEAD, LAYER, N_RECIPIENTS, REPLACEMENT_SKELETON
from experiments.exp2anchortokenhead.stimuli import INTERVENTION_FRAMES, Sentences, sample
from grammar.constructions import construction_label
from residualpatching.headoutput import run_with_head_output, teacher_forced_correct, translated_correctly

if TYPE_CHECKING:  # imported lazily elsewhere: importing transformer_lens takes several seconds
    from transformer_lens import TransformerBridge

Replacement = Callable[[DonorBank, Sentences], Float[np.ndarray, "word d_head"]]
"""A replacement: donor bank and recipient sentences -> the vector written at each head-initial word position
(the same for every sentence of the layout)."""


def one_mean(bank: DonorBank, sentences: Sentences) -> Float[np.ndarray, "word d_head"]:
    """Intervention 1: the mean output over the whole donor bank, at every head-initial word position.

    Parameters
    ----------
    bank : DonorBank
    sentences : Sentences
        The recipients.

    Returns
    -------
    Float[np.ndarray, "word d_head"]
        The same row, ``bank.mean_output(bank)``, for every word.

    Examples
    --------
    >>> bank = DonorBank(np.array([0, 1]), np.array([0, 1]), np.array([[1., 0.], [3., 2.]], np.float32), ("F001", "F002"), (1, 1))
    >>> one_mean(bank, sample("F002", 2)).tolist()
    [[2.0, 1.0], [2.0, 1.0], [2.0, 1.0]]
    """
    return np.tile(mean_output(bank), (len(sentences.head_initial), 1))


def class_mean(bank: DonorBank, sentences: Sentences) -> Float[np.ndarray, "word d_head"]:
    """Intervention 2: at every head-initial word position, the mean output of the word's anchor class over the other frames.

    Parameters
    ----------
    bank : DonorBank
    sentences : Sentences
        The recipients; the rows of their own frame are left out of the means.

    Returns
    -------
    Float[np.ndarray, "word d_head"]

    Raises
    ------
    ValueError
        When the bank has no row of a needed class outside the recipients' frame.

    Examples
    --------
    F002 is ``N V N``: the subject has anchor class ``<bos>``, the verb and the object ``matrix verb``.

    >>> bank = DonorBank(np.array([0, 0, 1]), np.array([0, 1, 1]), np.array([[1., 0.], [3., 2.], [9., 9.]], np.float32), ("F001", "F002"), (1, 1))
    >>> class_mean(bank, sample("F002", 2)).tolist()   # F002 is frame 1: its own row [9, 9] is not used
    [[1.0, 0.0], [3.0, 2.0], [3.0, 2.0]]
    """
    frame_index = [f.frame_id for f in INTERVENTION_FRAMES].index(sentences.frame_id)
    vectors = class_means(bank, frame_index)[anchor_class_index(sentences)]
    if np.isnan(vectors).any():
        raise ValueError(f"the donor bank has no row of an anchor class of {sentences.frame_id} in another frame")
    return vectors


def recipients(bridge: TransformerBridge, frame_id: str) -> tuple[Sentences, int]:
    """The recipient sentences of a frame: sentences 0 to 63 of the ``bare`` skeleton that the model translates correctly.

    Parameters
    ----------
    bridge : TransformerBridge
    frame_id : str

    Returns
    -------
    tuple[Sentences, int]
        The kept sentences and the number drawn (``config.N_RECIPIENTS``). Correctness is tested by greedy
        decoding without any intervention: the unpatched control.

    Examples
    --------
    >>> from residualpatching.model import load_bridge
    >>> kept, drawn = recipients(load_bridge(), "F031")  # doctest: +SKIP
    >>> len(kept), drawn  # doctest: +SKIP
    (64, 64)
    """
    first = sample(frame_id, N_RECIPIENTS, REPLACEMENT_SKELETON)
    return first.keep(translated_correctly(bridge, first.ids)), N_RECIPIENTS


@torch.no_grad()
def exact_match(bridge: TransformerBridge, sentences: Sentences, vectors: Float[np.ndarray, "word d_head"]) -> Bool[np.ndarray, " sentence"]:
    """Which sentences are still translated exactly with the head's output replaced at every head-initial word position.

    Parameters
    ----------
    bridge : TransformerBridge
    sentences : Sentences
    vectors : Float[np.ndarray, "word d_head"]
        ``vectors[j]`` is written at ``sentences.head_initial[j]`` in every sentence.

    Returns
    -------
    Bool[np.ndarray, " sentence"]
        One forward pass of the full sequences with the replacement in place
        (``headoutput.teacher_forced_correct``): the same verdict as greedy decoding with the replacement at
        every step.

    Examples
    --------
    With the one mean of a two-frame bank, F002 (``N V N``) survives and F049 (two relative clauses on the object) does not:

    >>> from experiments.exp2anchortokenhead.bank import build_bank
    >>> from residualpatching.model import load_bridge
    >>> bridge = load_bridge()  # doctest: +SKIP
    >>> bank = build_bank(bridge, ["F002", "F049"])  # doctest: +SKIP
    >>> [int(exact_match(bridge, s, one_mean(bank, s)).sum()) for s in (sample("F002", 8), sample("F049", 8))]  # doctest: +SKIP
    [8, 0]
    """
    output = torch.from_numpy(vectors)[None].expand(len(sentences), -1, -1)
    logits = run_with_head_output(bridge, sentences.ids, LAYER, HEAD, sentences.head_initial, output)
    return teacher_forced_correct(logits, sentences.ids)


@dataclass(frozen=True)
class FrameCount:
    """The outcome of a replacement on one frame.

    Parameters
    ----------
    frame_id : str
    construction : str
        ``"(2,1)"`` or ``"intransitive (2)"`` (``grammar.constructions.construction_label``).
    trained : bool
        Whether the frame's construction is in the training mixture of Sec 3.2.
    n_drawn : int
        Sentences drawn (64).
    n_recipients : int
        Of those, the sentences the model translates correctly without intervention: the recipients.
    n_correct : int
        Of the recipients, the sentences translated exactly under the replacement.

    Examples
    --------
    >>> FrameCount("F002", "(0,0)", True, 64, 64, 64).n_correct
    64
    """

    frame_id: str
    construction: str
    trained: bool
    n_drawn: int
    n_recipients: int
    n_correct: int


def replace_in_frames(bridge: TransformerBridge, bank: DonorBank, replacement: Replacement,
                      frame_ids: Sequence[str] | None = None) -> list[FrameCount]:
    """Run one replacement on the recipients of every frame.

    Parameters
    ----------
    bridge : TransformerBridge
    bank : DonorBank
    replacement : Replacement
        :func:`one_mean` or :func:`class_mean`.
    frame_ids : Sequence[str], optional
        Default: all 110 frames of ``stimuli.INTERVENTION_FRAMES``, which is what the two runners use. A subset
        is for the tests and the examples.

    Returns
    -------
    list[FrameCount]
        One per frame, in the order given.

    Examples
    --------
    >>> from experiments.exp2anchortokenhead.bank import build_bank
    >>> from residualpatching.model import load_bridge
    >>> bridge = load_bridge()  # doctest: +SKIP
    >>> bank = build_bank(bridge, ["F002", "F049"])  # doctest: +SKIP
    >>> replace_in_frames(bridge, bank, one_mean, ["F049"])  # doctest: +SKIP
    [FrameCount(frame_id='F049', construction='(0,2)', trained=True, n_drawn=64, n_recipients=64, n_correct=0)]
    """
    by_id = {f.frame_id: f for f in INTERVENTION_FRAMES}
    counts = []
    for frame_id in (list(by_id) if frame_ids is None else frame_ids):
        sentences, drawn = recipients(bridge, frame_id)
        correct = exact_match(bridge, sentences, replacement(bank, sentences))
        frame = by_id[frame_id]
        counts.append(FrameCount(frame_id, construction_label(frame.construction), frame.trained, drawn, len(sentences), int(correct.sum())))
    return counts
