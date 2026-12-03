"""Swapping the values of two relativizers through the Anchor Token Head (Sec 5, the third intervention; Fig 8).

Sec 5: "Lastly, to test if the value vector encodes a constituent-like 'tag,' we swap the value vector between
relativizer anchor tokens to see if the intervened output behaves as if the relative clauses are attached in
the opposite order."

**The write.** Let ``A`` be the head's attention pattern, ``v`` its value vectors and ``z`` its output on a
sentence. Giving the *readers* of a key position ``k`` the value ``v_new`` in place of ``v[k]`` changes their
output to

    z'[q] = z[q] + A[q, k] (v_new - v[k])        for every reader q of k

(:func:`written_output`). For the swap of two relativizers at ``k_a`` and ``k_b``, ``v_new`` at ``k_a`` is
``v[k_b]`` of the same sentence and the reverse. The readers of a relativizer (:func:`readers`) are all
head-initial words after it except the two relativizers themselves, so each word receives the swap in
proportion to its own measured attention to the relativizer. ``z'`` is written to ``blocks.1.attn.hook_z`` at
the reader positions; the value vectors themselves, the attention pattern, the two relativizers' own outputs,
``<bos>``, ``<sep>``, every head-final position and layer 1 head 1 are untouched. The translation is decoded
greedily with the write in place at every step.

**The traded target.** If the head's values tag each word with its clause, the model should translate as if
the contents of the two clauses were exchanged. :func:`traded_target` is the original's head-final side with
the words whose anchor token is the first relativizer traded against the words whose anchor token is the second,
part of speech by part of speech in head-initial order. The relativizers are not among those words: they stay
where they are. For ``cat which drags snake who observes fox vanishes`` (Fig 8) the original translation is
``fox observes who snake drags which cat vanishes`` and the traded target
``snake drags who fox observes which cat vanishes``. A **complete trade** is an output equal to the traded target.

**Controls.** ``same class``: each relativizer's readers receive the value of the *same* relativizer from
another sentence that has the same two relativizer words. ``random``: they receive the own value plus a
Gaussian direction scaled so that its effect on the residual stream is as large as the swap's
(:func:`matched_random`).

:func:`swap_frame` runs the three conditions on one frame for every skeleton and position offset of
``config``; ``config.SWAP_FRAMES`` lists the nine frames this was run on.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
from jaxtyping import Float, Int
from torch import Tensor

from experiments.exp2anchortokenhead.anchors import Position, anchor_positions
from experiments.exp2anchortokenhead.config import (
    HEAD, LAYER, N_SWAP_SENTENCES, RANDOM_SEED, SWAP_CONDITIONS, SWAP_FRAMES, SWAP_OFFSETS, SWAP_SKELETONS,
)
from experiments.exp2anchortokenhead.stimuli import Sentences, sample_alternating
from grammar.linearise import HEAD_FINAL, HEAD_INITIAL
from residualpatching.headoutput import HeadActivations, read_head, translate_with_head_output, translated_correctly, written

if TYPE_CHECKING:  # imported lazily elsewhere: importing transformer_lens takes several seconds
    from transformer_lens import TransformerBridge


# ---------------------------------------------------------------------------------------------------------------------
# The write
# ---------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Write:
    """One value write: the readers receive a new value at ``key`` in place of the sentence's own.

    Parameters
    ----------
    key : int
        Sequence position of the key (an anchor token) whose value is replaced for the readers.
    readers : tuple[int, ...]
        Head-initial query positions that read the new value, each weighted by its own attention to ``key``.

    Examples
    --------
    >>> Write(2, (3, 4)).readers
    (3, 4)
    """

    key: int
    readers: tuple[int, ...]


def written_output(head: HeadActivations, writes: Sequence[Write],
                   values: Float[Tensor, "sentence write d_head"]) -> tuple[tuple[int, ...], Float[Tensor, "sentence query d_head"]]:
    """The head's output after the writes: ``z[q] + sum_w A[q, k_w] (values[w] - v[k_w])`` for each reader ``q`` of ``w``.

    Parameters
    ----------
    head : HeadActivations
        Unpatched pattern, values and output of the head on the sentences (``headoutput.read_head``).
    writes : Sequence[Write]
        A query may read several writes; its output then changes by the sum.
    values : Float[Tensor, "sentence write d_head"]
        ``values[b, j]`` is the new value of ``writes[j]`` in sentence ``b``.

    Returns
    -------
    tuple[tuple[int, ...], Float[Tensor, "sentence query d_head"]]
        The sorted reader positions and their new output, as ``headoutput.run_with_head_output`` takes them.

    Raises
    ------
    ValueError
        When a reader precedes its key (it cannot attend to it), or ``values`` has another shape.

    Examples
    --------
    One sentence of four positions; position 3 attends to key 2 with weight 0.5, the value there goes from 1 to 3:

    >>> pattern = torch.zeros(1, 4, 4); pattern[0, 3, 2] = 0.5
    >>> head = HeadActivations(pattern, torch.ones(1, 4, 2), torch.zeros(1, 4, 2))
    >>> written_output(head, [Write(2, (3,))], torch.full((1, 1, 2), 3.0))
    ((3,), tensor([[[1., 1.]]]))
    """
    if tuple(values.shape[:2]) != (head.values.shape[0], len(writes)):
        raise ValueError(f"values has shape {tuple(values.shape)} for {head.values.shape[0]} sentences and {len(writes)} writes")
    queries = tuple(sorted({q for write in writes for q in write.readers}))
    column = {q: j for j, q in enumerate(queries)}
    output = head.output[:, list(queries)].clone()
    for j, write in enumerate(writes):
        if any(q < write.key for q in write.readers):
            raise ValueError(f"a reader precedes its key: {write}")
        delta = values[:, j].to(output.dtype) - head.values[:, write.key]
        for q in write.readers:
            output[:, column[q]] += head.pattern[:, q, write.key, None] * delta
    return queries, output


def matched_random(bridge: TransformerBridge, delta: Float[Tensor, "sentence write d_head"],
                   generator: torch.Generator) -> Float[Tensor, "sentence write d_head"]:
    """A random value change with the same effect size on the residual stream as ``delta``, write by write.

    The direction is Gaussian in the head's output space; it is rescaled so that the norm of what it adds to the
    residual stream (``headoutput.written``) equals that of ``delta``.

    Parameters
    ----------
    bridge : TransformerBridge
    delta : Float[Tensor, "sentence write d_head"]
        The swap's value change ``v_new - v_own``.
    generator : torch.Generator

    Returns
    -------
    Float[Tensor, "sentence write d_head"]

    Examples
    --------
    >>> from residualpatching.model import load_bridge
    >>> bridge, delta = load_bridge(), torch.ones(4, 2, 128)  # doctest: +SKIP
    >>> noise = matched_random(bridge, delta, torch.Generator().manual_seed(0))  # doctest: +SKIP
    >>> bool(torch.allclose(written(bridge, 1, 0, noise).norm(dim=-1), written(bridge, 1, 0, delta).norm(dim=-1), rtol=1e-4))  # doctest: +SKIP
    True
    """
    noise = torch.randn(delta.shape, generator=generator, dtype=delta.dtype)
    want = written(bridge, LAYER, HEAD, delta).norm(dim=-1, keepdim=True)
    have = written(bridge, LAYER, HEAD, noise).norm(dim=-1, keepdim=True)
    return noise * want / have


# ---------------------------------------------------------------------------------------------------------------------
# Readers, donors, the traded target
# ---------------------------------------------------------------------------------------------------------------------

def readers(annotation: Sequence[Position], key: int, exclude: Sequence[int]) -> tuple[int, ...]:
    """The readers of a key: every head-initial word after it, except the positions in ``exclude``.

    Parameters
    ----------
    annotation : Sequence[Position]
    key : int
    exclude : Sequence[int]
        The two swapped anchor tokens.

    Returns
    -------
    tuple[int, ...]

    Examples
    --------
    >>> annotation = sample_alternating("F031", 1).annotation
    >>> readers(annotation, 2, (2, 5)), readers(annotation, 5, (2, 5))
    ((3, 4, 6, 7, 8), (6, 7, 8))
    """
    return tuple(p.index for p in annotation if p.side == HEAD_INITIAL and p.index > key and p.index not in exclude)


def anchored_words(annotation: Sequence[Position], anchor_class: str) -> tuple[int, ...]:
    """The head-initial words whose anchor token has the given class, the anchor token itself left out.

    Parameters
    ----------
    annotation : Sequence[Position]
    anchor_class : str
        One of ``config.ANCHOR_CLASSES``.

    Returns
    -------
    tuple[int, ...]

    Examples
    --------
    ``N which N who V N V V`` (F033): the outer clause's noun and its closing verb; the inner clause's verb and noun.

    >>> annotation = sample_alternating("F033", 1).annotation
    >>> anchored_words(annotation, "matrix subject relativizer 1"), anchored_words(annotation, "matrix subject relativizer 2")
    ((3, 7), (5, 6))
    """
    return tuple(p.index for p in annotation if p.side == HEAD_INITIAL and p.anchor_class == anchor_class and not p.is_anchor)


def same_words_donor(ids: Int[Tensor, "sentence seq"], columns: Sequence[int]) -> Int[Tensor, " sentence"]:
    """For each sentence, the next other sentence (cyclically) with the same tokens at the given positions.

    The donor of the ``same class`` control: with ``columns`` the two relativizer positions, a sentence whose
    two relativizers are the same words in the same order.

    Parameters
    ----------
    ids : Int[Tensor, "sentence seq"]
    columns : Sequence[int]

    Returns
    -------
    Int[Tensor, " sentence"]
        Donor row per row, never the row itself.

    Raises
    ------
    ValueError
        When a sentence has no donor.

    Examples
    --------
    >>> same_words_donor(torch.tensor([[7, 8], [8, 7], [7, 8], [8, 7]]), (0, 1)).tolist()
    [2, 3, 0, 1]
    """
    n = ids.shape[0]
    words = ids[:, list(columns)]
    donors = []
    for i in range(n):
        donor = next((j % n for j in range(i + 1, i + n) if bool((words[j % n] == words[i]).all())), None)
        if donor is None:
            raise ValueError(f"no other sentence has the tokens of sentence {i} at positions {list(columns)}")
        donors.append(donor)
    return torch.tensor(donors, dtype=torch.long)


def traded_target(sentences: Sentences, words_a: Sequence[int], words_b: Sequence[int]) -> Int[np.ndarray, "sentence n"]:
    """The head-final side with the words of two sets of head-initial positions traded.

    Words are traded part of speech by part of speech, in head-initial order: the first noun of ``words_a``
    with the first noun of ``words_b``, and so on. Every other word keeps its place.

    Parameters
    ----------
    sentences : Sentences
    words_a, words_b : Sequence[int]
        Head-initial positions (:func:`anchored_words` of the two swapped relativizers).

    Returns
    -------
    Int[np.ndarray, "sentence n"]
        Head-final ids of the traded target.

    Raises
    ------
    ValueError
        When the two sets do not hold the same parts of speech (the trade is then undefined).

    Examples
    --------
    >>> sentences = sample_alternating("F031", 1)
    >>> " ".join(sentences.tokens[0][10:])
    'fox observes who snake drags which cat vanishes'
    >>> from grammar.vocab import VOCAB
    >>> " ".join(VOCAB.decode(traded_target(sentences, (3, 4), (6, 7))[0].tolist()))
    'snake drags who fox observes which cat vanishes'
    """
    annotation = sentences.annotation
    kinds_a = sorted(annotation[p].part_of_speech for p in words_a)
    kinds_b = sorted(annotation[p].part_of_speech for p in words_b)
    if kinds_a != kinds_b:
        raise ValueError(f"the two sets differ in their parts of speech: {kinds_a} and {kinds_b}")
    partner: dict[int, int] = {}
    for kind in set(kinds_a):
        a = [p for p in sorted(words_a) if annotation[p].part_of_speech == kind]
        b = [p for p in sorted(words_b) if annotation[p].part_of_speech == kind]
        partner.update(dict(zip(a, b)) | dict(zip(b, a)))
    columns = [partner.get(p.source, p.source) for p in annotation if p.side == HEAD_FINAL]
    return sentences.ids[:, columns].numpy()


# ---------------------------------------------------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Moved:
    """How the head-final slots of one part of speech came out, over the slots where original and target differ.

    Parameters
    ----------
    traded : int
        Slots holding the traded target's word.
    kept : int
        Slots holding the original's word.
    slots : int
        Slots (sentence x position) where the traded target's word differs from the original's.

    Examples
    --------
    >>> Moved(traded=236, kept=15, slots=256).slots
    256
    """

    traded: int
    kept: int
    slots: int


@dataclass(frozen=True)
class Score:
    """Decoded translations of one batch against the original and the traded target.

    Parameters
    ----------
    n : int
        Sentences.
    unchanged : int
        Outputs equal to the original's head-final side.
    complete_trades : int
        Outputs equal to the traded target.
    moved : Mapping[str, Moved]
        Part of speech (of the slot's word) -> counts over the slots where the traded target differs from the
        original. Parts of speech with no such slot are absent.

    Examples
    --------
    >>> Score(128, 0, 108, {"noun": Moved(236, 15, 256), "verb": Moved(256, 0, 256)}).complete_trades
    108
    """

    n: int
    unchanged: int
    complete_trades: int
    moved: Mapping[str, Moved]


def score(sentences: Sentences, decoded: Int[np.ndarray, "sentence n"], target: Int[np.ndarray, "sentence n"]) -> Score:
    """Score decoded head-final ids against the original and the traded target.

    Parameters
    ----------
    sentences : Sentences
        The originals.
    decoded : Int[np.ndarray, "sentence n"]
    target : Int[np.ndarray, "sentence n"]
        From :func:`traded_target`.

    Returns
    -------
    Score

    Examples
    --------
    Two sentences of F031; the first output is the traded target, the second trades the verbs but repeats a noun:

    >>> sentences = sample_alternating("F031", 2)
    >>> original, target = sentences.ids[:, 10:].numpy(), traded_target(sentences, (3, 4), (6, 7))
    >>> decoded = target.copy(); decoded[1, 3] = original[1, 3]
    >>> result = score(sentences, decoded, target)
    >>> result.n, result.unchanged, result.complete_trades
    (2, 0, 1)
    >>> result.moved
    {'noun': Moved(traded=3, kept=1, slots=4), 'verb': Moved(traded=4, kept=0, slots=4)}
    """
    slots = [p for p in sentences.annotation if p.side == HEAD_FINAL]
    original = sentences.ids[:, [p.index for p in slots]].numpy()
    counts: dict[str, list[int]] = {}
    for j, slot in enumerate(slots):
        differs = target[:, j] != original[:, j]
        if not differs.any():
            continue
        tally = counts.setdefault(slot.part_of_speech, [0, 0, 0])
        tally[0] += int((decoded[differs, j] == target[differs, j]).sum())
        tally[1] += int((decoded[differs, j] == original[differs, j]).sum())
        tally[2] += int(differs.sum())
    return Score(len(decoded), int((decoded == original).all(1).sum()), int((decoded == target).all(1).sum()),
                 {kind: Moved(*tally) for kind, tally in counts.items()})


# ---------------------------------------------------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------------------------------------------------

def originals(bridge: TransformerBridge, frame_id: str, skeleton: str) -> tuple[Sentences, int]:
    """The sentences of a frame and skeleton that are swapped: those the model translates correctly at every offset.

    Parameters
    ----------
    bridge : TransformerBridge
    frame_id : str
    skeleton : str

    Returns
    -------
    tuple[Sentences, int]
        The kept sentences of ``stimuli.sample_alternating`` and the number drawn (``config.N_SWAP_SENTENCES``).
        Correctness is greedy decoding without intervention at each of ``config.SWAP_OFFSETS``.

    Examples
    --------
    >>> from residualpatching.model import load_bridge
    >>> kept, drawn = originals(load_bridge(), "F039", "bare")  # doctest: +SKIP
    >>> len(kept), drawn  # doctest: +SKIP
    (125, 128)
    """
    drawn = sample_alternating(frame_id, N_SWAP_SENTENCES, skeleton)
    correct = np.ones(len(drawn), dtype=bool)
    for offset in SWAP_OFFSETS:
        correct &= translated_correctly(bridge, drawn.ids, offset)
    return drawn.keep(correct), N_SWAP_SENTENCES


@dataclass(frozen=True)
class SwapOutput:
    """The decoded translations of one frame, skeleton, position offset and condition.

    Parameters
    ----------
    frame_id : str
    skeleton : str
    offset : int
    condition : str
        One of ``config.SWAP_CONDITIONS``.
    n_drawn : int
        Sentences drawn (128).
    sentences : Sentences
        The originals: the drawn sentences the model translates correctly at every offset.
    target : Int[np.ndarray, "sentence n"]
        The traded target of each original.
    decoded : Int[np.ndarray, "sentence n"]
        The greedy translation under the condition's write.

    Examples
    --------
    >>> sentences = sample_alternating("F031", 2)
    >>> target = traded_target(sentences, (3, 4), (6, 7))
    >>> SwapOutput("F031", "bare", 1, "swap", 128, sentences, target, target).score.complete_trades
    2
    """

    frame_id: str
    skeleton: str
    offset: int
    condition: str
    n_drawn: int
    sentences: Sentences
    target: Int[np.ndarray, "sentence n"]
    decoded: Int[np.ndarray, "sentence n"]

    @property
    def score(self) -> Score:
        """The decoded translations scored against the originals and the traded targets.

        Returns
        -------
        Score

        Examples
        --------
        >>> sentences = sample_alternating("F031", 2)
        >>> SwapOutput("F031", "bare", 0, "same class", 128, sentences, traded_target(sentences, (3, 4), (6, 7)),
        ...            sentences.ids[:, 10:].numpy()).score.unchanged
        2
        """
        return score(self.sentences, self.decoded, self.target)


def swap_frame(bridge: TransformerBridge, frame_id: str, skeletons: Sequence[str] = SWAP_SKELETONS,
               offsets: Sequence[int] = SWAP_OFFSETS) -> Iterator[SwapOutput]:
    """The swap and its two controls on one frame, for every skeleton and position offset.

    Parameters
    ----------
    bridge : TransformerBridge
    frame_id : str
        A key of ``config.SWAP_FRAMES``, which names the two anchor classes that are swapped.
    skeletons : Sequence[str]
        Default ``config.SWAP_SKELETONS``.
    offsets : Sequence[int]
        Default ``config.SWAP_OFFSETS``. The originals are always those correct at all of ``config.SWAP_OFFSETS``.
        ``run_swap.py`` uses both defaults; a subset of skeletons or offsets is for the tests and the examples.

    Yields
    ------
    SwapOutput
        Per skeleton and offset, the conditions ``swap``, ``same class``, ``random`` in that order. The random
        control draws from one generator per call, so its outputs depend on the skeletons and offsets before it.

    Examples
    --------
    >>> from residualpatching.model import load_bridge
    >>> outputs = list(swap_frame(load_bridge(), "F031", skeletons=("bare",), offsets=(0, 1)))  # doctest: +SKIP
    >>> [(o.offset, o.condition, o.score.complete_trades, o.score.unchanged) for o in outputs]  # doctest: +SKIP
    [(0, 'swap', 1, 0), (0, 'same class', 0, 128), (0, 'random', 0, 104), (1, 'swap', 108, 0), (1, 'same class', 0, 128), (1, 'random', 0, 95)]
    """
    class_a, class_b = SWAP_FRAMES[frame_id]
    generator = torch.Generator().manual_seed(RANDOM_SEED)
    for skeleton in skeletons:
        sentences, drawn = originals(bridge, frame_id, skeleton)
        annotation = sentences.annotation
        keys = anchor_positions(annotation)
        key_a, key_b = keys[class_a], keys[class_b]
        writes = (Write(key_a, readers(annotation, key_a, (key_a, key_b))), Write(key_b, readers(annotation, key_b, (key_a, key_b))))
        target = traded_target(sentences, anchored_words(annotation, class_a), anchored_words(annotation, class_b))
        donor = same_words_donor(sentences.ids, (key_a, key_b))
        for offset in offsets:
            head = read_head(bridge, sentences.ids, LAYER, HEAD, offset)
            own = torch.stack([head.values[:, key_a], head.values[:, key_b]], dim=1)
            other = torch.stack([head.values[:, key_b], head.values[:, key_a]], dim=1)
            new_values = (other, own[donor], own + matched_random(bridge, other - own, generator))
            for condition, values in zip(SWAP_CONDITIONS, new_values, strict=True):
                queries, output = written_output(head, writes, values)
                decoded = translate_with_head_output(bridge, sentences.ids, LAYER, HEAD, queries, output, offset)
                yield SwapOutput(frame_id, skeleton, offset, condition, drawn, sentences, target, decoded.numpy())
