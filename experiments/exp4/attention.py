"""The attention sanity table of Experiment 4: where the migration heads look at ``<sep>`` on each sentence of a minimal pair.

The pointer story of the paper says the determiner mover (layer 3 head 0) at ``<sep>`` attends to the head-initial
position of the word it is about to write. On a minimal pair it should therefore attend to position 1 on the
determiner sentence and to the target position on the adjective sentence. The table reports, for the two layer-2
heads and the two layer-3 heads, the mean attention weight at query ``<sep>`` on the two positions and the fraction
of pairs whose heaviest key is each of them, on both sentences, over the correctly translated pairs. Import-only;
``run_attention.py`` is the command.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
from jaxtyping import Bool, Float

from experiments.exp4.config import MIN_KEPT, N_PAIRS, construction_name
from grammar.vocab import SEP, VOCAB, sequence
from residualpatching.counterfactuals import SUBJECT_PATH, CounterfactualPair, minimal_pairs_for_frame, word_source
from residualpatching.model import position_ids

if TYPE_CHECKING:  # imported lazily elsewhere: importing transformer_lens takes several seconds
    from transformer_lens import TransformerBridge

HEADS: tuple[tuple[int, int], ...] = ((2, 0), (2, 1), (3, 0), (3, 1))
"""(layer, head) of the heads tabulated: the two layer-2 heads (content-word movers) and the two layer-3 heads
(layer 3 head 0 moves determiners), Table 2 of the paper."""


@dataclass(frozen=True)
class HeadRow:
    """One head on one sentence role of one run.

    Parameters
    ----------
    layer, head : int
    role : str
        ``"original"`` or ``"counterfactual"``.
    on_source, on_target : float
        Mean attention weight at query ``<sep>`` on the original's start position and on the counterfactual's.
    argmax_source, argmax_target : float
        Fraction of kept pairs whose heaviest key at ``<sep>`` is that position.
    heaviest : str
        The key position most often the heaviest, as ``"5 (0.94)"``.

    Examples
    --------
    >>> HeadRow(3, 0, "original", 0.98, 0.01, 1.0, 0.0, "1 (1.00)").heaviest
    '1 (1.00)'
    """

    layer: int
    head: int
    role: str
    on_source: float
    on_target: float
    argmax_source: float
    argmax_target: float
    heaviest: str


@dataclass(frozen=True)
class AttentionRun:
    """The table of one frame, direction and offset.

    Examples
    --------
    >>> AttentionRun("F007", "det_to_adj", 0, 32, 32, 1, 5, ()).n_kept
    32
    """

    frame_id: str
    direction: str
    offset: int
    n_pairs: int
    n_kept: int
    source_position: int
    target_position: int
    rows: tuple[HeadRow, ...]
    scored_word: int = 0
    query: int = 0


@torch.no_grad()
def patterns_and_correct(bridge: TransformerBridge, ids: torch.Tensor, offset: int) -> tuple[dict[int, torch.Tensor], Bool[np.ndarray, " batch"]]:
    """Attention patterns of every layer and teacher-forced correctness of a batch of sequences.

    Parameters
    ----------
    bridge : TransformerBridge
    ids : Int[Tensor, "batch seq"]
        Sequences of one layout.
    offset : int

    Returns
    -------
    tuple[dict[int, Tensor], Bool[np.ndarray, " batch"]]
        Layer -> pattern ``[batch, head, query, key]``; and per sequence whether the top token from ``<sep>`` on is
        the next token of the sequence at every position (the check of ``residualpatching.metrics.sentence_correct``).

    Examples
    --------
    >>> from residualpatching.model import PROBE, load_bridge
    >>> patterns, correct = patterns_and_correct(load_bridge(), torch.tensor([VOCAB.encode(PROBE)]), 0)  # doctest: +SKIP
    >>> sorted(patterns), patterns[3].shape, correct.tolist()  # doctest: +SKIP
    ([0, 1, 2, 3], torch.Size([1, 2, 12, 12]), [True])
    """
    names = {f"blocks.{layer}.attn.hook_pattern": layer for layer in range(bridge.cfg.n_layers)}
    logits, cache = bridge.run_with_cache(ids, names_filter=lambda name: name in names, **position_ids(ids, offset))
    sep = int((ids[0] == VOCAB.encode([SEP])[0]).nonzero()[0])
    predicted = logits[:, sep:-1].argmax(-1)
    correct = (predicted == ids[:, sep + 1:]).all(1).cpu().numpy()
    return {layer: cache[name] for name, layer in names.items()}, correct


def attention_run(bridge: TransformerBridge, frame_id: str, direction: str, offset: int, n_pairs: int = N_PAIRS,
                  rc_adverb: bool = False, noun_path: str = SUBJECT_PATH) -> AttentionRun:
    """Tabulate the heads of :data:`HEADS` at ``<sep>`` on both sentences of the minimal pairs of a frame.

    Parameters
    ----------
    bridge : TransformerBridge
    frame_id, direction : str
    offset : int
    n_pairs : int
    rc_adverb : bool

    Returns
    -------
    AttentionRun

    Raises
    ------
    RuntimeError
        When fewer than ``config.MIN_KEPT`` pairs are translated correctly on both sentences.

    Examples
    --------
    >>> from residualpatching.model import load_bridge
    >>> run = attention_run(load_bridge(), "F007", "det_to_adj", 0)  # doctest: +SKIP
    >>> [(row.layer, row.head, row.role, round(row.on_source, 2), round(row.on_target, 2)) for row in run.rows if row.layer == 3 and row.head == 0]  # doctest: +SKIP
    [(3, 0, 'original', 1.0, 0.0), (3, 0, 'counterfactual', 0.0, 1.0)]
    """
    pairs = minimal_pairs_for_frame(frame_id, direction, n_pairs, rc_adverb, noun_path)
    device = next(bridge.parameters()).device
    sides = {"original": [p.original for p in pairs], "counterfactual": [p.counterfactual for p in pairs]}
    ids = {role: torch.tensor([VOCAB.encode(sequence(s.head_initial, s.head_final)) for s in sentences], device=device)
           for role, sentences in sides.items()}
    patterns, correct = {}, np.ones(n_pairs, bool)
    for role in sides:
        patterns[role], ok = patterns_and_correct(bridge, ids[role], offset)
        correct &= ok
    if correct.sum() < MIN_KEPT:
        raise RuntimeError(f"{frame_id} {direction} offset {offset}: only {int(correct.sum())} of {n_pairs} pairs translated correctly")
    k = pairs[0].scored_word
    source, target = word_source(pairs[0].original, k), word_source(pairs[0].counterfactual, k)
    query = len(pairs[0].original.head_initial) + 1 + k  # <sep> + the scored word
    rows = []
    for layer, head in HEADS:
        for role in sides:
            weights = patterns[role][layer][correct, head, query, :query + 1].cpu().numpy()  # [kept, key]
            heaviest = weights.argmax(1)
            keys, counts = np.unique(heaviest, return_counts=True)
            top = keys[counts.argmax()]
            rows.append(HeadRow(layer, head, role, float(weights[:, source].mean()), float(weights[:, target].mean()),
                                float((heaviest == source).mean()), float((heaviest == target).mean()),
                                f"{top} ({counts.max() / len(heaviest):.2f})"))
    return AttentionRun(construction_name(frame_id, rc_adverb, noun_path), direction, offset, n_pairs, int(correct.sum()), source, target,
                        tuple(rows), k, query)


def markdown(runs: Sequence[AttentionRun]) -> str:
    """The tables of several runs as Markdown.

    Examples
    --------
    >>> row = HeadRow(3, 0, "original", 0.98, 0.01, 1.0, 0.0, "1 (1.00)")
    >>> print(markdown([AttentionRun("F007", "det_to_adj", 0, 32, 32, 1, 5, (row,))]))
    # F007: attention at <sep>, minimal pairs
    <BLANKLINE>
    ## det_to_adj, offset 0 (32/32 pairs kept; original starts at position 1, counterfactual at 5)
    <BLANKLINE>
    | head | sentence | weight on 1 | weight on 5 | heaviest is 1 | heaviest is 5 | most often heaviest |
    |---|---|---|---|---|---|---|
    | L3H0 | original | 0.98 | 0.01 | 1.00 | 0.00 | 1 (1.00) |
    """
    out = [f"# {runs[0].frame_id}: attention at <sep>, minimal pairs", ""]
    for run in runs:
        s, t = run.source_position, run.target_position
        where = "" if run.scored_word == 0 else f"; query {run.query}, head-final word {run.scored_word}"
        out += [f"## {run.direction}, offset {run.offset} ({run.n_kept}/{run.n_pairs} pairs kept; original starts at position {s}, counterfactual at {t}{where})", "",
                f"| head | sentence | weight on {s} | weight on {t} | heaviest is {s} | heaviest is {t} | most often heaviest |", "|---|---|---|---|---|---|---|"]
        out += [f"| L{r.layer}H{r.head} | {r.role} | {r.on_source:.2f} | {r.on_target:.2f} | {r.argmax_source:.2f} | {r.argmax_target:.2f} | {r.heaviest} |" for r in run.rows]
        out.append("")
    return "\n".join(out).rstrip("\n") + ("\n" if len(runs) > 1 else "")
