"""The attention tables of Experiment 5: where every head looks from the M2 reading position and from the shared verb.

Stage 5 of the README, widened from layer 1 head 0 to every head. No part of the paper. For one model, contrast,
variant, direction and position offset, over the kept pairs (both sentences translated, ``closuregrid.Unpatched.keep``):

(a) **Query = the M2 reading position**, the head-final position that holds the relative clause's noun (position
    ``Layout.m2`` of each sentence). Eight runs:

    - ``original``, queried at its own M2 reading position;
    - ``counterfactual``, queried at its own M2 reading position (it holds the same noun; the index can differ);
    - six runs of the original with the counterfactual's residual stream written at one head-initial position and one
      site, exactly as a cell of the residual grid (``closuregrid.patch_runs``): the shared verb after layer 0, 1 and 2
      (``verb_layer0`` ..) and the swapped word after layer 0, 1 and 2 (``swap_layer0`` ..). They are queried at the
      original's M2 reading position, and M2 is scored there as in the grid.

    For every run and head: the attention weights from the query to every position ``0 .. query``.
(b) **Query = the shared verb**, a head-initial position with the same index in both sentences. Runs ``original`` and
    ``counterfactual`` only. For every head: the weights to every position ``0 .. shared verb``.

M2 of a patched run is the grid's: ``LD = logit(swapped verb) - logit(shared verb)`` at the M2 reading position of
the patched original, normalized by the original's unpatched ``LD`` there and the counterfactual's unpatched ``LD`` at
its own M2 reading position (0 = original, 1 = counterfactual).

:func:`attention_grid` runs the model; :func:`record` turns a grid into JSON types (mean and population standard
deviation over the kept pairs); :func:`page` and :func:`draw` are made from records alone. ``run_attention.py`` is the
command. Import-only. Weight arrays are ``[pair, layer, head, key]``; in a record the heads are flattened to
``[head][position]`` in the order of ``heads`` (``L0H0``, ``L0H1``, .. ``L3H1``).
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from jaxtyping import Bool, Float, Int
from torch import Tensor

from experiments.exp5.closuregrid import encode, logit_difference, normalized, unpatched_values, verdict
from experiments.exp5.config import (
    BARE, CARRIES, DIRECTIONS, MAIN_OFFSET, MIN_KEPT, N_PAIRS, PARTIAL, ROLES, SITE_LABELS, STEP, VERB_INTO_ADJ,
)
from experiments.exp5.gridreport import SENTENCE_NAMES, Record, grid_name, mean_std_text, order, plain
from experiments.exp5.pairs import Pair, assert_one_layout, sample_pairs
from grammar.vocab import VOCAB
from residualpatching.heatmap import COLOURS, GREY, PNG_DPI, WHITE_TEXT_ABOVE, cell_text
from residualpatching.model import position_ids
from residualpatching.sites import residual_sites

if TYPE_CHECKING:  # imported lazily elsewhere: importing transformer_lens takes several seconds
    from transformer_lens import TransformerBridge

PREFIX: str = "attention"
"""Prefix of every file this module's runner writes into a seed's folder, so that none collides with a grid's."""

RECORDS_FILE: str = f"{PREFIX}.json"
"""Name of the file of all attention records of a seed."""

PAGE_FILE: str = f"{PREFIX}.md"
"""Name of the page of a seed, written from the records alone."""

ORIGINAL: str = "original"
"""Key of the unpatched run of the original."""

COUNTERFACTUAL: str = "counterfactual"
"""Key of the unpatched run of the counterfactual."""

UNPATCHED_RUNS: tuple[str, ...] = (ORIGINAL, COUNTERFACTUAL)
"""The two runs without intervention: the only runs of part (b)."""

SHARED_VERB: str = "shared verb"
"""Name of the shared verb's position as a patched word, an argmax target and a group."""

SWAPPED_WORD: str = "swapped word"
"""Name of the swapped word's position as a patched word, an argmax target and a group."""

ELSEWHERE: str = "elsewhere"
"""Name of the third argmax share: the largest weight is on neither named position."""

QUERY: str = "query"
"""Name of the query position itself as a group and, in part (b), as an argmax target."""

ARGMAX_M2: tuple[str, ...] = (SWAPPED_WORD, SHARED_VERB, ELSEWHERE)
"""Part (a): where the largest weight of a pair can be. The shares over the kept pairs add up to 1."""

ARGMAX_VERB: tuple[str, ...] = (SWAPPED_WORD, QUERY, ELSEWHERE)
"""Part (b): where the largest weight of a pair can be; the query is the shared verb itself."""

COMPACT_LAYERS: tuple[int, ...] = (2, 3)
"""Layers whose heads the compact panel of the figure shows in all eight runs."""


@dataclass(frozen=True)
class Patch:
    """One intervened run of part (a): the counterfactual's residual stream written into the original at one word.

    Parameters
    ----------
    key : str
        Name of the run in every array and record.
    word : str
        :data:`SHARED_VERB` or :data:`SWAPPED_WORD`: the head-initial position patched, the same index in both runs.
    site : str
        A label of ``config.SITE_LABELS``.

    Examples
    --------
    >>> PATCHES[1], PATCHES[1].label
    (Patch(key='verb_layer1', word='shared verb', site='Layer 1'), 'shared verb patched after Layer 1')
    """

    key: str
    word: str
    site: str

    @property
    def label(self) -> str:
        """The run in words."""
        return f"{self.word} patched after {self.site}"


PATCHES: tuple[Patch, ...] = tuple(Patch(f"{short}_layer{layer}", word, f"Layer {layer}")
                                   for short, word in (("verb", SHARED_VERB), ("swap", SWAPPED_WORD)) for layer in (0, 1, 2))
"""The six intervened runs, in the order of every ``[patch]`` axis: the shared verb after layers 0 to 2, then the
swapped word after layers 0 to 2."""

RUNS: tuple[str, ...] = (*UNPATCHED_RUNS, *(patch.key for patch in PATCHES))
"""The eight runs of part (a)."""


def gloss(direction: str) -> str:
    """A direction in words.

    Examples
    --------
    >>> gloss("adj_into_verb"), gloss("verb_into_adj")
    ('adjective sentence copied into verb sentence', 'verb sentence copied into adjective sentence')
    """
    original, counterfactual = SENTENCE_NAMES[direction]
    return f"{counterfactual} copied into {original}"


def sentence_keys(direction: str) -> tuple[str, str]:
    """The original and the counterfactual of a direction as the keys ``contrasts.Layout`` takes.

    Examples
    --------
    >>> sentence_keys("verb_into_adj"), sentence_keys("adj_into_verb")
    (('adjective', 'verb'), ('verb', 'adjective'))
    """
    assert direction in DIRECTIONS, direction
    return ("adjective", "verb") if direction == VERB_INTO_ADJ else ("verb", "adjective")


def head_labels(n_layers: int, n_heads: int) -> tuple[str, ...]:
    """Labels of the heads in the order of a flattened ``[layer, head]`` axis.

    Examples
    --------
    >>> head_labels(2, 2)
    ('L0H0', 'L0H1', 'L1H0', 'L1H1')
    """
    return tuple(f"L{layer}H{head}" for layer in range(n_layers) for head in range(n_heads))


def pattern_names(n_layers: int) -> tuple[str, ...]:
    """Hook names of the attention patterns, one per layer; each pattern is ``[batch, head, query, key]``.

    Examples
    --------
    >>> pattern_names(2)
    ('blocks.0.attn.hook_pattern', 'blocks.1.attn.hook_pattern')
    """
    return tuple(f"blocks.{layer}.attn.hook_pattern" for layer in range(n_layers))


def groups(swap: int, verb: int, n_words: int, query: int) -> tuple[tuple[str, tuple[int, ...]], ...]:
    """Named groups of positions that partition ``0 .. query`` for a query on the head-final side.

    Parameters
    ----------
    swap, verb : int
        Positions of the swapped word and of the shared verb.
    n_words : int
        Head-initial words of the sentence the run is on; ``<sep>`` is position ``n_words + 1``.
    query : int
        A head-final position: at least ``n_words + 2``.

    Returns
    -------
    tuple[tuple[str, tuple[int, ...]], ...]
        ``(name, positions)`` in order of position: ``<bos>``; the head-initial positions before the swapped word;
        the swapped word; each position between it and the shared verb on its own (``between, position 4``); the
        shared verb; the head-initial positions after it; ``<sep>``; the head-final positions before the query; the
        query. A group can be empty.

    Examples
    --------
    >>> groups(3, 5, 6, 9)  # doctest: +NORMALIZE_WHITESPACE
    (('<bos>', (0,)), ('head-initial before the swapped word', (1, 2)), ('swapped word', (3,)), ('between, position 4', (4,)),
     ('shared verb', (5,)), ('head-initial after the shared verb', (6,)), ('<sep>', (7,)), ('head-final before the query', (8,)),
     ('query', (9,)))
    >>> groups(3, 5, 6, 8)[-2]
    ('head-final before the query', ())
    """
    assert 0 < swap < verb <= n_words and query >= n_words + 2, (swap, verb, n_words, query)
    found = (("<bos>", (0,)), ("head-initial before the swapped word", tuple(range(1, swap))), (SWAPPED_WORD, (swap,)),
             *((f"between, position {position}", (position,)) for position in range(swap + 1, verb)), (SHARED_VERB, (verb,)),
             ("head-initial after the shared verb", tuple(range(verb + 1, n_words + 1))), ("<sep>", (n_words + 1,)),
             ("head-final before the query", tuple(range(n_words + 2, query))), (QUERY, (query,)))
    assert [position for _, positions in found for position in positions] == list(range(query + 1)), found
    return found


def kept_stats(values: np.ndarray, keep: Bool[np.ndarray, " pair"], reported: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Mean and population standard deviation (``ddof=0``) over the kept pairs, along the first axis; NaN when the
    grid is not reported. The rule of ``closuregrid.ClosureGrid``'s statistics.

    Examples
    --------
    >>> mean, std = kept_stats(np.array([[1.0], [3.0], [100.0]]), np.array([True, True, False]))
    >>> mean.tolist(), std.tolist(), bool(np.isnan(kept_stats(np.ones((3, 2)), np.ones(3, bool), reported=False)[0]).all())
    ([2.0], [1.0], True)
    """
    if not reported:
        blank = np.full(np.shape(values)[1:], np.nan)
        return blank, blank.copy()
    kept = np.asarray(values)[keep].astype(np.float64)
    return kept.mean(0), kept.std(0)


# ----------------------------------------------------------------------------------------------------------------------
# M2 of a patched run: the grid's score, for any patch
# ----------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class M2Scores:
    """M2 of patched runs read at the original's M2 reading position; every array is ``[pair, *cell]``.

    Parameters
    ----------
    ld : Float[np.ndarray, "pair *cell"]
        ``LD = logit(swapped verb) - logit(shared verb)`` of the patched run.
    m2 : Float[np.ndarray, "pair *cell"]
        ``(ld - ld_original) / (ld_counterfactual - ld_original)``.
    top : Int[np.ndarray, "pair *cell"]
        Token id of the top prediction.
    role : Int[np.ndarray, "pair *cell"]
        Its role as an index into ``config.ROLES``: 0 the original's word, 1 the counterfactual's word, 2 another word.
    """

    ld: np.ndarray
    m2: np.ndarray
    top: np.ndarray
    role: np.ndarray


def score_m2(pairs: Sequence[Pair], direction: str, logits: Float[np.ndarray, "pair *cell vocab"],
             ld_original: Float[np.ndarray, " pair"], ld_counterfactual: Float[np.ndarray, " pair"]) -> M2Scores:
    """M2 and the role of the top prediction from the logits of patched runs at the original's M2 reading position.

    The same arithmetic as ``closuregrid.score`` (a test compares the two on the cells of a residual grid), for any
    number of cell axes.

    Parameters
    ----------
    pairs : Sequence[Pair]
    direction : str
    logits : Float[np.ndarray, "pair *cell vocab"]
        Of the patched original at its M2 reading position.
    ld_original, ld_counterfactual : Float[np.ndarray, " pair"]
        The unpatched ``LD`` of the original at its M2 reading position and of the counterfactual at its own.

    Returns
    -------
    M2Scores

    Examples
    --------
    >>> pairs = sample_pairs("C1", n_pairs=1)  # swapped verb "kicks", shared verb "touches"
    >>> logits = np.zeros((1, 2, len(VOCAB.tokens)))
    >>> logits[0, 0, VOCAB.id("kicks")], logits[0, 1, VOCAB.id("touches")] = 4.0, 4.0
    >>> scores = score_m2(pairs, "adj_into_verb", logits, np.array([4.0]), np.array([-4.0]))  # the original is the verb sentence
    >>> scores.ld.tolist(), np.abs(scores.m2).tolist(), scores.role.tolist()
    ([[4.0, -4.0]], [[0.0, 1.0]], [[0, 1]])
    """
    assert direction in DIRECTIONS, direction
    shared = np.array([VOCAB.id(pair.layout.shared_verb) for pair in pairs])
    swapped = np.array([VOCAB.id(pair.layout.swapped_verb) for pair in pairs])
    # the original's word is the shared verb in the adjective sentence and the swapped verb in the verb sentence
    gold_original, gold_counterfactual = (shared, swapped) if direction == VERB_INTO_ADJ else (swapped, shared)
    ld, top = logit_difference(logits, swapped, shared), logits.argmax(-1)
    shape = (-1, *([1] * (top.ndim - 1)))
    role = np.select([top == gold_original.reshape(shape), top == gold_counterfactual.reshape(shape)], [0, 1], default=2)
    return M2Scores(ld, normalized(ld, ld_original, ld_counterfactual), top, role)


def role_rates(role: Int[np.ndarray, "pair *cell"], keep: Bool[np.ndarray, " pair"], reported: bool = True) -> Float[np.ndarray, "role *cell"]:
    """Share of the kept pairs whose top prediction has each role of ``config.ROLES``; NaN when not reported.

    Examples
    --------
    >>> role_rates(np.array([[0], [1], [1], [2]]), np.array([True, True, True, False])).round(3).tolist()
    [[0.333], [0.667], [0.0]]
    """
    if not reported:
        return np.full((len(ROLES), *role.shape[1:]), np.nan)
    return np.stack([(role[keep] == index).mean(0) for index in range(len(ROLES))])


# ----------------------------------------------------------------------------------------------------------------------
# the runs
# ----------------------------------------------------------------------------------------------------------------------

@torch.no_grad()
def run_captured(bridge: TransformerBridge, ids: Int[Tensor, "batch seq"], names: Sequence[str], offset: int = 0,
                 patch: tuple[str, Int[Tensor, " batch"], Float[Tensor, "batch d_model"]] | None = None
                 ) -> tuple[Float[Tensor, "batch seq vocab"], dict[str, Tensor]]:
    """Run sequences, optionally with one residual-stream activation each replaced, and keep some activations.

    The patch is the one of ``residualpatching.patch.run_patched`` (the logits are the same; a test compares them);
    this function also returns the activations at ``names`` of the same run, so the attention patterns are those of the
    patched run.

    Parameters
    ----------
    bridge : TransformerBridge
    ids : Int[Tensor, "batch seq"]
    names : Sequence[str]
        Hook names to keep (:func:`pattern_names`, ``residualpatching.sites.residual_sites``).
    offset : int
    patch : tuple[str, Tensor, Tensor], optional
        ``(site, positions, activations)``: ``activations[b]`` replaces the residual stream of sequence ``b`` at
        ``(site, positions[b])``. ``site`` must not be one of ``names``.

    Returns
    -------
    tuple[Tensor, dict[str, Tensor]]
        The logits and, by hook name, a copy of each kept activation.

    Examples
    --------
    >>> from experiments.exp5.closuregrid import load_seed
    >>> ids = torch.as_tensor(encode([pair.verb for pair in sample_pairs("C1", n_pairs=2)]))
    >>> logits, kept = run_captured(load_seed(42), ids, pattern_names(4))  # doctest: +SKIP
    >>> logits.shape, kept["blocks.2.attn.hook_pattern"].shape  # doctest: +SKIP
    (torch.Size([2, 14, 271]), torch.Size([2, 2, 14, 14]))
    """
    kept: dict[str, Tensor] = {}

    def keep_as(name: str) -> Any:  # by the name asked for: the bridge can know a hook point under another name
        def keep(activation: Tensor, hook: Any) -> Tensor:
            kept[name] = activation.detach().clone()
            return activation

        return keep

    hooks: list[tuple[str, Any]] = [(name, keep_as(name)) for name in names]
    if patch is not None:
        site, positions, activations = patch
        assert site not in names, site
        rows = torch.arange(ids.shape[0], device=ids.device)

        def overwrite(stream: Tensor, hook: Any) -> Tensor:  # sequence b is patched at positions[b], in place
            stream[rows, positions, :] = activations.to(stream.dtype)
            return stream

        hooks.append((site, overwrite))
    logits = bridge.run_with_hooks(ids, fwd_hooks=hooks, **position_ids(ids, offset))
    assert set(kept) == set(names), sorted(set(names) - set(kept))
    return logits, kept


@dataclass(frozen=True)
class AttentionRuns:
    """What the model gives for one grid: the logits of the two unpatched runs, the logits of the patched runs at the
    original's M2 reading position, and the attention weights from the two queries.

    Parameters
    ----------
    patches : tuple[Patch, ...]
        The intervened runs, in the order of the ``patch`` axis.
    original_logits : Float[np.ndarray, "pair seq_original vocab"]
    counterfactual_logits : Float[np.ndarray, "pair seq_counterfactual vocab"]
    patched_logits : Float[np.ndarray, "pair patch vocab"]
        Logits at the original's M2 reading position in each intervened run.
    at_read : Mapping[str, Float[np.ndarray, "pair layer head key"]]
        Run -> weights from the run's M2 reading position to positions ``0 .. query``: the unpatched runs and every
        patch. The counterfactual's has its own number of keys.
    at_verb : Mapping[str, Float[np.ndarray, "pair layer head key"]]
        ``original`` and ``counterfactual`` -> weights from the shared verb to positions ``0 .. shared verb``.
    """

    patches: tuple[Patch, ...]
    original_logits: np.ndarray
    counterfactual_logits: np.ndarray
    patched_logits: np.ndarray
    at_read: Mapping[str, np.ndarray]
    at_verb: Mapping[str, np.ndarray]


@torch.no_grad()
def attention_runs(bridge: TransformerBridge, pairs: Sequence[Pair], direction: str, offset: int = 0,
                   patches: Sequence[Patch] = PATCHES) -> AttentionRuns:
    """Run the original, the counterfactual and every intervened run of a grid: one forward pass of all pairs each.

    Parameters
    ----------
    bridge : TransformerBridge
        From ``closuregrid.load_seed``.
    pairs : Sequence[Pair]
        Of one contrast and variant.
    direction : str
    offset : int
    patches : Sequence[Patch]
        Default: the six of :data:`PATCHES`. A site must exist in the model.

    Returns
    -------
    AttentionRuns

    Examples
    --------
    >>> from experiments.exp5.closuregrid import load_seed
    >>> runs = attention_runs(load_seed(42), sample_pairs("C1", n_pairs=2), "adj_into_verb")  # doctest: +SKIP
    >>> runs.at_read["original"].shape, runs.at_read["counterfactual"].shape, runs.at_verb["original"].shape, runs.patched_logits.shape  # doctest: +SKIP
    ((2, 4, 2, 9), (2, 4, 2, 10), (2, 4, 2, 6), (2, 6, 271))
    """
    assert_one_layout(pairs)
    at, (first, second) = pairs[0].layout, sentence_keys(direction)
    read, read_counterfactual = at.m2(first), at.m2(second)
    device = next(bridge.parameters()).device
    original = torch.as_tensor(encode([pair.original(direction) for pair in pairs]), device=device)
    counterfactual = torch.as_tensor(encode([pair.counterfactual(direction) for pair in pairs]), device=device)
    sites, names = residual_sites(bridge.cfg.n_layers), pattern_names(bridge.cfg.n_layers)

    def weights(kept: Mapping[str, Tensor], query: int) -> np.ndarray:  # [pair, layer, head, key 0 .. query]
        return torch.stack([kept[name][:, :, query, :query + 1] for name in names], 1).float().cpu().numpy()

    original_logits, kept_original = run_captured(bridge, original, names, offset)
    counterfactual_logits, kept_counterfactual = run_captured(bridge, counterfactual, (*names, *sites), offset)
    at_read = {ORIGINAL: weights(kept_original, read), COUNTERFACTUAL: weights(kept_counterfactual, read_counterfactual)}
    at_verb = {ORIGINAL: weights(kept_original, at.verb), COUNTERFACTUAL: weights(kept_counterfactual, at.verb)}
    patched_logits = np.empty((len(pairs), len(patches), original_logits.shape[-1]), dtype=np.float32)
    for k, patch in enumerate(patches):
        position, site = {SHARED_VERB: at.verb, SWAPPED_WORD: at.swap}[patch.word], sites[SITE_LABELS.index(patch.site)]
        where = torch.full((len(pairs),), position, device=device, dtype=torch.long)
        logits, kept = run_captured(bridge, original, names, offset, (site, where, kept_counterfactual[site][:, position]))
        patched_logits[:, k] = logits[:, read].float().cpu().numpy()
        at_read[patch.key] = weights(kept, read)
    return AttentionRuns(tuple(patches), original_logits.float().cpu().numpy(), counterfactual_logits.float().cpu().numpy(),
                         patched_logits, at_read, at_verb)


# ----------------------------------------------------------------------------------------------------------------------
# the grid
# ----------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class AttentionGrid:
    """The attention weights of one contrast, variant, direction and offset, per pair, with M2 of the patched runs.

    Per-pair arrays hold every pair in sampler order, kept or not; statistics are over the kept pairs (:func:`record`).

    Parameters
    ----------
    contrast, variant, direction : str
    offset : int
    pairs : tuple[Pair, ...]
    patches : tuple[Patch, ...]
        The intervened runs: the ``patch`` axis.
    swap, verb : int
        Positions of the swapped word and of the shared verb, the same in both sentences.
    read, read_counterfactual : int
        The M2 reading position of the original and of the counterfactual.
    n_original, n_counterfactual : int
        Head-initial words of the two sentences.
    translated_original, translated_counterfactual, keep : Bool[np.ndarray, " pair"]
        The translation check of each sentence, and the pairs with both translated.
    ld_original, ld_counterfactual : Float[np.ndarray, " pair"]
        M2's unpatched ``LD = logit(swapped verb) - logit(shared verb)``, each at its own M2 reading position.
    ld, m2 : Float[np.ndarray, "pair patch"]
        ``LD`` at ``read`` of each intervened run, and M2.
    top, role : Int[np.ndarray, "pair patch"]
        The top prediction at ``read`` of each intervened run (token id) and its role (index into ``config.ROLES``).
    at_read : Mapping[str, Float[np.ndarray, "pair layer head key"]]
        Run -> weights from its M2 reading position to positions ``0 .. query``; the eight runs of :attr:`runs`.
    at_verb : Mapping[str, Float[np.ndarray, "pair layer head key"]]
        ``original`` / ``counterfactual`` -> weights from the shared verb to positions ``0 .. shared verb``.
    min_kept : int

    Examples
    --------
    >>> grid = blank_grid("C1", "bare", "adj_into_verb")
    >>> grid.runs, grid.query("original"), grid.query("counterfactual"), grid.query("verb_layer1"), grid.reported, grid.kept_text  # doctest: +NORMALIZE_WHITESPACE
    (('original', 'counterfactual', 'verb_layer0', 'verb_layer1', 'verb_layer2', 'swap_layer0', 'swap_layer1', 'swap_layer2'),
     8, 9, 8, False, '0 of 64 pairs translated')
    >>> grid.at_read["original"].shape, grid.at_read["counterfactual"].shape, grid.at_verb["original"].shape, grid.heads[-1]
    ((64, 4, 2, 9), (64, 4, 2, 10), (64, 4, 2, 6), 'L3H1')
    """

    contrast: str
    variant: str
    direction: str
    offset: int
    pairs: tuple[Pair, ...]
    patches: tuple[Patch, ...]
    swap: int
    verb: int
    read: int
    read_counterfactual: int
    n_original: int
    n_counterfactual: int
    translated_original: np.ndarray
    translated_counterfactual: np.ndarray
    keep: np.ndarray
    ld_original: np.ndarray
    ld_counterfactual: np.ndarray
    ld: np.ndarray
    m2: np.ndarray
    top: np.ndarray
    role: np.ndarray
    at_read: Mapping[str, np.ndarray]
    at_verb: Mapping[str, np.ndarray]
    min_kept: int = MIN_KEPT

    @property
    def n_pairs(self) -> int:
        """All pairs of the grid."""
        return len(self.keep)

    @property
    def n_kept(self) -> int:
        """Pairs that enter the statistics."""
        return int(self.keep.sum())

    @property
    def reported(self) -> bool:
        """Whether at least ``min_kept`` pairs are kept."""
        return self.n_kept >= self.min_kept

    @property
    def kept_text(self) -> str:
        """The kept count in words, as ``closuregrid.ClosureGrid.kept_text``."""
        return f"{self.n_kept} of {self.n_pairs} pairs translated"

    @property
    def runs(self) -> tuple[str, ...]:
        """Keys of the runs of part (a): the two unpatched runs, then the patches."""
        return (*UNPATCHED_RUNS, *(patch.key for patch in self.patches))

    @property
    def heads(self) -> tuple[str, ...]:
        """Labels of the heads, in the order of the flattened ``[layer, head]`` axes."""
        return head_labels(*self.at_read[ORIGINAL].shape[1:3])

    def on_counterfactual(self, run: str) -> bool:
        """Whether a run is on the counterfactual's sentence; every other run is on the original's (patched or not)."""
        return run == COUNTERFACTUAL

    def query(self, run: str) -> int:
        """The M2 reading position a run of part (a) is queried at: the counterfactual's own for ``counterfactual``."""
        return self.read_counterfactual if self.on_counterfactual(run) else self.read

    def tokens(self, run: str) -> tuple[tuple[str, ...], ...]:
        """Per pair, the sentence a run is on as ``<bos> head-initial <sep> head-final``; index = position."""
        return tuple(pair.tokens(self.direction)[int(self.on_counterfactual(run))] for pair in self.pairs)

    def groups(self, run: str) -> tuple[tuple[str, tuple[int, ...]], ...]:
        """:func:`groups` of a run of part (a), on the run's own sentence and query."""
        return groups(self.swap, self.verb, self.n_counterfactual if self.on_counterfactual(run) else self.n_original, self.query(run))

    def group_weights(self, run: str) -> Float[np.ndarray, "pair layer head group"]:
        """The weights of a run of part (a) summed over each group of :meth:`groups`; they add up to 1 over the groups."""
        weights = self.at_read[run]
        return np.stack([weights[..., list(positions)].sum(-1) for _, positions in self.groups(run)], -1)

    def arrays(self) -> dict[str, np.ndarray]:
        """Every per-pair array by name, for ``np.savez``.

        Returns
        -------
        dict[str, np.ndarray]
            ``keep``, ``translated_original``, ``translated_counterfactual``, ``ld_original``, ``ld_counterfactual``
            (``[pair]``); ``ld``, ``m2``, ``top``, ``role`` (``[pair, patch]``); ``at_m2_<run>`` for the eight runs
            and ``at_verb_original`` / ``at_verb_counterfactual`` (``[pair, layer, head, key]``).

        Examples
        --------
        >>> sorted(blank_grid("C1", "bare", "adj_into_verb", n_pairs=2).arrays())[:4]
        ['at_m2_counterfactual', 'at_m2_original', 'at_m2_swap_layer0', 'at_m2_swap_layer1']
        """
        names = ("keep", "translated_original", "translated_counterfactual", "ld_original", "ld_counterfactual", "ld", "m2", "top", "role")
        return {**{name: np.asarray(getattr(self, name)) for name in names},
                **{f"at_m2_{run}": self.at_read[run] for run in self.runs},
                **{f"at_verb_{run}": self.at_verb[run] for run in UNPATCHED_RUNS}}


def score(pairs: Sequence[Pair], direction: str, runs: AttentionRuns, offset: int = 0, min_kept: int = MIN_KEPT) -> AttentionGrid:
    """The grid from the runs: the translation check, the unpatched values and M2 of the patched runs. No model is run.

    Parameters
    ----------
    pairs : Sequence[Pair]
    direction : str
    runs : AttentionRuns
        From :func:`attention_runs` on the same pairs and direction.
    offset : int
        Recorded in the result.
    min_kept : int

    Returns
    -------
    AttentionGrid
    """
    assert_one_layout(pairs)
    pairs, at, (first, second) = tuple(pairs), pairs[0].layout, sentence_keys(direction)
    forward = direction == VERB_INTO_ADJ
    logits_adjective, logits_verb = (runs.original_logits, runs.counterfactual_logits) if forward else (runs.counterfactual_logits, runs.original_logits)
    before = unpatched_values(pairs, logits_adjective, logits_verb)
    ld_original, ld_counterfactual = getattr(before, f"ld_{first}"), getattr(before, f"ld_{second}")
    read, read_counterfactual = at.m2(first), at.m2(second)
    expected = {ORIGINAL: read, COUNTERFACTUAL: read_counterfactual, **{patch.key: read for patch in runs.patches}}
    assert {run: weights.shape[-1] - 1 for run, weights in runs.at_read.items()} == expected, (expected, {run: w.shape for run, w in runs.at_read.items()})
    assert all(runs.at_verb[run].shape[-1] == at.verb + 1 for run in UNPATCHED_RUNS), at.verb
    scores = score_m2(pairs, direction, runs.patched_logits, ld_original, ld_counterfactual)
    return AttentionGrid(
        contrast=pairs[0].contrast, variant=pairs[0].variant, direction=direction, offset=offset, pairs=pairs, patches=tuple(runs.patches),
        swap=at.swap, verb=at.verb, read=read, read_counterfactual=read_counterfactual,
        n_original=getattr(at, f"n_{first}"), n_counterfactual=getattr(at, f"n_{second}"),
        translated_original=getattr(before, f"translated_{first}"), translated_counterfactual=getattr(before, f"translated_{second}"),
        keep=before.keep, ld_original=ld_original, ld_counterfactual=ld_counterfactual, ld=scores.ld, m2=scores.m2, top=scores.top,
        role=scores.role, at_read=dict(runs.at_read), at_verb=dict(runs.at_verb), min_kept=min_kept)


def attention_grid(bridge: TransformerBridge, contrast_name: str, variant: str = BARE, direction: str = VERB_INTO_ADJ, offset: int = 0,
                   n_pairs: int = N_PAIRS, min_kept: int = MIN_KEPT) -> AttentionGrid:
    """Run one grid: sample the pairs (the residual grid's), run the eight runs, score.

    Parameters
    ----------
    bridge : TransformerBridge
        From ``closuregrid.load_seed``.
    contrast_name, variant, direction : str
    offset : int
    n_pairs : int
    min_kept : int
        With fewer kept pairs the grid is returned not reported; nothing is raised.

    Returns
    -------
    AttentionGrid

    Examples
    --------
    >>> from experiments.exp5.closuregrid import load_seed
    >>> grid = attention_grid(load_seed(42), "C1", "bare", "adj_into_verb")  # under a second on 2 CPU threads  # doctest: +SKIP
    >>> grid.kept_text, [round(float(grid.m2[grid.keep][:, k].mean()), 2) for k in range(3)]  # the shared verb after layers 0 to 2  # doctest: +SKIP
    ('64 of 64 pairs translated', [0.39, 0.22, 0.03])
    """
    pairs = sample_pairs(contrast_name, variant, n_pairs)
    return score(pairs, direction, attention_runs(bridge, pairs, direction, offset), offset, min_kept)


def blank_grid(contrast_name: str, variant: str, direction: str, offset: int = 0, n_pairs: int = N_PAIRS) -> AttentionGrid:
    """A grid of the right shape in which no pair is kept and every weight is uniform: for pages, figures and tests
    without a model.

    Examples
    --------
    >>> grid = blank_grid("C4", "det", "verb_into_adj", n_pairs=3)
    >>> grid.reported, (grid.read, grid.read_counterfactual), grid.at_read["counterfactual"].shape, float(grid.at_read["original"][0, 0, 0].sum())
    (False, (16, 14), (3, 4, 2, 15), 1.0)
    """
    pairs = sample_pairs(contrast_name, variant, n_pairs)
    at, (first, second) = pairs[0].layout, sentence_keys(direction)
    vocab, n_layers, n_heads = len(VOCAB.tokens), len(SITE_LABELS) - 1, 2

    def uniform(query: int) -> np.ndarray:
        return np.full((n_pairs, n_layers, n_heads, query + 1), 1.0 / (query + 1))

    at_read = {ORIGINAL: uniform(at.m2(first)), COUNTERFACTUAL: uniform(at.m2(second)), **{patch.key: uniform(at.m2(first)) for patch in PATCHES}}
    runs = AttentionRuns(PATCHES, np.zeros((n_pairs, 2 * getattr(at, f"n_{first}") + 2, vocab), np.float32),
                         np.zeros((n_pairs, 2 * getattr(at, f"n_{second}") + 2, vocab), np.float32),
                         np.zeros((n_pairs, len(PATCHES), vocab), np.float32), at_read, {run: uniform(at.verb) for run in UNPATCHED_RUNS})
    with np.errstate(divide="ignore", invalid="ignore"):
        return score(pairs, direction, runs, offset)


def saved_grid_difference(grid: AttentionGrid, path: Path) -> float | None:
    """Largest absolute difference, over the kept pairs and the intervened runs, between M2 here and M2 of the same
    cell of the saved residual grid (``<grid>.npz`` of ``run_closure_grids.py``).

    Returns
    -------
    float or None
        None when there is no such file, when it holds other pairs (another number, or another kept mask), or when
        no pair is kept.

    Examples
    --------
    >>> saved_grid_difference(blank_grid("C1", "bare", "adj_into_verb", n_pairs=2), Path("no/such/file.npz")) is None
    True
    """
    if not path.is_file() or not grid.keep.any():
        return None
    with np.load(path) as stored:
        if stored["keep"].shape != grid.keep.shape or not np.array_equal(stored["keep"], grid.keep):
            return None
        positions, labels, saved = stored["positions"].tolist(), stored["site_labels"].tolist(), stored["m2"]
    cells = [(labels.index(patch.site), positions.index({SHARED_VERB: grid.verb, SWAPPED_WORD: grid.swap}[patch.word])) for patch in grid.patches]
    theirs = np.stack([saved[:, site, position] for site, position in cells], 1)
    return float(np.abs(grid.m2[grid.keep] - theirs[grid.keep]).max())


# ----------------------------------------------------------------------------------------------------------------------
# the record
# ----------------------------------------------------------------------------------------------------------------------

def file_stem(name: str) -> str:
    """Stem of a grid's attention files.

    Examples
    --------
    >>> file_stem("C1_bare_adj_into_verb_offset0")
    'attention_C1_bare_adj_into_verb_offset0'
    """
    return f"{PREFIX}_{name}"


def _weights(weights: np.ndarray, keep: np.ndarray, reported: bool, tokens: Sequence[str], named: Sequence[tuple[str, int]],
             grouped: Sequence[tuple[str, tuple[int, ...]]] | None = None) -> dict[str, Any]:
    """The part of a record about one run and one query: statistics of ``[pair, layer, head, key]`` weights over the
    kept pairs, with the heads flattened. ``named`` are the argmax targets (name, position); the last share is
    :data:`ELSEWHERE`."""
    n_keys = weights.shape[-1]
    flat = weights.reshape(len(weights), -1, n_keys).astype(np.float64)  # [pair, head, key]
    mean, std = kept_stats(flat, keep, reported)
    out: dict[str, Any] = {"query": n_keys - 1, "tokens": list(tokens[:n_keys]), "mean": plain(mean, None), "std": plain(std, None)}
    names = [name for name, _ in named] + [ELSEWHERE]
    if reported:
        largest = flat[keep].argmax(-1)  # [kept, head]
        on = [(largest == position).mean(0) for _, position in named]
        shares = np.stack([*on, 1.0 - np.sum(on, 0)], -1)  # [head, target]
        counts = np.stack([np.bincount(largest[:, head], minlength=n_keys) for head in range(largest.shape[1])])  # [head, key]
        most = [{"position": int(row.argmax()), "token": tokens[int(row.argmax())], "share": float(row.max() / len(largest))} for row in counts]
        out["argmax"] = {"names": names, "share": plain(shares, None), "most_often": most}
    else:
        out["argmax"] = {"names": names, "share": None, "most_often": None}
    if grouped is not None:
        summed = np.stack([flat[..., list(positions)].sum(-1) for _, positions in grouped], -1)  # [pair, head, group]
        group_mean, group_std = kept_stats(summed, keep, reported)
        out["groups"] = {"names": [name for name, _ in grouped], "positions": [list(positions) for _, positions in grouped],
                         "mean": plain(group_mean, None), "std": plain(group_std, None)}
    return out


def _checks(grid: AttentionGrid, saved_difference: float | None) -> dict[str, float | None]:
    """What is known by construction, over the kept pairs one by one; None in a grid that is not reported."""
    if not grid.reported:
        return {"weights_sum": None, "groups_sum": None, "m2_vs_saved_grid": None}
    every = [grid.at_read[run] for run in grid.runs] + [grid.at_verb[run] for run in UNPATCHED_RUNS]
    weights_sum = max(float(np.abs(weights[grid.keep].astype(np.float64).sum(-1) - 1.0).max()) for weights in every)
    groups_sum = max(float(np.abs(grid.group_weights(run)[grid.keep].astype(np.float64).sum(-1) - 1.0).max()) for run in grid.runs)
    return {"weights_sum": weights_sum, "groups_sum": groups_sum, "m2_vs_saved_grid": saved_difference}


def record(grid: AttentionGrid, seed: int, saved_difference: float | None = None) -> Record:
    """Everything the page and the figure show of one grid, as JSON types. Numbers are not rounded; a number that
    does not exist (a grid that is not reported) is ``None``.

    Parameters
    ----------
    grid : AttentionGrid
    seed : int
    saved_difference : float, optional
        :func:`saved_grid_difference` against the residual grid on disk.

    Returns
    -------
    Record
        - ``name`` (the residual grid's name), ``seed``, ``contrast``, ``variant``, ``direction``, ``gloss``, ``offset``;
          ``arrays`` and ``figure``, the names of the ``.npz`` and of the PNG next to ``attention.json`` (``figure`` is
          None at an offset other than 0).
        - ``original``, ``counterfactual``: ``"adjective sentence"`` or ``"verb sentence"``.
        - ``n_pairs``, ``n_kept``, ``min_kept``, ``reported``, ``kept_text``.
        - ``layout``: ``swap``, ``verb``, ``n_original``, ``n_counterfactual``, ``read``, ``read_counterfactual``.
        - ``pair0``: ``kept``; ``original`` and ``counterfactual`` with ``tokens`` (index = position);
          ``shared_verb``, ``swapped_verb``, ``adjective``, ``noun``.
        - ``heads``: the labels of the head axis.
        - ``runs``: per run of part (a) ``key``, ``label``, ``sentence`` (``original`` / ``counterfactual``: whose
          positions and tokens it has), ``query`` and ``patch`` (None, or ``word``, ``position``, ``site``).
        - ``m2``: ``roles`` (``config.ROLES``), ``ld_original`` and ``ld_counterfactual`` (``{"mean", "std"}`` of the
          unpatched ``LD``), and ``runs``: per intervened run ``mean``, ``std``, ``verdict`` of M2 at ``read`` and
          ``role_rates`` of the top prediction there.
        - ``at_m2``: per run of part (a) ``query``, ``tokens`` (pair 0's, positions ``0 .. query``), ``mean`` and
          ``std`` (``[head][position]``), ``groups`` (``names``, ``positions``, ``mean``, ``std`` as
          ``[head][group]``; :func:`groups`) and ``argmax`` (``names`` = swapped word / shared verb / elsewhere,
          ``share`` as ``[head][target]``, ``most_often`` per head the position that is most often the largest with
          pair 0's token and its share).
        - ``at_shared_verb``: for ``original`` and ``counterfactual`` the same without ``groups``; the argmax targets
          are the swapped word, the query itself and elsewhere.
        - ``checks``: ``weights_sum`` and ``groups_sum`` (largest distance from 1 of a kept pair's weights over the
          positions ``0 .. query``, and over the groups) and ``m2_vs_saved_grid``.

    Examples
    --------
    >>> rec = record(blank_grid("C1", "bare", "adj_into_verb"), 42)
    >>> rec["name"], rec["figure"], rec["gloss"], rec["reported"], rec["runs"][3]["patch"]
    ('C1_bare_adj_into_verb_offset0', 'attention_C1_bare_adj_into_verb_offset0.png', 'adjective sentence copied into verb sentence', False, {'word': 'shared verb', 'position': 5, 'site': 'Layer 1'})
    >>> rec["at_m2"]["counterfactual"]["tokens"], rec["at_m2"]["original"]["mean"][0][:2], rec["m2"]["runs"]["verb_layer1"]["verdict"]
    (['<bos>', 'iguana', 'who', 'zany', 'dog', 'touches', 'waits', '<sep>', 'zany', 'dog'], [None, None], 'not reported')
    >>> _ = json.dumps(rec, allow_nan=False)  # strict JSON: no NaN
    """
    pair, name = grid.pairs[0], grid_name(grid.contrast, grid.variant, grid.direction, grid.offset)
    tokens = {False: pair.tokens(grid.direction)[0], True: pair.tokens(grid.direction)[1]}
    keep, reported = grid.keep, grid.reported
    by_key = {patch.key: patch for patch in grid.patches}

    def stats(values: np.ndarray) -> dict[str, Any]:
        mean, std = kept_stats(values, keep, reported)
        return {"mean": plain(mean, None), "std": plain(std, None)}

    def patch_of(run: str) -> dict[str, Any] | None:
        if run not in by_key:
            return None
        return {"word": by_key[run].word, "position": {SHARED_VERB: grid.verb, SWAPPED_WORD: grid.swap}[by_key[run].word], "site": by_key[run].site}

    runs = [{"key": run, "label": by_key[run].label if run in by_key else run,
             "sentence": COUNTERFACTUAL if grid.on_counterfactual(run) else ORIGINAL, "query": grid.query(run), "patch": patch_of(run)}
            for run in grid.runs]
    rates = role_rates(grid.role, keep, reported)  # [role, patch]
    m2_runs = {patch.key: {**stats(grid.m2[:, k]), "verdict": verdict(kept_stats(grid.m2[:, k], keep, reported)[0]),
                           "role_rates": plain(rates[:, k], None)} for k, patch in enumerate(grid.patches)}
    targets_m2, targets_verb = ((SWAPPED_WORD, grid.swap), (SHARED_VERB, grid.verb)), ((SWAPPED_WORD, grid.swap), (QUERY, grid.verb))
    return {
        "name": name, "seed": seed, "contrast": grid.contrast, "variant": grid.variant, "direction": grid.direction,
        "gloss": gloss(grid.direction), "offset": grid.offset,
        "figure": f"{file_stem(name)}.png" if grid.offset == MAIN_OFFSET else None, "arrays": f"{file_stem(name)}.npz",
        "original": SENTENCE_NAMES[grid.direction][0], "counterfactual": SENTENCE_NAMES[grid.direction][1],
        "n_pairs": grid.n_pairs, "n_kept": grid.n_kept, "min_kept": grid.min_kept, "reported": reported, "kept_text": grid.kept_text,
        "layout": {"swap": grid.swap, "verb": grid.verb, "n_original": grid.n_original, "n_counterfactual": grid.n_counterfactual,
                   "read": grid.read, "read_counterfactual": grid.read_counterfactual},
        "pair0": {"kept": bool(keep[0]), "original": {"tokens": list(tokens[False])}, "counterfactual": {"tokens": list(tokens[True])},
                  "shared_verb": pair.layout.shared_verb, "swapped_verb": pair.layout.swapped_verb, "adjective": pair.layout.adjective,
                  "noun": pair.layout.noun},
        "heads": list(grid.heads),
        "runs": runs,
        "m2": {"roles": list(ROLES), "ld_original": stats(grid.ld_original), "ld_counterfactual": stats(grid.ld_counterfactual), "runs": m2_runs},
        "at_m2": {run: _weights(grid.at_read[run], keep, reported, tokens[grid.on_counterfactual(run)], targets_m2, grid.groups(run))
                  for run in grid.runs},
        "at_shared_verb": {run: _weights(grid.at_verb[run], keep, reported, tokens[grid.on_counterfactual(run)], targets_verb)
                           for run in UNPATCHED_RUNS},
        "checks": _checks(grid, saved_difference),
    }


def save_arrays(grid: AttentionGrid, path: Path) -> Path:
    """Store the per-pair arrays of a grid.

    Parameters
    ----------
    grid : AttentionGrid
    path : Path
        A compressed ``.npz``. Missing parent folders are created.

    Returns
    -------
    Path
        ``path``. Keys: those of ``AttentionGrid.arrays`` (floats as float32, ``top`` as int16, ``role`` as int8),
        ``runs`` (the eight run keys), ``patches`` (the six, the ``patch`` axis), ``heads``, ``roles``, ``vocab``,
        ``tokens_original`` and ``tokens_counterfactual`` (``[pair, position]``), and the scalars ``swap``, ``verb``,
        ``read``, ``read_counterfactual``, ``offset``.

    Examples
    --------
    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     with np.load(save_arrays(blank_grid("C1", "bare", "adj_into_verb", n_pairs=3), Path(tmp) / "x.npz")) as stored:
    ...         print(stored["at_m2_verb_layer1"].shape, stored["at_m2_original"].dtype, stored["m2"].shape, stored["patches"][1], int(stored["read"]))
    (3, 4, 2, 9) float32 (3, 6) verb_layer1 8
    """
    arrays = {}
    for name, values in grid.arrays().items():
        small = np.int8 if name == "role" else np.int16 if name == "top" else None
        arrays[name] = values.astype(np.float32) if values.dtype.kind == "f" else values.astype(small) if small is not None else values
    arrays["runs"], arrays["patches"] = np.array(grid.runs), np.array([patch.key for patch in grid.patches])
    arrays["heads"], arrays["roles"], arrays["vocab"] = np.array(grid.heads), np.array(ROLES), np.array(VOCAB.tokens)
    arrays["tokens_original"], arrays["tokens_counterfactual"] = np.array(grid.tokens(ORIGINAL)), np.array(grid.tokens(COUNTERFACTUAL))
    for name in ("swap", "verb", "read", "read_counterfactual", "offset"):
        arrays[name] = np.array(getattr(grid, name))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    return path


def write_records(path: Path, seed: int, records: Iterable[Mapping[str, Any]], kind: str = PREFIX) -> Path:
    """Write the records of a seed as one JSON file, one line per grid, in the order of ``gridreport.order``.

    The layout of ``gridreport.write_grids`` (``gridreport.read_grids`` reads it), with ``kind`` naming what the
    records are; numbers are written as they are. Written beside ``path`` first and moved into place in one step.

    Examples
    --------
    >>> import tempfile
    >>> from experiments.exp5.gridreport import read_grids
    >>> records = [record(blank_grid("C1", "bare", direction, n_pairs=2), 42) for direction in ("adj_into_verb", "verb_into_adj")]
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     path = write_records(Path(tmp) / RECORDS_FILE, 42, records)
    ...     print(json.loads(path.read_text())["kind"], list(read_grids(path, 42)))
    attention ['C1_bare_verb_into_adj_offset0', 'C1_bare_adj_into_verb_offset0']
    """
    records = sorted(records, key=order)
    assert all(rec["seed"] == seed for rec in records), (seed, sorted({rec["seed"] for rec in records}))
    head = {"experiment": "exp5", "kind": kind, "seed": seed, "step": STEP, "carries": CARRIES, "partial": PARTIAL, "min_kept": MIN_KEPT,
            "roles": list(ROLES)}
    lines = [f"{json.dumps(rec['name'])}: {json.dumps(rec, allow_nan=False)}" for rec in records]
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".tmp")
    partial.write_text(json.dumps(head, allow_nan=False)[:-1] + ', "grids": {\n' + ",\n".join(lines) + "\n}}\n")
    partial.replace(path)
    return path


# ----------------------------------------------------------------------------------------------------------------------
# the page
# ----------------------------------------------------------------------------------------------------------------------

def _number(value: float | None) -> str:
    """A share or a weight at two decimals, or a dash."""
    return "–" if value is None else f"{value:.2f}"


def heading(rec: Mapping[str, Any]) -> str:
    """The heading of a grid's section.

    Examples
    --------
    >>> heading({"contrast": "C1", "variant": "bare", "direction": "adj_into_verb", "gloss": gloss("adj_into_verb")})
    'C1, bare, adj_into_verb (adjective sentence copied into verb sentence)'
    """
    return f"{rec['contrast']}, {rec['variant']}, {rec['direction']} ({rec['gloss']})"


def m2_table(rec: Mapping[str, Any]) -> str:
    """Part (a), one row per head from layer 0: per run the weight on the swapped word and on the shared verb (mean ±
    std) and, on a second line, the shares of the kept pairs whose largest weight is on the swapped word / on the
    shared verb / elsewhere.

    Examples
    --------
    >>> print(m2_table(record(blank_grid("C1", "bare", "adj_into_verb"), 42)).splitlines()[0])
    | Head | original | counterfactual | shared verb patched after Layer 0 | shared verb patched after Layer 1 | shared verb patched after Layer 2 | swapped word patched after Layer 0 | swapped word patched after Layer 1 | swapped word patched after Layer 2 |
    """
    at, runs = rec["layout"], rec["runs"]
    lines = ["| " + " | ".join(["Head"] + [run["label"] for run in runs]) + " |", "|---" * (len(runs) + 1) + "|"]
    for h, head in enumerate(rec["heads"]):
        row = [head]
        for run in runs:
            block = rec["at_m2"][run["key"]]
            weights = " / ".join(mean_std_text(block["mean"][h][position], block["std"][h][position]) for position in (at["swap"], at["verb"]))
            shares = block["argmax"]["share"]
            row.append(f"{weights}<br>{' / '.join(_number(share) for share in (shares[h] if shares else [None] * 3))}")
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def patched_table(rec: Mapping[str, Any]) -> str:
    """M2 of the six intervened runs at the original's M2 reading position, with the rates of the top prediction.

    Examples
    --------
    >>> print(patched_table(record(blank_grid("C1", "bare", "adj_into_verb"), 42)).splitlines()[2])
    | shared verb patched after Layer 0 | 5 | – | not reported | – / – / – |
    """
    lines = [f"| Run | Patched position | M2 at position {rec['layout']['read']} (mean ± std) | Verdict | Top prediction there: original's word / "
             "counterfactual's word / another word |", "|---|---|---|---|---|"]
    for run in rec["runs"]:
        if run["patch"] is not None:
            scored = rec["m2"]["runs"][run["key"]]
            lines.append(f"| {run['label']} | {run['patch']['position']} | {mean_std_text(scored['mean'], scored['std'])} | {scored['verdict']} | "
                         f"{' / '.join(_number(rate) for rate in scored['role_rates'])} |")
    return "\n".join(lines)


def verb_table(rec: Mapping[str, Any]) -> str:
    """Part (b), one row per head: the weight from the shared verb on every position ``0 .. shared verb`` (first line
    the original, second line the counterfactual; mean ± std), and the shares of the kept pairs whose largest weight
    is on the swapped word / on the query itself / elsewhere.

    Examples
    --------
    >>> print(verb_table(record(blank_grid("C1", "bare", "adj_into_verb"), 42)).splitlines()[0])
    | Head | 0 `<bos>` | 1 `iguana` | 2 `who` | 3 `kicks` / `zany` (swapped word) | 4 `dog` | 5 `touches` (shared verb, the query) | Largest weight on swapped word / query / elsewhere |
    """
    at, blocks = rec["layout"], [rec["at_shared_verb"][run] for run in UNPATCHED_RUNS]
    head = ["Head"]
    for position, (first, second) in enumerate(zip(blocks[0]["tokens"], blocks[1]["tokens"])):
        words = f"`{first}`" if first == second else f"`{first}` / `{second}`"
        role = " (swapped word)" if position == at["swap"] else " (shared verb, the query)" if position == at["verb"] else ""
        head.append(f"{position} {words}{role}")
    head.append("Largest weight on " + " / ".join(blocks[0]["argmax"]["names"]))
    lines = ["| " + " | ".join(head) + " |", "|---" * len(head) + "|"]
    for h, name in enumerate(rec["heads"]):
        row = [name] + ["<br>".join(mean_std_text(block["mean"][h][position], block["std"][h][position]) for block in blocks)
                        for position in range(len(blocks[0]["tokens"]))]
        row.append("<br>".join(" / ".join(_number(share) for share in (block["argmax"]["share"][h] if block["argmax"]["share"] else [None] * 3))
                               for block in blocks))
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def grid_section(rec: Mapping[str, Any]) -> str:
    """The section of one grid: what was run, the table of part (a), M2 of the intervened runs, the table of part (b)
    and the figure. A grid that is not reported has its kept count and no numbers.

    Examples
    --------
    >>> print(grid_section(record(blank_grid("C1", "bare", "adj_into_verb"), 42)))
    ### C1, bare, adj_into_verb (adjective sentence copied into verb sentence)
    <BLANKLINE>
    0 of 64 pairs translated: fewer than 16, not reported.
    """
    lines = [f"### {heading(rec)}", ""]
    if not rec["reported"]:
        return "\n".join(lines + [f"{rec['kept_text']}: fewer than {rec['min_kept']}, not reported."])
    at, pair = rec["layout"], rec["pair0"]
    original, counterfactual = pair["original"]["tokens"], pair["counterfactual"]["tokens"]
    lines += [
        f"{rec['kept_text']}. Original: {rec['original']}; counterfactual: {rec['counterfactual']}. Pair 0:", "",
        f"- original: `{' '.join(original)}`", f"- counterfactual: `{' '.join(counterfactual)}`", "",
        f"The swapped word is at position {at['swap']} (`{original[at['swap']]}` in the original, `{counterfactual[at['swap']]}` in the "
        f"counterfactual) and the shared verb at position {at['verb']} (`{original[at['verb']]}`). The M2 reading position is {at['read']} in the "
        f"original and {at['read_counterfactual']} in the counterfactual; both hold the noun `{pair['noun']}`.", "",
        f"**(a) Attention from the M2 reading position.** Each cell: the attention weight on the swapped word / on the shared verb (mean ± "
        "standard deviation over the kept pairs); under it the share of the kept pairs whose largest weight is on the swapped word / on the "
        "shared verb / elsewhere. The counterfactual is queried at its own M2 reading position, every other run at the original's.", "",
        m2_table(rec), "",
        f"M2 of the intervened runs (`logit({pair['swapped_verb']}) − logit({pair['shared_verb']})` in pair 0, normalized; 0 = original, 1 = "
        "counterfactual):", "", patched_table(rec), "",
        f"**(b) Attention from the shared verb** (position {at['verb']}, the same in both sentences), unpatched. Each cell: the weight in the "
        "original and, under it, in the counterfactual (mean ± standard deviation over the kept pairs). The last column is the share of the kept "
        "pairs whose largest weight is on the swapped word / on the shared verb itself / elsewhere, in the same two lines.", "",
        verb_table(rec)]
    if rec["figure"]:
        lines += ["", f"![attention, {heading(rec)}]({rec['figure']})"]
    return "\n".join(lines)


def checks_table(records: Sequence[Mapping[str, Any]]) -> str:
    """The construction checks of every reported grid, every offset.

    Examples
    --------
    >>> print(checks_table([record(blank_grid("C1", "bare", "adj_into_verb"), 42)]))
    | Grid | Largest distance from 1 of the weights over positions 0 to the query | The same over the groups | Largest difference of M2 from the saved residual grid |
    |---|---|---|---|
    | C1_bare_adj_into_verb_offset0 | not reported | not reported | not reported |
    """
    def text(value: float | None, missing: str) -> str:
        return missing if value is None else f"{value:.1e}"

    lines = ["| Grid | Largest distance from 1 of the weights over positions 0 to the query | The same over the groups | Largest difference of M2 "
             "from the saved residual grid |", "|---|---|---|---|"]
    for rec in records:
        checks = rec["checks"]
        missing = "no saved grid of the same pairs" if rec["reported"] else "not reported"
        lines.append(f"| {rec['name']} | {text(checks['weights_sum'], 'not reported')} | {text(checks['groups_sum'], 'not reported')} | "
                     f"{text(checks['m2_vs_saved_grid'], missing)} |")
    return "\n".join(lines)


def page(records: Iterable[Mapping[str, Any]], seed: int, main_offset: int = MAIN_OFFSET) -> str:
    """The page of a seed, from the records alone: the grids of the main offset one by one, then the checks of every grid.

    Examples
    --------
    >>> print(page([record(blank_grid("C1", "bare", "adj_into_verb"), 42)], 42).splitlines()[0])
    # Experiment 5, seed 42: attention from the M2 reading position and from the shared verb
    """
    records = sorted(records, key=order)
    lines = [f"# Experiment 5, seed {seed}: attention from the M2 reading position and from the shared verb", "",
             "Written by `run_attention.py` from `attention.json`. The M2 reading position is the head-final position that holds the relative "
             "clause's noun, where M2 (`logit(swapped verb) − logit(shared verb)`, normalized) is read. An intervened run is the original with "
             "the counterfactual's residual stream written at one head-initial position after one layer, as in a cell of the residual grid. "
             f"Statistics are over the kept pairs (both sentences translated); a grid with fewer than {MIN_KEPT} kept pairs is not reported. "
             f"Offset {main_offset} only; the other offsets are in `attention.json`.", "",
             f"## Grids at offset {main_offset}", ""]
    for rec in records:
        if rec["offset"] == main_offset:
            lines += [grid_section(rec), ""]
    lines += ["## Checks, every grid", "",
              "The weights from a query over the positions 0 to the query add up to 1, and so do the groups of positions. M2 of an intervened "
              "run is the cell of the saved residual grid at the same position and site.", "", checks_table(records)]
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------------------------------------------------
# the figure
# ----------------------------------------------------------------------------------------------------------------------

def title(rec: Mapping[str, Any]) -> str:
    """The title of a grid's figure: what was run, how many pairs are kept, and what is measured where.

    Examples
    --------
    >>> print(title(record(blank_grid("C1", "bare", "adj_into_verb"), 42)))
    Attention, seed 42, C1, bare, adj_into_verb (adjective sentence copied into verb sentence), offset 0: 0 of 64 pairs translated
    Mean attention weight over the kept pairs, from the M2 reading position (the head-final noun "dog": position 8 of the original, 9 of the counterfactual) to each position
    """
    at = rec["layout"]
    return (f"Attention, seed {rec['seed']}, {heading(rec)}, offset {rec['offset']}: {rec['kept_text']}\n"
            f"Mean attention weight over the kept pairs, from the M2 reading position (the head-final noun \"{rec['pair0']['noun']}\": position "
            f"{at['read']} of the original, {at['read_counterfactual']} of the counterfactual) to each position")


def compact_rows(rec: Mapping[str, Any], layers: Sequence[int] = COMPACT_LAYERS) -> list[tuple[str, int, int]]:
    """The rows of the compact panel, from the top: ``(label, head index, position)`` for each head of ``layers`` on
    the swapped word and on the shared verb.

    Examples
    --------
    >>> compact_rows({"heads": list(head_labels(4, 2)), "layout": {"swap": 3, "verb": 5}})[:3]
    [('L2H0 on the swapped word', 4, 3), ('L2H0 on the shared verb', 4, 5), ('L2H1 on the swapped word', 5, 3)]
    """
    at = rec["layout"]
    return [(f"{head} on the {word}", h, position) for h, head in enumerate(rec["heads"]) if int(head[1:head.index("H")]) in layers
            for word, position in ((SWAPPED_WORD, at["swap"]), (SHARED_VERB, at["verb"]))]


def draw(rec: Mapping[str, Any], path: Path) -> Path:
    """Draw the figure of a grid from its record and save it as a PNG.

    Three panels, top to bottom. The first two are heat maps of part (a) for the original and for the counterfactual:
    rows are the heads (layer 0 at the bottom, as the sites of the residual grids), columns the positions 0 to the
    run's own M2 reading position with pair 0's token under each; the swapped word, the shared verb and the query
    are named above the columns and bold below. The third panel has, for the heads of layers 2 and 3, the weight on
    the swapped word and on the shared verb in all eight runs, with M2 of each intervened run under its column. A cell
    is the mean weight over the kept pairs; the colour is the same value on one sequential scale from 0 to 1 (the
    palette of ``residualpatching.heatmap``). A grid that is not reported has grey panels that state the kept count.

    Parameters
    ----------
    rec : Mapping[str, Any]
        From :func:`record`.
    path : Path

    Returns
    -------
    Path
        ``path``.

    Examples
    --------
    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     draw(record(blank_grid("C1", "bare", "adj_into_verb"), 42), Path(tmp) / "blank.png").name
    'blank.png'
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    at, heads, reported = rec["layout"], rec["heads"], rec["reported"]
    cmap = LinearSegmentedColormap.from_list("seq", list(COLOURS))
    rows = compact_rows(rec)
    widest = max(at["read"], at["read_counterfactual"]) + 1
    width = max(11.5, 0.72 * widest + 2.6)
    heights = [len(heads) * 0.36 + 1.0, len(heads) * 0.36 + 1.0, len(rows) * 0.36 + 1.2]
    fig, axes = plt.subplots(3, 1, figsize=(width, sum(heights) + 1.0), layout="constrained", facecolor="white",
                             gridspec_kw={"height_ratios": heights})

    def cells(ax: Any, values: np.ndarray) -> None:  # the heat map and the number in every cell; row 0 is drawn at the bottom
        ax.imshow(np.nan_to_num(values), cmap=cmap, vmin=0, vmax=1, aspect="auto", origin="lower")
        n_rows, n_columns = values.shape
        if reported:
            for row in range(n_rows):
                for column in range(n_columns):
                    value = values[row, column]
                    ax.text(column, row, cell_text(value), ha="center", va="center", fontsize=7, color="white" if value > WHITE_TEXT_ABOVE else "black")
        else:
            ax.axvspan(-0.5, n_columns - 0.5, color=GREY, zorder=2)
            ax.text((n_columns - 1) / 2, (n_rows - 1) / 2, f"{rec['kept_text']}\nfewer than {rec['min_kept']}: not reported", ha="center",
                    va="center", fontsize=9, color="black", zorder=3, linespacing=1.5)
        ax.set_xlim(-0.5, n_columns - 0.5)
        ax.set_ylim(-0.5, n_rows - 0.5)
        ax.tick_params(length=0)
        for edge in ax.spines.values():
            edge.set_visible(False)

    def array(nested: Any) -> np.ndarray:
        return np.array([[np.nan if value is None else value for value in row] for row in nested], dtype=float)

    for ax, run in zip(axes[:2], UNPATCHED_RUNS):
        block, query = rec["at_m2"][run], rec["at_m2"][run]["query"]
        cells(ax, array(block["mean"]))
        ax.set_xticks(range(query + 1))
        ax.set_xticklabels([f"{position}\n{token}" for position, token in enumerate(block["tokens"])], fontsize=7)
        marked = {at["swap"]: "swapped word", at["verb"]: "shared verb", query: "query"}
        for position in marked:
            ax.get_xticklabels()[position].set_fontweight("bold")
        marks = ax.secondary_xaxis("top")
        marks.set_xticks(list(marked))
        marks.set_xticklabels(list(marked.values()), fontsize=7, fontstyle="italic")
        marks.tick_params(length=0, pad=2)
        for edge in marks.spines.values():
            edge.set_visible(False)
        ax.set_yticks(range(len(heads)))
        ax.set_yticklabels(heads, fontsize=8)
        ax.set_ylabel("Head (layer, head)", fontsize=9, color="black")
        ax.set_xlabel(f"Position attended to, with pair 0's token ({rec[run]})", fontsize=9, color="black")
        ax.set_title(f"{run.capitalize()} ({rec[run]}), unpatched: attention from position {query} to each position", fontsize=9, color="black",
                     pad=17.0)

    ax = axes[2]
    values = np.array([[np.nan if rec["at_m2"][run["key"]]["mean"][h][position] is None else rec["at_m2"][run["key"]]["mean"][h][position]
                        for run in rec["runs"]] for _, h, position in reversed(rows)], dtype=float)  # the first row of ``rows`` on top
    cells(ax, values)
    labels = []
    for run in rec["runs"]:
        if run["patch"] is None:
            labels.append(f"{run['key']}\nunpatched\nM2 = {0 if run['key'] == ORIGINAL else 1}\nby definition")
        else:
            scored = rec["m2"]["runs"][run["key"]]["mean"]
            labels.append(f"{run['patch']['word']}\n(position {run['patch']['position']})\npatched after {run['patch']['site']}\n"
                          f"M2 = {'–' if scored is None else cell_text(scored)}")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([label for label, _, _ in reversed(rows)], fontsize=8)
    ax.set_xlabel(f"Run (the counterfactual is queried at its own M2 reading position, position {at['read_counterfactual']}; every other run at "
                  f"position {at['read']} of the original)", fontsize=9, color="black")
    ax.set_ylabel("Head and position attended to", fontsize=9, color="black")
    ax.set_title("Layer 2 and layer 3 heads in all eight runs: attention from the M2 reading position to the swapped word and to the shared verb",
                 fontsize=9, color="black")
    bar = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1)), ax=axes.tolist(), fraction=0.02, pad=0.01,
                       ticks=[0.0, 0.25, 0.5, 0.75, 1.0])
    bar.ax.tick_params(length=2, labelsize=7)
    bar.set_label("Attention weight (mean over the kept pairs)", fontsize=8, color="black")
    bar.outline.set_visible(False)
    fig.suptitle(title(rec), fontsize=9.5, color="black", linespacing=1.35)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=PNG_DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path
