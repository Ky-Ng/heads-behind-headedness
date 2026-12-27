"""The residual-stream grid of Experiment 5: one counterfactual cell written into the original run, scored by M2, M1,
the control M0 and, for the record, the relativizer measurement.

For one model, contrast, variant, direction and position offset, :func:`closure_grid`

a. checks the translation of both sentences of every pair at that offset (top prediction at ``<sep>`` and at every
   head-final position but the last, given the correct prefix);
b. reads the unpatched values of the measurements;
c. for each of the five sites (embedding output, output of layers 0 to 3) and each head-initial position from 1 to
   the shared verb, writes the counterfactual run's residual stream into the original run at that position and site
   and recomputes the rest (one forward pass of all pairs per cell);
d. computes, per pair and cell, M2, the raw difference in the original's favour, the top prediction at the M2 position
   with its role, the control M0, the relativizer measurement, and M1 where the contrast reports it;
e. takes the mean and the population standard deviation over the kept pairs, and a verdict per cell of M2 and M1.

The measurements (``README.md``, section "Measurements"; ``contrasts.Layout`` has the positions). Each is normalized as
``(patched - original) / (counterfactual - original)``: the patched run and the original are read at the original's
position, the counterfactual at its own position. 0 = the original's value, 1 = the counterfactual's.

- **M2**, primary: ``LD = logit(swapped verb) - logit(shared verb)`` where the relative clause's noun has just been
  written and its verb comes next: position ``n + 1 + j`` of the adjective sentence (the shared verb is due) and
  ``n + j`` of the verb sentence (the swapped verb is due). The two sentences are aligned by the noun, not by the
  number of head-final words. A known limit: in ``verb_into_adj`` the swapped verb does not occur in the original (the
  adjective sentence), so a patch has to bring the identity of that verb as well as the clause decision, and a cell at
  the shared verb that does not carry there does not show that the translation leaves the shared verb's position
  unused. ``adj_into_verb``, where both verbs are in the original, is the cleaner direction for the shared verb's column.
  The swapped word's own column mixes the clause decision with the identity of the swapped word. (A patch at the
  shared verb does move the swapped verb's logit in ``verb_into_adj``; the README's section "Results" has the numbers.)
- **M0**, a control that the patch works: ``LD = logit(noun) - logit(adjective)`` at position ``n + j - 1`` of each
  sentence, where the first head-final word on which the two translations differ is predicted. Expected near 1 at the
  swapped word at the embedding and after layer 0, and near 0 at the shared verb at every site. At the swapped word it
  falls in the upper layers and is 0 after layer 3 by construction. It has no part in the reading of the shared verb.
- **M1**: ``D = log P(any verb) - log P(any determiner, adjective or noun)`` of the next word at the shared verb.
- **The relativizer measurement** (``mrel``), the first design's M2, for the record only:
  ``LD = logit(relativizer) - logit(shared verb)`` at position ``n + 1 + j`` of each sentence. There the two
  sentences have already been given different head-final words and are one word out of step, so no head-initial
  patch can bring it near 1. It gets no verdict.

The two sentences of a pair can differ in length (by one word in C4, C5, the trained contrasts and, in the ``det``
variant, C1 to C3), so ``residualpatching.patch.patch_grid`` does not apply; :func:`patch_runs` builds on
``residualpatching.patch.run_patched``, which only needs the patched position to exist in both runs.

Import-only. Arrays indexed ``[pair, site, position]`` have the pairs in sampler order, the sites bottom to top
(``config.SITE_LABELS``) and the patched positions ``1 .. shared verb`` (``ClosureGrid.positions``; index ``q - 1``
is position ``q``).
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
from jaxtyping import Bool, Float, Int

from experiments.exp5.config import (
    BARE, CARRIES, DIRECTIONS, M1_CONTRASTS, MIN_KEPT, N_PAIRS, NOT_REPORTED, OTHER_MAX_WORDS, OTHER_MIN_SHARE, OTHER_TAGS,
    PARTIAL, ROLES, SITE_LABELS, STEP, VERB_INTO_ADJ, VERDICTS,
)
from experiments.exp5.pairs import Pair, assert_one_layout, sample_pairs
from grammar.lexicon import ADJECTIVES, DETERMINERS, NOUNS, RELATIVIZERS, V_DP_VERBS, V_IN_VERBS
from grammar.linearise import SentencePair
from grammar.vocab import VOCAB, sequence
from residualpatching.model import checkpoint_dir, hub_checkpoint, load_bridge, position_ids
from residualpatching.patch import run_patched
from residualpatching.sites import residual_sites

if TYPE_CHECKING:  # imported lazily elsewhere: importing transformer_lens takes several seconds
    from transformer_lens import TransformerBridge

VERB_IDS: tuple[int, ...] = tuple(VOCAB.encode([form for forms in (*V_DP_VERBS, *V_IN_VERBS) for form in forms]))
"""Token ids of every verb of the lexicon, both classes and both numbers: the class "any verb" of M1."""

RELATIVIZER_IDS: tuple[int, ...] = tuple(VOCAB.encode(list(RELATIVIZERS)))
"""Token ids of the relativizers of the lexicon: the tag ``relativizer`` of a top prediction that is another word."""

NOMINAL_IDS: tuple[int, ...] = tuple(VOCAB.encode(
    [form for forms in NOUNS for form in forms] + list(ADJECTIVES) + sorted({d for ds in DETERMINERS.values() for d in ds})))
"""Token ids of every noun (both numbers), adjective and determiner (both numbers): the class "any determiner,
adjective or noun" of M1."""


def load_seed(seed: int) -> TransformerBridge:
    """The model of a training seed at ``config.STEP`` as a bridge: seed 42 from ``residualpatching.model.checkpoint_dir``,
    the others from the Hub cache (``residualpatching.model.hub_checkpoint``).

    Examples
    --------
    >>> load_seed(43).cfg.n_layers  # doctest: +SKIP
    4
    """
    return load_bridge(checkpoint_dir() if seed == 42 else hub_checkpoint(seed, STEP))


def encode(sentences: Sequence[SentencePair]) -> Int[np.ndarray, "pair seq"]:
    """Token ids of sentences of one length, as ``<bos> head-initial <sep> head-final``.

    Examples
    --------
    >>> pairs = sample_pairs("C1", n_pairs=2)
    >>> encode([pair.verb for pair in pairs]).shape
    (2, 14)
    """
    return np.array([VOCAB.encode(sequence(sentence.head_initial, sentence.head_final)) for sentence in sentences])


def translated(logits: Float[np.ndarray, "pair seq vocab"], ids: Int[np.ndarray, "pair seq"], n_words: int) -> Bool[np.ndarray, " pair"]:
    """Which sentences the unpatched run translates: the top prediction at ``<sep>`` and at every head-final position
    but the last is the next token of the sequence.

    Parameters
    ----------
    logits : Float[np.ndarray, "pair seq vocab"]
    ids : Int[np.ndarray, "pair seq"]
    n_words : int
        Head-initial words; ``<sep>`` is position ``n_words + 1``.

    Returns
    -------
    Bool[np.ndarray, " pair"]

    Examples
    --------
    >>> ids = np.array([[1, 5, 2, 5]])  # <bos> cat <sep> cat
    >>> right, wrong = np.zeros((1, 4, 6)), np.zeros((1, 4, 6))
    >>> right[0, 2, 5], wrong[0, 2, 4] = 1.0, 1.0
    >>> translated(right, ids, 1).tolist(), translated(wrong, ids, 1).tolist()
    ([True], [False])
    """
    positions = np.arange(n_words + 1, ids.shape[1] - 1)
    return (logits[:, positions].argmax(-1) == ids[:, positions + 1]).all(1)


def class_log_odds(logits: Float[np.ndarray, "*run vocab"]) -> Float[np.ndarray, "*run"]:
    """M1's metric ``D = log P(any verb) - log P(any determiner, adjective or noun)`` of a next-token distribution.

    The probability of a class is the sum over its tokens (:data:`VERB_IDS`, :data:`NOMINAL_IDS`); the normaliser
    of the softmax cancels in the difference.

    Examples
    --------
    >>> logits = np.zeros(len(VOCAB.tokens)); logits[VERB_IDS[0]] = 50.0
    >>> round(float(class_log_odds(logits)), 2), round(float(class_log_odds(np.zeros(len(VOCAB.tokens)))), 2)  # log(104 / 83) with flat logits
    (45.58, 0.23)
    """
    logits = np.asarray(logits, dtype=np.float64)

    def log_sum(ids: tuple[int, ...]) -> np.ndarray:
        chosen = logits[..., list(ids)]
        top = chosen.max(-1, keepdims=True)
        return top[..., 0] + np.log(np.exp(chosen - top).sum(-1))

    return log_sum(VERB_IDS) - log_sum(NOMINAL_IDS)


def normalized(patched: Float[np.ndarray, "pair *cell"], original: Float[np.ndarray, " pair"],
               counterfactual: Float[np.ndarray, " pair"]) -> Float[np.ndarray, "pair *cell"]:
    """``(patched - original) / (counterfactual - original)`` per pair: 0 = the original's value, 1 = the counterfactual's.

    Examples
    --------
    >>> normalized(np.array([[-10.0, 0.0, 10.0]]), np.array([-10.0]), np.array([10.0])).tolist()
    [[0.0, 0.5, 1.0]]
    """
    shape = (len(original), *([1] * (patched.ndim - 1)))
    with np.errstate(divide="ignore", invalid="ignore"):
        return (patched - original.reshape(shape)) / (counterfactual - original).reshape(shape)


def verdict(mean: float) -> str:
    """The verdict of a cell from its mean over the kept pairs.

    Returns
    -------
    str
        ``"carries"`` (at least ``config.CARRIES``), ``"partial"`` (at least ``config.PARTIAL``), ``"none"``, or
        ``"not reported"`` for NaN.

    Examples
    --------
    >>> [verdict(value) for value in (0.5, 0.49, 0.2, 0.19, -0.3, float("nan"))]
    ['carries', 'partial', 'partial', 'none', 'none', 'not reported']
    """
    if np.isnan(mean):
        return NOT_REPORTED
    return VERDICTS[0] if mean >= CARRIES else VERDICTS[1] if mean >= PARTIAL else VERDICTS[2]


@dataclass(frozen=True)
class PatchedRuns:
    """The two unpatched runs of a batch of pairs and every patched run, read at a few positions.

    Parameters
    ----------
    sites : tuple[str, ...]
        Hook names of the patched sites, bottom to top (``residualpatching.sites.residual_sites``).
    positions : tuple[int, ...]
        The patched positions.
    read_positions : tuple[int, ...]
        The positions of the original whose logits are kept from the patched runs.
    original_logits : Float[np.ndarray, "pair seq_original vocab"]
    counterfactual_logits : Float[np.ndarray, "pair seq_counterfactual vocab"]
        Logits of the unpatched runs, every position.
    logits : Float[np.ndarray, "pair site position read vocab"]
        ``logits[i, s, p, r]``: logits at ``read_positions[r]`` of pair ``i``'s original run with the counterfactual's
        residual stream written at ``sites[s]`` and ``positions[p]``.
    """

    sites: tuple[str, ...]
    positions: tuple[int, ...]
    read_positions: tuple[int, ...]
    original_logits: np.ndarray
    counterfactual_logits: np.ndarray
    logits: np.ndarray


@torch.no_grad()
def patch_runs(bridge: TransformerBridge, ids_original: Int[np.ndarray, "pair seq_original"],
               ids_counterfactual: Int[np.ndarray, "pair seq_counterfactual"], positions: Sequence[int],
               read_positions: Sequence[int], offset: int = 0) -> PatchedRuns:
    """Patch every residual-stream site at each of the given positions, one cell per forward pass of all pairs.

    The original and the counterfactual may differ in length; a patched position must exist in both and holds the
    same absolute position (``position + offset``) in both runs.

    Parameters
    ----------
    bridge : TransformerBridge
        From ``residualpatching.model.load_bridge`` (:func:`load_seed`).
    ids_original, ids_counterfactual : Int[np.ndarray, "pair seq"]
        Token ids; each batch has one length (:func:`encode`).
    positions : Sequence[int]
        Positions at which the counterfactual's stream is written into the original.
    read_positions : Sequence[int]
        Positions of the original whose patched logits are kept; none before a patched position is of use.
    offset : int
        Position offset of every run (``residualpatching.model.position_ids``).

    Returns
    -------
    PatchedRuns

    Examples
    --------
    Patching a run with itself changes nothing.

    >>> bridge, ids = load_seed(42), encode([pair.verb for pair in sample_pairs("C1", n_pairs=2)])  # doctest: +SKIP
    >>> runs = patch_runs(bridge, ids, ids, positions=(1, 5), read_positions=(9,))  # doctest: +SKIP
    >>> runs.logits.shape, bool(np.abs(runs.logits - runs.original_logits[:, None, None, [9]]).max() < 1e-4)  # doctest: +SKIP
    ((2, 5, 2, 1, 271), True)
    """
    device = next(bridge.parameters()).device
    original = torch.as_tensor(np.asarray(ids_original), device=device)
    counterfactual = torch.as_tensor(np.asarray(ids_counterfactual), device=device)
    assert len(original) == len(counterfactual), (original.shape, counterfactual.shape)
    assert max(positions) < min(original.shape[1], counterfactual.shape[1]), (positions, original.shape, counterfactual.shape)
    assert max(read_positions) < original.shape[1], (read_positions, original.shape)
    sites = residual_sites(bridge.cfg.n_layers)
    original_logits = bridge(original, **position_ids(original, offset))
    counterfactual_logits, cache = bridge.run_with_cache(counterfactual, names_filter=lambda name: name in sites,
                                                         **position_ids(counterfactual, offset))
    n_pairs, reads = len(original), list(read_positions)
    logits = np.empty((n_pairs, len(sites), len(positions), len(reads), original_logits.shape[-1]), dtype=np.float32)
    for s, site in enumerate(sites):
        for p, position in enumerate(positions):
            where = torch.full((n_pairs,), position, device=device, dtype=torch.long)
            patched = run_patched(bridge, original, site, where, cache[site][:, position], offset)
            logits[:, s, p] = patched[:, reads, :].float().cpu().numpy()
    return PatchedRuns(sites, tuple(positions), tuple(read_positions), original_logits.float().cpu().numpy(),
                       counterfactual_logits.float().cpu().numpy(), logits)


@dataclass(frozen=True)
class Unpatched:
    """The translation check and the unpatched measurements of the pairs of one contrast and variant at one offset.

    Every array is ``[pair]``, in sampler order, for all pairs (kept or not).

    Parameters
    ----------
    translated_adjective, translated_verb : Bool[np.ndarray, " pair"]
        Whether the model translates the adjective sentence / the verb sentence (:func:`translated`).
    ld_adjective, ld_verb : Float[np.ndarray, " pair"]
        M2's ``LD = logit(swapped verb) - logit(shared verb)`` at the M2 position of each sentence, where the relative
        clause's noun has just been written: negative in the adjective sentence (the shared verb is due), positive in
        the verb sentence (the swapped verb is due).
    ld0_adjective, ld0_verb : Float[np.ndarray, " pair"]
        M0's ``LD = logit(noun) - logit(adjective)`` at the position of each sentence that predicts head-final word
        ``j - 2``: negative in the adjective sentence (the adjective is due), positive in the verb sentence (the noun).
    ldrel_adjective, ldrel_verb : Float[np.ndarray, " pair"]
        The relativizer measurement's ``LD = logit(relativizer) - logit(shared verb)`` at the position of each sentence
        that predicts head-final word ``j``: negative in the adjective sentence, positive in the verb sentence.
    d_adjective, d_verb : Float[np.ndarray, " pair"]
        M1's ``D`` (:func:`class_log_odds`) at the shared verb in each sentence, for every contrast (also those that
        do not report M1).

    Examples
    --------
    >>> u = unpatched(load_seed(42), sample_pairs("C1"))  # doctest: +SKIP
    >>> int(u.keep.sum()), bool((u.ld_adjective < 0).all() and (u.ld_verb > 0).all())  # doctest: +SKIP
    (64, True)
    >>> round(float(u.ld_adjective.mean()), 1), round(float(u.ld_verb.mean()), 1)  # doctest: +SKIP
    (-15.9, 15.8)
    """

    translated_adjective: np.ndarray
    translated_verb: np.ndarray
    ld_adjective: np.ndarray
    ld_verb: np.ndarray
    ld0_adjective: np.ndarray
    ld0_verb: np.ndarray
    ldrel_adjective: np.ndarray
    ldrel_verb: np.ndarray
    d_adjective: np.ndarray
    d_verb: np.ndarray

    @property
    def keep(self) -> Bool[np.ndarray, " pair"]:
        """Pairs with both sentences translated."""
        return self.translated_adjective & self.translated_verb


@dataclass(frozen=True)
class TokenIds:
    """Per pair, the token ids of the words the measurements are about; every array is ``[pair]``.

    Parameters
    ----------
    shared, swapped : Int[np.ndarray, " pair"]
        The shared verb and the swapped verb: the two tokens of M2.
    noun, adjective : Int[np.ndarray, " pair"]
        The relative clause's noun and the adjective: the two tokens of M0.
    relativizer : Int[np.ndarray, " pair"]
        The relativizer of the relativizer measurement.
    """

    shared: np.ndarray
    swapped: np.ndarray
    noun: np.ndarray
    adjective: np.ndarray
    relativizer: np.ndarray


def token_ids(pairs: Sequence[Pair]) -> TokenIds:
    """Per pair, the token ids of the shared verb, the swapped verb, the noun, the adjective and the relativizer.

    Examples
    --------
    >>> ids = token_ids(sample_pairs("C1", n_pairs=2))
    >>> VOCAB.decode([int(ids.shared[0]), int(ids.swapped[0]), int(ids.noun[0]), int(ids.adjective[0]), int(ids.relativizer[0])])
    ['touches', 'kicks', 'dog', 'zany', 'who']
    """
    def ids(name: str) -> np.ndarray:
        return np.array([VOCAB.id(getattr(pair.layout, name)) for pair in pairs])

    return TokenIds(ids("shared_verb"), ids("swapped_verb"), ids("noun"), ids("adjective"), ids("relativizer"))


def logit_difference(logits: Float[np.ndarray, "pair *cell vocab"], plus: Int[np.ndarray, " pair"],
                     minus: Int[np.ndarray, " pair"]) -> Float[np.ndarray, "pair *cell"]:
    """``logit(plus) - logit(minus)`` per pair, with each pair's own two tokens, for any number of cell axes.

    Examples
    --------
    >>> logits = np.arange(12.0).reshape(2, 2, 3)  # two pairs, two cells, a vocabulary of three
    >>> logit_difference(logits, np.array([2, 0]), np.array([0, 1])).tolist()
    [[2.0, 2.0], [-1.0, -1.0]]
    """
    def token(ids: np.ndarray) -> np.ndarray:
        return np.take_along_axis(logits, ids.reshape(-1, *([1] * (logits.ndim - 1))), -1)[..., 0].astype(np.float64)

    return token(plus) - token(minus)


def unpatched_values(pairs: Sequence[Pair], logits_adjective: Float[np.ndarray, "pair seq_adjective vocab"],
                     logits_verb: Float[np.ndarray, "pair seq_verb vocab"]) -> Unpatched:
    """The translation check and the unpatched measurements from the logits of the two unpatched runs.

    Parameters
    ----------
    pairs : Sequence[Pair]
        Of one contrast and variant.
    logits_adjective, logits_verb : Float[np.ndarray, "pair seq vocab"]
        Logits of the unpatched runs on the adjective sentences and on the verb sentences.

    Returns
    -------
    Unpatched
    """
    at, ids = pairs[0].layout, token_ids(pairs)
    ids_adjective, ids_verb = encode([pair.adjective for pair in pairs]), encode([pair.verb for pair in pairs])
    return Unpatched(
        translated(logits_adjective, ids_adjective, at.n_adjective), translated(logits_verb, ids_verb, at.n_verb),
        logit_difference(logits_adjective[:, at.m2_adjective], ids.swapped, ids.shared),
        logit_difference(logits_verb[:, at.m2_verb], ids.swapped, ids.shared),
        logit_difference(logits_adjective[:, at.m0_adjective], ids.noun, ids.adjective),
        logit_difference(logits_verb[:, at.m0_verb], ids.noun, ids.adjective),
        logit_difference(logits_adjective[:, at.rel_adjective], ids.relativizer, ids.shared),
        logit_difference(logits_verb[:, at.rel_verb], ids.relativizer, ids.shared),
        class_log_odds(logits_adjective[:, at.verb]), class_log_odds(logits_verb[:, at.verb]))


@torch.no_grad()
def unpatched(bridge: TransformerBridge, pairs: Sequence[Pair], offset: int = 0) -> Unpatched:
    """Run both sentences of every pair without intervention: steps (a) and (b) of the grid, on their own.

    Parameters
    ----------
    bridge : TransformerBridge
    pairs : Sequence[Pair]
        Of one contrast and variant (``pairs.sample_pairs``).
    offset : int

    Returns
    -------
    Unpatched

    Examples
    --------
    >>> unpatched(load_seed(42), sample_pairs("C1-trained", "det")).keep.all()  # doctest: +SKIP
    np.True_
    """
    assert_one_layout(pairs)
    device = next(bridge.parameters()).device
    logits = []
    for sentences in ([pair.adjective for pair in pairs], [pair.verb for pair in pairs]):
        ids = torch.as_tensor(encode(sentences), device=device)
        logits.append(bridge(ids, **position_ids(ids, offset)).float().cpu().numpy())
    return unpatched_values(pairs, *logits)


def _mean_std(values: np.ndarray, keep: np.ndarray, reported: bool) -> tuple[np.ndarray, np.ndarray]:
    """Mean and population standard deviation (``ddof=0``) over the kept pairs; NaN when the grid is not reported."""
    if not reported:
        blank = np.full(values.shape[1:], np.nan)
        return blank, blank.copy()
    kept = values[keep].astype(np.float64)
    return kept.mean(0), kept.std(0)


@dataclass(frozen=True)
class ClosureGrid:
    """One grid: a contrast, a variant, a direction and an offset, with every per-pair value and its statistics.

    Shapes: ``pair`` is the number of pairs (sampler order, kept or not), ``site`` is 5 (``row_labels``, bottom to
    top), ``position`` is ``len(positions)`` (the patched positions ``1 .. verb``; index ``q - 1`` is position ``q``).
    Per-pair arrays hold every pair; the statistics (the properties) are over the kept pairs only and are NaN when
    the grid is not reported.

    Parameters
    ----------
    contrast, variant, direction : str
    offset : int
    pairs : tuple[Pair, ...]
        The pairs, with their sentences, words and layout.
    sites : tuple[str, ...]
        Hook names of the five sites.
    row_labels : tuple[str, ...]
        ``Embedding``, ``Layer 0`` .. ``Layer 3``.
    positions : tuple[int, ...]
        The patched positions, ``1 .. verb``.
    swap, verb, j : int
        Position of the swapped word and of the shared verb (the same in both sentences), and the head-final index
        of the shared verb in the adjective sentence.
    read, read_counterfactual : int
        The M2 position of the original, read in the patched runs, and of the counterfactual, read in its own
        unpatched run: ``n + 1 + j`` in the adjective sentence and ``n + j`` in the verb sentence. At both the last
        word of the input is the relative clause's noun.
    read_m0, read_m0_counterfactual : int
        The M0 position ``n + j - 1`` of the original and of the counterfactual.
    read_rel, read_rel_counterfactual : int
        The position ``n + 1 + j`` of the relativizer measurement in the original and in the counterfactual.
    translated_original, translated_counterfactual : Bool[np.ndarray, " pair"]
        The translation check of each sentence.
    keep : Bool[np.ndarray, " pair"]
        Pairs with both sentences translated; only these enter the statistics.
    ld_original, ld_counterfactual : Float[np.ndarray, " pair"]
        M2's ``LD = logit(swapped verb) - logit(shared verb)`` unpatched, at ``read`` of the original and at
        ``read_counterfactual`` of the counterfactual.
    ld : Float[np.ndarray, "pair site position"]
        ``LD`` at ``read`` of the patched run.
    m2 : Float[np.ndarray, "pair site position"]
        M2, the normalized LogitDif ``(ld - ld_original) / (ld_counterfactual - ld_original)``. In ``verb_into_adj``
        the swapped verb is not in the original, which limits what a cell at the shared verb can show (module docstring).
    raw_before : Float[np.ndarray, " pair"]
    raw_after : Float[np.ndarray, "pair site position"]
        The raw difference in the original's favour, ``logit(original's gold word) - logit(counterfactual's gold
        word)`` at ``read``, unpatched and patched: ``-ld`` in ``verb_into_adj``, ``+ld`` in ``adj_into_verb``. The gold
        word is the shared verb in the adjective sentence and the swapped verb in the verb sentence.
    top_before : Int[np.ndarray, " pair"]
    top_after : Int[np.ndarray, "pair site position"]
        Token id of the top prediction at ``read``, unpatched and patched.
    role_before : Int[np.ndarray, " pair"]
    role_after : Int[np.ndarray, "pair site position"]
        Role of that top prediction as an index into ``config.ROLES``: 0 the original's gold word, 1 the
        counterfactual's gold word, 2 another word.
    tag_after : Int[np.ndarray, "pair site position"]
        Where the top prediction after the patch is another word, what that word is in the pair, as an index into
        ``config.OTHER_TAGS`` (:func:`other_tags`); -1 where it is a gold word.
    ld0_original, ld0_counterfactual : Float[np.ndarray, " pair"]
    ld0 : Float[np.ndarray, "pair site position"]
    m0 : Float[np.ndarray, "pair site position"]
        The control M0: ``LD = logit(noun) - logit(adjective)`` at ``read_m0`` (the counterfactual at
        ``read_m0_counterfactual``), unpatched and patched, and its normalized form.
    ldrel_original, ldrel_counterfactual : Float[np.ndarray, " pair"]
    ldrel : Float[np.ndarray, "pair site position"]
    mrel : Float[np.ndarray, "pair site position"]
        The relativizer measurement (the first design's M2, for the record): ``LD = logit(relativizer) -
        logit(shared verb)`` at ``read_rel`` (the counterfactual at ``read_rel_counterfactual``), and its normalized form.
    m1_reported : bool
        Whether the contrast reports M1 (``config.M1_CONTRASTS``).
    d_original, d_counterfactual : Float[np.ndarray, " pair"]
        M1's ``D`` (:func:`class_log_odds`) at the shared verb, unpatched, in the original and in the
        counterfactual. NaN when M1 is not reported.
    m1 : Float[np.ndarray, "pair site position"]
        M1, ``(D patched - d_original) / (d_counterfactual - d_original)``. NaN when M1 is not reported.
    min_kept : int
        The grid is reported when at least this many pairs are kept.

    Examples
    --------
    >>> grid = closure_grid(load_seed(42), "C1", "bare", "verb_into_adj")  # about 2 s on 2 CPU threads  # doctest: +SKIP
    >>> grid.n_kept, grid.reported, grid.positions, grid.read, grid.read_counterfactual, grid.m2.shape, grid.m2_mean.shape  # doctest: +SKIP
    (64, True, (1, 2, 3, 4, 5), 9, 8, (64, 5, 5), (5, 5))
    >>> float(abs(grid.m2_mean[:, :2]).max()) < 1e-4, round(float(grid.m1_mean[4, 4]), 4)  # before the swap; (layer 3, shared verb)  # doctest: +SKIP
    (True, 1.0)
    >>> [round(float(grid.m2_mean[site, 4]), 2) for site in (1, 2, 3)], round(float(grid.m0_mean[0, 2]), 2)  # shared verb, layers 0 to 2; M0  # doctest: +SKIP
    ([0.39, 0.31, 0.01], 1.01)
    """

    contrast: str
    variant: str
    direction: str
    offset: int
    pairs: tuple[Pair, ...]
    sites: tuple[str, ...]
    row_labels: tuple[str, ...]
    positions: tuple[int, ...]
    swap: int
    verb: int
    j: int
    read: int
    read_counterfactual: int
    read_m0: int
    read_m0_counterfactual: int
    read_rel: int
    read_rel_counterfactual: int
    translated_original: np.ndarray
    translated_counterfactual: np.ndarray
    keep: np.ndarray
    ld_original: np.ndarray
    ld_counterfactual: np.ndarray
    ld: np.ndarray
    m2: np.ndarray
    raw_before: np.ndarray
    raw_after: np.ndarray
    top_before: np.ndarray
    top_after: np.ndarray
    role_before: np.ndarray
    role_after: np.ndarray
    tag_after: np.ndarray
    ld0_original: np.ndarray
    ld0_counterfactual: np.ndarray
    ld0: np.ndarray
    m0: np.ndarray
    ldrel_original: np.ndarray
    ldrel_counterfactual: np.ndarray
    ldrel: np.ndarray
    mrel: np.ndarray
    m1_reported: bool
    d_original: np.ndarray
    d_counterfactual: np.ndarray
    m1: np.ndarray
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
        """Whether at least ``min_kept`` pairs are kept. When False every statistic is NaN and every verdict is
        ``"not reported"``; state ``kept_text`` instead."""
        return self.n_kept >= self.min_kept

    @property
    def kept_text(self) -> str:
        """The kept count as the README words it, e.g. ``"5 of 64 pairs translated"``."""
        return f"{self.n_kept} of {self.n_pairs} pairs translated"

    @property
    def tokens_original(self) -> tuple[tuple[str, ...], ...]:
        """Per pair, the original as ``<bos> head-initial <sep> head-final``; index = position."""
        return tuple(pair.tokens(self.direction)[0] for pair in self.pairs)

    @property
    def tokens_counterfactual(self) -> tuple[tuple[str, ...], ...]:
        """Per pair, the counterfactual as ``<bos> head-initial <sep> head-final``; index = position."""
        return tuple(pair.tokens(self.direction)[1] for pair in self.pairs)

    @property
    def m2_mean(self) -> Float[np.ndarray, "site position"]:
        """Mean of M2 over the kept pairs."""
        return _mean_std(self.m2, self.keep, self.reported)[0]

    @property
    def m2_std(self) -> Float[np.ndarray, "site position"]:
        """Population standard deviation of M2 over the kept pairs."""
        return _mean_std(self.m2, self.keep, self.reported)[1]

    @property
    def m2_verdict(self) -> np.ndarray:
        """:func:`verdict` of every cell of ``m2_mean``; ``[site, position]`` of ``str``."""
        return np.vectorize(verdict, otypes=[object])(self.m2_mean)

    @property
    def m0_mean(self) -> Float[np.ndarray, "site position"]:
        """Mean of the control M0 over the kept pairs. M0 has no verdict."""
        return _mean_std(self.m0, self.keep, self.reported)[0]

    @property
    def m0_std(self) -> Float[np.ndarray, "site position"]:
        """Population standard deviation of M0 over the kept pairs."""
        return _mean_std(self.m0, self.keep, self.reported)[1]

    @property
    def mrel_mean(self) -> Float[np.ndarray, "site position"]:
        """Mean of the relativizer measurement over the kept pairs. It has no verdict."""
        return _mean_std(self.mrel, self.keep, self.reported)[0]

    @property
    def mrel_std(self) -> Float[np.ndarray, "site position"]:
        """Population standard deviation of the relativizer measurement over the kept pairs."""
        return _mean_std(self.mrel, self.keep, self.reported)[1]

    @property
    def m1_mean(self) -> Float[np.ndarray, "site position"]:
        """Mean of M1 over the kept pairs; NaN when M1 is not reported for the contrast."""
        return _mean_std(self.m1, self.keep, self.reported and self.m1_reported)[0]

    @property
    def m1_std(self) -> Float[np.ndarray, "site position"]:
        """Population standard deviation of M1 over the kept pairs."""
        return _mean_std(self.m1, self.keep, self.reported and self.m1_reported)[1]

    @property
    def m1_verdict(self) -> np.ndarray:
        """:func:`verdict` of every cell of ``m1_mean``; ``[site, position]`` of ``str``."""
        return np.vectorize(verdict, otypes=[object])(self.m1_mean)

    @property
    def raw_before_mean_std(self) -> tuple[float, float]:
        """Mean and standard deviation over the kept pairs of the unpatched raw difference in the original's favour."""
        mean, std = _mean_std(self.raw_before, self.keep, self.reported)
        return float(mean), float(std)

    @property
    def raw_after_mean(self) -> Float[np.ndarray, "site position"]:
        """Mean over the kept pairs of the raw difference in the original's favour after the patch."""
        return _mean_std(self.raw_after, self.keep, self.reported)[0]

    @property
    def raw_after_std(self) -> Float[np.ndarray, "site position"]:
        """Its population standard deviation."""
        return _mean_std(self.raw_after, self.keep, self.reported)[1]

    @property
    def role_rates(self) -> Float[np.ndarray, "role site position"]:
        """Fraction of the kept pairs whose top prediction at ``read`` after the patch has each role of ``config.ROLES``;
        sums to 1 over the role axis."""
        if not self.reported:
            return np.full((len(ROLES), *self.role_after.shape[1:]), np.nan)
        return np.stack([(self.role_after[self.keep] == role).mean(0) for role in range(len(ROLES))])

    @property
    def role_rates_before(self) -> Float[np.ndarray, " role"]:
        """The same rates in the unpatched original: 1 for role 0 when every kept pair is translated."""
        if not self.reported:
            return np.full(len(ROLES), np.nan)
        return np.array([(self.role_before[self.keep] == role).mean() for role in range(len(ROLES))])

    @property
    def flip_rate(self) -> Float[np.ndarray, "site position"]:
        """Fraction of the kept pairs whose top prediction after the patch is the counterfactual's gold word."""
        return self.role_rates[ROLES.index("counterfactual")]

    @property
    def tag_rates(self) -> Float[np.ndarray, "tag site position"]:
        """Fraction of the kept pairs whose top prediction after the patch is another word with each tag of
        ``config.OTHER_TAGS``; over the tag axis it sums to the rate of the role ``other``."""
        if not self.reported:
            return np.full((len(OTHER_TAGS), *self.tag_after.shape[1:]), np.nan)
        return np.stack([(self.tag_after[self.keep] == tag).mean(0) for tag in range(len(OTHER_TAGS))])

    @property
    def other_words(self) -> list[list[list[tuple[str, float, str]]]]:
        """Per cell, which words the top prediction is where it is another word: ``[site][position]`` -> the most
        frequent ones as ``(word, share of the kept pairs, tag)``, at most ``config.OTHER_MAX_WORDS``, the most
        frequent first and equally frequent ones in alphabetical order. A cell's list is empty where the role
        ``other`` is below ``config.OTHER_MIN_SHARE`` of the kept pairs, and in a grid that is not reported.

        The words of a pair are its own (``pairs.pair_words``), so a share is small unless the word is one of the two
        relativizers; ``tag_rates`` adds the pairs up by what the word is in its pair. The tag of a named word is
        the one it has in most of the kept pairs that predict it (the first of ``config.OTHER_TAGS`` among equals), so
        it can differ from the tag the word has in some of those pairs; ``tag_rates`` counts each pair with its own tag.
        """
        n_sites, n_positions = self.role_after.shape[1:]
        if not self.reported:
            return [[[] for _ in range(n_positions)] for _ in range(n_sites)]
        other, kept = ROLES.index("other"), self.n_kept
        top, tags, is_other = self.top_after[self.keep], self.tag_after[self.keep], self.role_after[self.keep] == other
        return [[_most_frequent(top[is_other[:, s, p], s, p], tags[is_other[:, s, p], s, p], kept) for p in range(n_positions)]
                for s in range(n_sites)]

    def cell(self, site: str, position: int) -> tuple[int, int]:
        """Indices ``(s, p)`` of a cell from a row label and a position.

        Examples
        --------
        >>> blank_grid("C1", "bare", "verb_into_adj").cell("Layer 1", 5)
        (2, 4)
        """
        return self.row_labels.index(site), self.positions.index(position)

    def arrays(self) -> dict[str, np.ndarray]:
        """Every per-pair array and statistic by name, for ``np.savez``.

        Returns
        -------
        dict[str, np.ndarray]
            Keys: ``positions``; the per-pair arrays ``keep``, ``translated_original``, ``translated_counterfactual``,
            ``ld_original``, ``ld_counterfactual``, ``ld``, ``m2``, ``raw_before``, ``raw_after``, ``top_before``,
            ``top_after``, ``role_before``, ``role_after``, ``tag_after``, ``ld0_original``, ``ld0_counterfactual``,
            ``ld0``, ``m0``, ``ldrel_original``, ``ldrel_counterfactual``, ``ldrel``, ``mrel``, ``d_original``,
            ``d_counterfactual``, ``m1``; the statistics ``m2_mean``, ``m2_std``, ``m0_mean``, ``m0_std``,
            ``mrel_mean``, ``mrel_std``, ``m1_mean``, ``m1_std``, ``raw_after_mean``, ``raw_after_std``, ``role_rates``,
            ``role_rates_before``, ``tag_rates``.

        Examples
        --------
        >>> sorted(blank_grid("C1", "bare", "verb_into_adj").arrays())[:4]
        ['d_counterfactual', 'd_original', 'keep', 'ld']
        """
        names = ("keep", "translated_original", "translated_counterfactual", "ld_original", "ld_counterfactual", "ld", "m2", "raw_before",
                 "raw_after", "top_before", "top_after", "role_before", "role_after", "tag_after", "ld0_original", "ld0_counterfactual",
                 "ld0", "m0", "ldrel_original", "ldrel_counterfactual", "ldrel", "mrel", "d_original", "d_counterfactual", "m1",
                 "m2_mean", "m2_std", "m0_mean", "m0_std", "mrel_mean", "mrel_std", "m1_mean", "m1_std", "raw_after_mean", "raw_after_std",
                 "role_rates", "role_rates_before", "tag_rates")
        return {"positions": np.array(self.positions), **{name: np.asarray(getattr(self, name)) for name in names}}


def _most_frequent(tokens: Int[np.ndarray, " n"], tags: Int[np.ndarray, " n"], n_kept: int) -> list[tuple[str, float, str]]:
    """The words of one cell's "another word" predictions (one token id and one tag index per pair that has one), as
    :attr:`ClosureGrid.other_words` lists them.

    Examples
    --------
    >>> who, dog = VOCAB.id("who"), VOCAB.id("dog")
    >>> _most_frequent(np.array([who, dog, who, who]), np.array([0, 1, 5, 0]), n_kept=8)
    [('who', 0.375, 'relativizer'), ('dog', 0.125, 'noun')]
    >>> _most_frequent(np.array([who]), np.array([0]), n_kept=64)  # 1 of 64 is below the 5% from which words are named
    []
    """
    if len(tokens) < OTHER_MIN_SHARE * n_kept:
        return []
    words = VOCAB.decode([int(token) for token in tokens])
    counted = sorted(set(words), key=lambda word: (-words.count(word), word))[:OTHER_MAX_WORDS]
    found = []
    for word in counted:
        of_word = [int(tag) for tag, other in zip(tags, words) if other == word]
        found.append((word, words.count(word) / n_kept, OTHER_TAGS[min(set(of_word), key=lambda tag: (-of_word.count(tag), tag))]))
    return found


def other_tags(pairs: Sequence[Pair], direction: str) -> Int[np.ndarray, "pair vocab"]:
    """For every pair and every token of the vocabulary, what the token is in the pair: an index into
    ``config.OTHER_TAGS``, the first tag that applies.

    ``relativizer``: a relativizer that occurs in the original (the relativizer of the relativizer measurement is one
    of them; a sentence with two or three relative clauses can have both relativizers of the lexicon). ``noun``: the
    relative clause's noun. ``adjective``: the adjective (absent from the verb sentence, and still tagged as the
    adjective). ``other_verb``: a verb that occurs in the original. ``absent``: a token that does not occur in the
    original (a relativizer the original does not have is one). ``no_role``: any other token of the original. The two
    gold words of M2 get a tag here as well; a grid uses the tags only where the top prediction is neither of them.

    Examples
    --------
    >>> pairs = sample_pairs("C1", n_pairs=1)  # original: iguana who zany dog touches waits -> zany dog touches who iguana waits
    >>> tags = other_tags(pairs, "verb_into_adj")[0]
    >>> [OTHER_TAGS[tags[VOCAB.id(word)]] for word in ("who", "dog", "zany", "waits", "tiger", "iguana", "<sep>")]
    ['relativizer', 'noun', 'adjective', 'other_verb', 'absent', 'no_role', 'no_role']
    >>> [OTHER_TAGS[other_tags(pairs, "adj_into_verb")[0][VOCAB.id(word)]] for word in ("zany", "waits", "tiger", "which")]
    ['adjective', 'absent', 'no_role', 'absent']
    >>> pairs = sample_pairs("C3", n_pairs=1)  # iguana who lifts dog which zany tiger touches waits: two relativizers
    >>> [OTHER_TAGS[other_tags(pairs, "verb_into_adj")[0][VOCAB.id(word)]] for word in ("which", "who")]
    ['relativizer', 'relativizer']
    """
    tag = {name: OTHER_TAGS.index(name) for name in OTHER_TAGS}
    found = np.full((len(pairs), len(VOCAB.tokens)), tag["absent"])
    for i, pair in enumerate(pairs):
        present = np.array(sorted(set(VOCAB.encode(pair.tokens(direction)[0]))))
        found[i, present] = tag["no_role"]
        found[i, present[np.isin(present, VERB_IDS)]] = tag["other_verb"]
        for name, word in (("adjective", pair.layout.adjective), ("noun", pair.layout.noun)):
            found[i, VOCAB.id(word)] = tag[name]
        found[i, present[np.isin(present, RELATIVIZER_IDS)]] = tag["relativizer"]
    return found


def score(pairs: Sequence[Pair], direction: str, runs: PatchedRuns, offset: int = 0, min_kept: int = MIN_KEPT) -> ClosureGrid:
    """Steps (a), (b), (d) and (e): every measurement of a grid from the logits of its runs. No model is run.

    Parameters
    ----------
    pairs : Sequence[Pair]
        Of one contrast and variant.
    direction : str
        ``verb_into_adj`` or ``adj_into_verb``.
    runs : PatchedRuns
        From :func:`patch_runs` on the originals and counterfactuals of ``direction``, with ``positions`` the
        positions ``1 .. shared verb`` and ``read_positions`` those of :func:`read_positions`.
    offset : int
        Recorded in the result.
    min_kept : int

    Returns
    -------
    ClosureGrid

    Examples
    --------
    Patched runs that return the original's logits give 0 in every cell of every measurement, and the grid of two
    pairs is not reported.

    >>> pairs = sample_pairs("C1", n_pairs=2); at = pairs[0].layout
    >>> rng = np.random.default_rng(0)
    >>> original, counterfactual = rng.normal(size=(2, 14, 271)), rng.normal(size=(2, 14, 271))
    >>> reads = read_positions(pairs, "verb_into_adj")
    >>> logits = np.broadcast_to(original[:, None, None, list(reads)], (2, 5, at.verb, len(reads), 271))
    >>> grid = score(pairs, "verb_into_adj", PatchedRuns(residual_sites(4), tuple(range(1, at.verb + 1)), reads, original, counterfactual, logits))
    >>> [float(np.abs(values).max()) for values in (grid.m2, grid.m0, grid.mrel, grid.m1)], grid.reported, grid.kept_text, grid.m2_verdict[0, 0]
    ([0.0, 0.0, 0.0, 0.0], False, '0 of 2 pairs translated', 'not reported')
    """
    assert direction in DIRECTIONS, direction
    assert_one_layout(pairs)
    pairs, at, rows = tuple(pairs), pairs[0].layout, np.arange(len(pairs))
    forward = direction == VERB_INTO_ADJ
    assert runs.positions == tuple(range(1, at.verb + 1)), (runs.positions, at.verb)
    assert runs.read_positions == read_positions(pairs, direction), (runs.read_positions, read_positions(pairs, direction))
    assert len(runs.sites) == len(SITE_LABELS), runs.sites
    ids = token_ids(pairs)
    logits_adjective, logits_verb = (runs.original_logits, runs.counterfactual_logits) if forward else (runs.counterfactual_logits, runs.original_logits)
    before = unpatched_values(pairs, logits_adjective, logits_verb)
    first, second = ("adjective", "verb") if forward else ("verb", "adjective")  # the original and the counterfactual

    def of(name: str) -> tuple[np.ndarray, np.ndarray]:  # an unpatched value in the original and in the counterfactual
        return getattr(before, f"{name}_{first}"), getattr(before, f"{name}_{second}")

    def at_read(name: str) -> np.ndarray:  # [pair, site, position, vocab], patched logits at one reading position
        return runs.logits[:, :, :, READ_NAMES.index(name)]

    # M2: LD = logit(swapped verb) - logit(shared verb) where the relative clause's noun has just been written
    ld_original, ld_counterfactual = of("ld")
    ld = logit_difference(at_read("m2"), ids.swapped, ids.shared)
    sign = -1.0 if forward else 1.0  # the original's gold word is the shared verb in verb_into_adj, the swapped verb in adj_into_verb
    gold_original, gold_counterfactual = (ids.shared, ids.swapped) if forward else (ids.swapped, ids.shared)

    def role(top: np.ndarray) -> np.ndarray:
        shape = (-1, *([1] * (top.ndim - 1)))
        return np.select([top == gold_original.reshape(shape), top == gold_counterfactual.reshape(shape)], [0, 1], default=2)

    top_before, top_after = runs.original_logits[rows, at.m2(first)].argmax(-1), at_read("m2").argmax(-1)
    role_after = role(top_after)
    tag_after = np.where(role_after == ROLES.index("other"), other_tags(pairs, direction)[rows[:, None, None], top_after], -1)

    # M0, the control: LD = logit(noun) - logit(adjective) where the first differing head-final word is predicted
    ld0_original, ld0_counterfactual = of("ld0")
    ld0 = logit_difference(at_read("m0"), ids.noun, ids.adjective)

    # the relativizer measurement: LD = logit(relativizer) - logit(shared verb) where head-final word j is predicted
    ldrel_original, ldrel_counterfactual = of("ldrel")
    ldrel = logit_difference(at_read("rel"), ids.relativizer, ids.shared)

    # M1: D = log P(any verb) - log P(any determiner, adjective or noun) at the shared verb
    m1_reported = pairs[0].contrast in M1_CONTRASTS
    if m1_reported:
        d_original, d_counterfactual = of("d")
        m1 = normalized(class_log_odds(at_read("m1")), d_original, d_counterfactual)
    else:
        d_original, d_counterfactual, m1 = np.full(len(pairs), np.nan), np.full(len(pairs), np.nan), np.full(ld.shape, np.nan)

    translated_original, translated_counterfactual = of("translated")
    return ClosureGrid(
        contrast=pairs[0].contrast, variant=pairs[0].variant, direction=direction, offset=offset, pairs=pairs, sites=tuple(runs.sites),
        row_labels=SITE_LABELS, positions=tuple(runs.positions), swap=at.swap, verb=at.verb, j=at.j,
        read=at.m2(first), read_counterfactual=at.m2(second), read_m0=at.m0(first), read_m0_counterfactual=at.m0(second),
        read_rel=at.rel(first), read_rel_counterfactual=at.rel(second),
        translated_original=translated_original, translated_counterfactual=translated_counterfactual, keep=before.keep,
        ld_original=ld_original, ld_counterfactual=ld_counterfactual, ld=ld, m2=normalized(ld, ld_original, ld_counterfactual),
        raw_before=sign * ld_original, raw_after=sign * ld, top_before=top_before, top_after=top_after,
        role_before=role(top_before), role_after=role_after, tag_after=tag_after,
        ld0_original=ld0_original, ld0_counterfactual=ld0_counterfactual, ld0=ld0, m0=normalized(ld0, ld0_original, ld0_counterfactual),
        ldrel_original=ldrel_original, ldrel_counterfactual=ldrel_counterfactual, ldrel=ldrel,
        mrel=normalized(ldrel, ldrel_original, ldrel_counterfactual),
        m1_reported=m1_reported, d_original=d_original, d_counterfactual=d_counterfactual, m1=m1, min_kept=min_kept)


READ_NAMES: tuple[str, ...] = ("m2", "m1", "m0", "rel")
"""What each entry of :func:`read_positions` is read for."""


def read_positions(pairs: Sequence[Pair], direction: str) -> tuple[int, ...]:
    """The positions of the original at which a grid keeps the patched logits, in the order of :data:`READ_NAMES`:
    the M2 position, the shared verb (M1), the M0 position and the position of the relativizer measurement. In
    ``verb_into_adj`` the first and the last are one position.

    Examples
    --------
    >>> pairs = sample_pairs("C4", n_pairs=1)
    >>> read_positions(pairs, "verb_into_adj"), read_positions(pairs, "adj_into_verb")
    ((12, 7, 10, 12), (10, 7, 9, 11))
    """
    assert direction in DIRECTIONS, direction
    at, original = pairs[0].layout, "adjective" if direction == VERB_INTO_ADJ else "verb"
    return at.m2(original), at.verb, at.m0(original), at.rel(original)


def patch_pairs(bridge: TransformerBridge, pairs: Sequence[Pair], direction: str, offset: int = 0) -> PatchedRuns:
    """Step (c): the patched runs of a grid, every site at positions ``1 .. shared verb``.

    Parameters
    ----------
    bridge : TransformerBridge
    pairs : Sequence[Pair]
        Of one contrast and variant.
    direction : str
    offset : int

    Returns
    -------
    PatchedRuns
        With ``read_positions`` those of :func:`read_positions`.

    Examples
    --------
    >>> patch_pairs(load_seed(42), sample_pairs("C4", n_pairs=2), "adj_into_verb").logits.shape  # doctest: +SKIP
    (2, 5, 7, 4, 271)
    """
    assert_one_layout(pairs)
    return patch_runs(bridge, encode([pair.original(direction) for pair in pairs]), encode([pair.counterfactual(direction) for pair in pairs]),
                      tuple(range(1, pairs[0].layout.verb + 1)), read_positions(pairs, direction), offset)


def closure_grid(bridge: TransformerBridge, contrast_name: str, variant: str = BARE, direction: str = VERB_INTO_ADJ, offset: int = 0,
                 n_pairs: int = N_PAIRS, min_kept: int = MIN_KEPT) -> ClosureGrid:
    """Run one grid: sample the pairs, patch every cell, score.

    Parameters
    ----------
    bridge : TransformerBridge
        From :func:`load_seed`.
    contrast_name : str
        ``C1`` .. ``C5``, ``C1-trained`` .. ``C3-trained``.
    variant : str
        ``"bare"`` or ``"det"``.
    direction : str
        ``"verb_into_adj"`` or ``"adj_into_verb"``.
    offset : int
        Position offset of every run.
    n_pairs : int
    min_kept : int
        With fewer kept pairs the grid is returned not reported (``reported`` False, statistics NaN); nothing is raised.

    Returns
    -------
    ClosureGrid

    Examples
    --------
    >>> grid = closure_grid(load_seed(42), "C1-trained", "det", "adj_into_verb", offset=50)  # doctest: +SKIP
    >>> grid.kept_text, grid.read, grid.read_counterfactual, grid.read_m0, grid.read_rel, grid.m0_mean.shape  # doctest: +SKIP
    ('64 of 64 pairs translated', 17, 19, 16, 18, (5, 6))
    """
    pairs = sample_pairs(contrast_name, variant, n_pairs)
    return score(pairs, direction, patch_pairs(bridge, pairs, direction, offset), offset, min_kept)


def blank_grid(contrast_name: str, variant: str, direction: str, offset: int = 0, n_pairs: int = N_PAIRS) -> ClosureGrid:
    """A grid of the right shape in which no pair is kept: what a run looks like when the model translates nothing.

    For the layout of pages and figures without a model, and for tests.

    Examples
    --------
    >>> grid = blank_grid("C2", "det", "adj_into_verb")
    >>> grid.reported, grid.kept_text, grid.m2_mean.shape, bool(np.isnan(grid.m2_mean).all()), (grid.read, grid.read_counterfactual)  # both follow "cat"
    (False, '0 of 64 pairs translated', (5, 8), True, (15, 15))
    """
    pairs = sample_pairs(contrast_name, variant, n_pairs)
    at, reads = pairs[0].layout, read_positions(pairs, direction)
    vocab = len(VOCAB.tokens)
    original, counterfactual = pairs[0].original(direction), pairs[0].counterfactual(direction)
    runs = PatchedRuns(residual_sites(len(SITE_LABELS) - 1), tuple(range(1, at.verb + 1)), reads,
                       np.zeros((n_pairs, 2 * len(original.head_initial) + 2, vocab), np.float32),
                       np.zeros((n_pairs, 2 * len(counterfactual.head_initial) + 2, vocab), np.float32),
                       np.zeros((n_pairs, len(SITE_LABELS), at.verb, len(reads), vocab), np.float32))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return score(pairs, direction, runs, offset)
