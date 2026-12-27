"""The head-final residual patch of Experiment 5: one counterfactual cell written into the original on the head-final
side, scored by M2.

The residual grids (``closuregrid``) patch head-initial positions only. This grid writes the counterfactual's residual
stream into the original at **one position from ``<sep>`` on** and one of the five sites (the embedding output and the
output of layers 0 to 3), recomputes the rest and reads M2 at the original's M2 reading position, the head-final
position that holds the relative clause's noun. No part of the paper.

The patched positions (:func:`columns`), each with the position of the counterfactual it is patched from:

- ``<sep>``, from the counterfactual's ``<sep>``;
- every head-final word before the first one on which the two translations differ (head-final words ``0 .. j - 3``,
  the last of them at the M0 position ``contrasts.Layout.m0``), from the counterfactual's head-final word of the same
  index: the same token in both sentences, for every pair (asserted);
- the M2 reading position, from the counterfactual's own M2 reading position: both hold the relative clause's noun.

The two sentences can differ in length, and the M2 reading position is one head-final word later in the adjective
sentence, so a position and the position it is patched from can differ in index. The patch copies the
counterfactual's vector as it is. At the embedding site that vector is the token embedding plus the position embedding
of the *counterfactual's* index, so an embedding cell whose two indices differ is not 0 although the token is the
same; where the two indices coincide it is 0 by construction. A head-final position without an aligned counterpart is
not patched: the adjective's own head-final position in the adjective sentence (:func:`unaligned`).

M2 is the residual grid's: ``LD = logit(swapped verb) - logit(shared verb)`` at the M2 reading position of the patched
original, normalized by the original's unpatched ``LD`` there and the counterfactual's unpatched ``LD`` at its own M2
reading position (0 = original, 1 = counterfactual). By construction the cell (M2 reading position, Layer 3) is 1 for
every pair, because the logits at a position are a function of the stream at that position after the last layer; and
the cells of the other positions after layer 3 are 0.

Import-only; ``run_headfinal.py`` is the command. Arrays indexed ``[pair, site, column]`` have the pairs in sampler
order, the sites bottom to top (``config.SITE_LABELS``) and the columns in the order of :func:`columns`.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from jaxtyping import Float, Int

from experiments.exp5.attention import gloss, kept_stats, role_rates, score_m2, sentence_keys, write_records as write_kind
from experiments.exp5.closuregrid import encode, unpatched_values, verdict
from experiments.exp5.config import BARE, CARRIES, MAIN_OFFSET, MIN_KEPT, N_PAIRS, PARTIAL, ROLES, SITE_LABELS, VERB_INTO_ADJ, VERDICTS
from experiments.exp5.gridreport import CELL_HEIGHT, MIN_FIGURE_WIDTH, SENTENCE_NAMES, Record, grid_name, mean_std_text, order, plain
from experiments.exp5.pairs import Pair, assert_one_layout, sample_pairs
from grammar.vocab import SEP, VOCAB
from residualpatching.heatmap import COLOURS, GREY, PNG_DPI, SPREAD_SHOWN_FROM, WHITE_TEXT_ABOVE, cell_text
from residualpatching.model import position_ids
from residualpatching.patch import run_patched
from residualpatching.sites import residual_sites

if TYPE_CHECKING:  # imported lazily elsewhere: importing transformer_lens takes several seconds
    from transformer_lens import TransformerBridge

PREFIX: str = "headfinal"
"""Prefix of every file this module's runner writes into a seed's folder, so that none collides with a grid's."""

RECORDS_FILE: str = f"{PREFIX}.json"
"""Name of the file of all head-final records of a seed."""

PAGE_FILE: str = f"{PREFIX}.md"
"""Name of the page of a seed, written from the records alone."""

SEP_COLUMN: str = "<sep>"
"""Name of the column of ``<sep>``."""

READ_COLUMN: str = "M2 reading position"
"""Name of the last column: the position M2 is read at."""

CHECK_TOLERANCE: float = 1e-4
"""How far a value known by construction may be from 0 or from 1 (:func:`check_passes`)."""


@dataclass(frozen=True)
class Column:
    """One patched position of the original and the position of the counterfactual it is patched from.

    Parameters
    ----------
    name : str
        :data:`SEP_COLUMN`, ``head-final word <k>`` (counted from 0) or :data:`READ_COLUMN`.
    position : int
        In the original.
    position_counterfactual : int
        In the counterfactual.

    Examples
    --------
    >>> Column("<sep>", 7, 8).same_index, Column("M2 reading position", 9, 9).same_index
    (False, True)
    """

    name: str
    position: int
    position_counterfactual: int

    @property
    def same_index(self) -> bool:
        """Whether the two positions have one index, so that the two runs have the same position embedding there."""
        return self.position == self.position_counterfactual


def columns(pairs: Sequence[Pair], direction: str) -> tuple[Column, ...]:
    """The patched positions of a grid, in order of position, with every check that makes them aligned.

    Asserted for every pair: the token at a position and at the position it is patched from are the same; the first
    is ``<sep>`` in both runs; the last holds the relative clause's noun in both; and the head-final word after the
    last identical one differs between the two sentences.

    Parameters
    ----------
    pairs : Sequence[Pair]
        Of one contrast and variant.
    direction : str

    Returns
    -------
    tuple[Column, ...]
        ``<sep>``, head-final words ``0 .. j - 3``, the M2 reading position.

    Examples
    --------
    >>> columns(sample_pairs("C1", n_pairs=2), "adj_into_verb")  # the two sentences of C1 have one length
    (Column(name='<sep>', position=7, position_counterfactual=7), Column(name='M2 reading position', position=8, position_counterfactual=9))
    >>> [(c.name, c.position, c.position_counterfactual) for c in columns(sample_pairs("C3", "det", 2), "verb_into_adj")]
    [('<sep>', 12, 13), ('head-final word 0', 13, 14), ('head-final word 1', 14, 15), ('M2 reading position', 16, 16)]
    """
    assert_one_layout(pairs)
    at, (first, second) = pairs[0].layout, sentence_keys(direction)
    n_original, n_counterfactual = getattr(at, f"n_{first}"), getattr(at, f"n_{second}")
    found = [Column(SEP_COLUMN, n_original + 1, n_counterfactual + 1)]
    found += [Column(f"head-final word {k}", n_original + 2 + k, n_counterfactual + 2 + k) for k in range(at.j - 2)]
    # the last identical position is the one that predicts the first differing word: the M0 position of each sentence
    assert (found[-1].position, found[-1].position_counterfactual) == (at.m0(first), at.m0(second)), (found, at)
    found.append(Column(READ_COLUMN, at.m2(first), at.m2(second)))
    for pair in pairs:
        original, counterfactual = pair.tokens(direction)
        assert original[n_original + 1] == counterfactual[n_counterfactual + 1] == SEP, (original, counterfactual)
        for column in found:
            assert original[column.position] == counterfactual[column.position_counterfactual], (column, original, counterfactual)
        assert original[at.m0(first) + 1] != counterfactual[at.m0(second) + 1], (original, counterfactual)
        assert original[found[-1].position] == pair.layout.noun, (original, pair.layout.noun)
    assert [column.position for column in found] == sorted({column.position for column in found}), found
    return tuple(found)


def unaligned(pairs: Sequence[Pair], direction: str) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """The positions from ``<sep>`` to the M2 reading position that no column has: of the original (not patched) and
    of the counterfactual (not patched from). In every contrast that is the adjective's own head-final position in
    the adjective sentence, and nothing in the verb sentence.

    Examples
    --------
    >>> pairs = sample_pairs("C1", n_pairs=1)  # adjective sentence: ... <sep> zany dog ..., positions 7, 8, 9
    >>> unaligned(pairs, "verb_into_adj"), unaligned(pairs, "adj_into_verb")
    (((8,), ()), ((), (8,)))
    """
    found = columns(pairs, direction)
    first, last = found[0], found[-1]
    return (tuple(sorted(set(range(first.position, last.position + 1)) - {column.position for column in found})),
            tuple(sorted(set(range(first.position_counterfactual, last.position_counterfactual + 1)) - {c.position_counterfactual for c in found})))


@dataclass(frozen=True)
class HeadFinalRuns:
    """The two unpatched runs of a batch of pairs and every patched run, read at one position of the original.

    Parameters
    ----------
    sites : tuple[str, ...]
        Hook names of the patched sites, bottom to top.
    positions : tuple[tuple[int, int], ...]
        Per column, the patched position of the original and the position of the counterfactual it is patched from.
    read : int
        The position of the original whose patched logits are kept.
    original_logits : Float[np.ndarray, "pair seq_original vocab"]
    counterfactual_logits : Float[np.ndarray, "pair seq_counterfactual vocab"]
    logits : Float[np.ndarray, "pair site column vocab"]
        Logits at ``read`` of each patched run.
    """

    sites: tuple[str, ...]
    positions: tuple[tuple[int, int], ...]
    read: int
    original_logits: np.ndarray
    counterfactual_logits: np.ndarray
    logits: np.ndarray


@torch.no_grad()
def patch_runs(bridge: TransformerBridge, ids_original: Int[np.ndarray, "pair seq_original"],
               ids_counterfactual: Int[np.ndarray, "pair seq_counterfactual"], positions: Sequence[tuple[int, int]], read: int,
               offset: int = 0) -> HeadFinalRuns:
    """Patch every residual-stream site at each of the given positions from another position of the counterfactual,
    one cell per forward pass of all pairs.

    ``closuregrid.patch_runs`` with a source position of its own for each patched position; where the two coincide
    the two functions give the same logits (a test compares them).

    Parameters
    ----------
    bridge : TransformerBridge
    ids_original, ids_counterfactual : Int[np.ndarray, "pair seq"]
        Token ids; each batch has one length.
    positions : Sequence[tuple[int, int]]
        ``(position of the original, position of the counterfactual)``: the counterfactual's stream at the second is
        written into the original at the first.
    read : int
        Position of the original whose patched logits are kept.
    offset : int
        Position offset of both runs. The copied vector keeps the counterfactual's absolute position.

    Returns
    -------
    HeadFinalRuns

    Examples
    --------
    >>> from experiments.exp5.closuregrid import load_seed
    >>> ids = encode([pair.verb for pair in sample_pairs("C1", n_pairs=2)])
    >>> runs = patch_runs(load_seed(42), ids, ids, [(7, 7), (8, 8)], read=8)  # a run patched with itself  # doctest: +SKIP
    >>> runs.logits.shape, bool(np.abs(runs.logits - runs.original_logits[:, None, None, 8]).max() < 1e-4)  # doctest: +SKIP
    ((2, 5, 2, 271), True)
    """
    device = next(bridge.parameters()).device
    original = torch.as_tensor(np.asarray(ids_original), device=device)
    counterfactual = torch.as_tensor(np.asarray(ids_counterfactual), device=device)
    assert len(original) == len(counterfactual), (original.shape, counterfactual.shape)
    assert all(0 <= p < original.shape[1] and 0 <= q < counterfactual.shape[1] for p, q in positions), (positions, original.shape, counterfactual.shape)
    assert 0 <= read < original.shape[1], (read, original.shape)
    sites = residual_sites(bridge.cfg.n_layers)
    original_logits = bridge(original, **position_ids(original, offset))
    counterfactual_logits, cache = bridge.run_with_cache(counterfactual, names_filter=lambda name: name in sites,
                                                         **position_ids(counterfactual, offset))
    logits = np.empty((len(original), len(sites), len(positions), original_logits.shape[-1]), dtype=np.float32)
    for s, site in enumerate(sites):
        for c, (position, source) in enumerate(positions):
            where = torch.full((len(original),), position, device=device, dtype=torch.long)
            logits[:, s, c] = run_patched(bridge, original, site, where, cache[site][:, source], offset)[:, read].float().cpu().numpy()
    return HeadFinalRuns(sites, tuple((int(p), int(q)) for p, q in positions), read, original_logits.float().cpu().numpy(),
                         counterfactual_logits.float().cpu().numpy(), logits)


def patch_pairs(bridge: TransformerBridge, pairs: Sequence[Pair], direction: str, offset: int = 0) -> HeadFinalRuns:
    """The patched runs of a grid: every site at the positions of :func:`columns`, read at the M2 reading position.

    Examples
    --------
    >>> from experiments.exp5.closuregrid import load_seed
    >>> patch_pairs(load_seed(42), sample_pairs("C3", "det", 2), "verb_into_adj").logits.shape  # doctest: +SKIP
    (2, 5, 4, 271)
    """
    found = columns(pairs, direction)
    return patch_runs(bridge, encode([pair.original(direction) for pair in pairs]), encode([pair.counterfactual(direction) for pair in pairs]),
                      [(column.position, column.position_counterfactual) for column in found], found[-1].position, offset)


@dataclass(frozen=True)
class HeadFinalGrid:
    """One grid: a contrast, a variant, a direction and an offset, with every per-pair value.

    Per-pair arrays hold every pair in sampler order; the statistics (the properties) are over the kept pairs and are
    NaN when the grid is not reported.

    Parameters
    ----------
    contrast, variant, direction : str
    offset : int
    pairs : tuple[Pair, ...]
    sites : tuple[str, ...]
        Hook names of the five sites.
    row_labels : tuple[str, ...]
        ``Embedding``, ``Layer 0`` .. ``Layer 3``.
    columns : tuple[Column, ...]
        The patched positions (:func:`columns`).
    not_patched, not_patched_from : tuple[int, ...]
        :func:`unaligned`: positions of the original and of the counterfactual without an aligned counterpart.
    swap, verb, j : int
        Positions of the swapped word and of the shared verb; head-final index of the shared verb in the adjective sentence.
    n_original, n_counterfactual : int
        Head-initial words of the two sentences.
    read, read_counterfactual : int
        The M2 reading position of the original, read in the patched runs, and of the counterfactual.
    translated_original, translated_counterfactual, keep : Bool[np.ndarray, " pair"]
    ld_original, ld_counterfactual : Float[np.ndarray, " pair"]
        M2's unpatched ``LD = logit(swapped verb) - logit(shared verb)``, each at its own M2 reading position.
    ld, m2 : Float[np.ndarray, "pair site column"]
        ``LD`` at ``read`` of the patched run, and M2.
    top, role : Int[np.ndarray, "pair site column"]
        Token id of the top prediction at ``read`` after the patch, and its role (index into ``config.ROLES``).
    min_kept : int

    Examples
    --------
    >>> grid = blank_grid("C1", "bare", "verb_into_adj")
    >>> grid.reported, grid.kept_text, grid.m2.shape, (grid.read, grid.read_counterfactual), grid.not_patched, grid.not_patched_from
    (False, '0 of 64 pairs translated', (64, 5, 2), (9, 8), (8,), ())
    """

    contrast: str
    variant: str
    direction: str
    offset: int
    pairs: tuple[Pair, ...]
    sites: tuple[str, ...]
    row_labels: tuple[str, ...]
    columns: tuple[Column, ...]
    not_patched: tuple[int, ...]
    not_patched_from: tuple[int, ...]
    swap: int
    verb: int
    j: int
    n_original: int
    n_counterfactual: int
    read: int
    read_counterfactual: int
    translated_original: np.ndarray
    translated_counterfactual: np.ndarray
    keep: np.ndarray
    ld_original: np.ndarray
    ld_counterfactual: np.ndarray
    ld: np.ndarray
    m2: np.ndarray
    top: np.ndarray
    role: np.ndarray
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
    def m2_mean(self) -> Float[np.ndarray, "site column"]:
        """Mean of M2 over the kept pairs."""
        return kept_stats(self.m2, self.keep, self.reported)[0]

    @property
    def m2_std(self) -> Float[np.ndarray, "site column"]:
        """Population standard deviation of M2 over the kept pairs."""
        return kept_stats(self.m2, self.keep, self.reported)[1]

    @property
    def m2_verdict(self) -> np.ndarray:
        """``closuregrid.verdict`` of every cell of ``m2_mean``; ``[site, column]`` of ``str``."""
        return np.vectorize(verdict, otypes=[object])(self.m2_mean)

    @property
    def role_rates(self) -> Float[np.ndarray, "role site column"]:
        """Share of the kept pairs whose top prediction at ``read`` after the patch has each role of ``config.ROLES``."""
        return role_rates(self.role, self.keep, self.reported)

    def arrays(self) -> dict[str, np.ndarray]:
        """Every per-pair array and statistic by name, for ``np.savez``.

        Examples
        --------
        >>> sorted(blank_grid("C1", "bare", "verb_into_adj", n_pairs=2).arrays())  # doctest: +NORMALIZE_WHITESPACE
        ['keep', 'ld', 'ld_counterfactual', 'ld_original', 'm2', 'm2_mean', 'm2_std', 'positions', 'positions_counterfactual', 'role',
         'role_rates', 'top', 'translated_counterfactual', 'translated_original']
        """
        names = ("keep", "translated_original", "translated_counterfactual", "ld_original", "ld_counterfactual", "ld", "m2", "top", "role",
                 "m2_mean", "m2_std", "role_rates")
        return {"positions": np.array([column.position for column in self.columns]),
                "positions_counterfactual": np.array([column.position_counterfactual for column in self.columns]),
                **{name: np.asarray(getattr(self, name)) for name in names}}


def score(pairs: Sequence[Pair], direction: str, runs: HeadFinalRuns, offset: int = 0, min_kept: int = MIN_KEPT) -> HeadFinalGrid:
    """The grid from the logits of its runs: the translation check, the unpatched values and M2 of every cell. No
    model is run.

    Parameters
    ----------
    pairs : Sequence[Pair]
    direction : str
    runs : HeadFinalRuns
        From :func:`patch_pairs` on the same pairs and direction.
    offset : int
        Recorded in the result.
    min_kept : int

    Returns
    -------
    HeadFinalGrid
    """
    pairs, found = tuple(pairs), columns(pairs, direction)
    at, (first, second) = pairs[0].layout, sentence_keys(direction)
    assert runs.positions == tuple((column.position, column.position_counterfactual) for column in found), (runs.positions, found)
    assert runs.read == at.m2(first) and len(runs.sites) == len(SITE_LABELS), (runs.read, runs.sites)
    forward = direction == VERB_INTO_ADJ
    logits_adjective, logits_verb = (runs.original_logits, runs.counterfactual_logits) if forward else (runs.counterfactual_logits, runs.original_logits)
    before = unpatched_values(pairs, logits_adjective, logits_verb)
    ld_original, ld_counterfactual = getattr(before, f"ld_{first}"), getattr(before, f"ld_{second}")
    scores = score_m2(pairs, direction, runs.logits, ld_original, ld_counterfactual)
    not_patched, not_patched_from = unaligned(pairs, direction)
    return HeadFinalGrid(
        contrast=pairs[0].contrast, variant=pairs[0].variant, direction=direction, offset=offset, pairs=pairs, sites=tuple(runs.sites),
        row_labels=SITE_LABELS, columns=found, not_patched=not_patched, not_patched_from=not_patched_from, swap=at.swap, verb=at.verb, j=at.j,
        n_original=getattr(at, f"n_{first}"), n_counterfactual=getattr(at, f"n_{second}"), read=at.m2(first), read_counterfactual=at.m2(second),
        translated_original=getattr(before, f"translated_{first}"), translated_counterfactual=getattr(before, f"translated_{second}"),
        keep=before.keep, ld_original=ld_original, ld_counterfactual=ld_counterfactual, ld=scores.ld, m2=scores.m2, top=scores.top,
        role=scores.role, min_kept=min_kept)


def head_final_grid(bridge: TransformerBridge, contrast_name: str, variant: str = BARE, direction: str = VERB_INTO_ADJ, offset: int = 0,
                    n_pairs: int = N_PAIRS, min_kept: int = MIN_KEPT) -> HeadFinalGrid:
    """Run one grid: sample the pairs (the residual grid's), patch every cell, score.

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
    HeadFinalGrid

    Examples
    --------
    >>> from experiments.exp5.closuregrid import load_seed
    >>> grid = head_final_grid(load_seed(42), "C1", "bare", "adj_into_verb")  # doctest: +SKIP
    >>> grid.kept_text, round(float(grid.m2_mean[4, -1]), 4)  # (Layer 3, M2 reading position): 1 by construction  # doctest: +SKIP
    ('64 of 64 pairs translated', 1.0)
    """
    pairs = sample_pairs(contrast_name, variant, n_pairs)
    return score(pairs, direction, patch_pairs(bridge, pairs, direction, offset), offset, min_kept)


def blank_grid(contrast_name: str, variant: str, direction: str, offset: int = 0, n_pairs: int = N_PAIRS) -> HeadFinalGrid:
    """A grid of the right shape in which no pair is kept: for pages, figures and tests without a model.

    Examples
    --------
    >>> grid = blank_grid("C3", "det", "adj_into_verb", n_pairs=3)
    >>> grid.reported, grid.m2.shape, [column.position for column in grid.columns], bool(np.isnan(grid.m2_mean).all())
    (False, (3, 5, 4), [13, 14, 15, 16], True)
    """
    pairs = sample_pairs(contrast_name, variant, n_pairs)
    found, at, (first, second) = columns(pairs, direction), pairs[0].layout, sentence_keys(direction)
    vocab = len(VOCAB.tokens)
    runs = HeadFinalRuns(residual_sites(len(SITE_LABELS) - 1), tuple((column.position, column.position_counterfactual) for column in found),
                         found[-1].position, np.zeros((n_pairs, 2 * getattr(at, f"n_{first}") + 2, vocab), np.float32),
                         np.zeros((n_pairs, 2 * getattr(at, f"n_{second}") + 2, vocab), np.float32),
                         np.zeros((n_pairs, len(SITE_LABELS), len(found), vocab), np.float32))
    with np.errstate(divide="ignore", invalid="ignore"):
        return score(pairs, direction, runs, offset)


# ----------------------------------------------------------------------------------------------------------------------
# the record
# ----------------------------------------------------------------------------------------------------------------------

def file_stem(name: str) -> str:
    """Stem of a grid's head-final files.

    Examples
    --------
    >>> file_stem("C1_bare_adj_into_verb_offset0")
    'headfinal_C1_bare_adj_into_verb_offset0'
    """
    return f"{PREFIX}_{name}"


def _checks(grid: HeadFinalGrid) -> dict[str, Any]:
    """The values of a grid that are known by construction, over the kept pairs one by one (not their mean)."""
    out: dict[str, Any] = {"last_site_at_read": None, "last_site_elsewhere": None, "embedding_same_index": None}
    if not grid.reported:
        return out
    kept, last = grid.m2[grid.keep], len(grid.row_labels) - 1
    out["last_site_at_read"] = [plain(kept[:, last, -1].min(), None), plain(kept[:, last, -1].max(), None)]
    out["last_site_elsewhere"] = plain(np.abs(kept[:, last, :-1]).max(), None)
    same = [c for c, column in enumerate(grid.columns) if column.same_index]
    if same:
        out["embedding_same_index"] = plain(np.abs(kept[:, 0, same]).max(), None)
    return out


def record(grid: HeadFinalGrid, seed: int) -> Record:
    """Everything the page and the figure show of one grid, as JSON types. Numbers are not rounded; a number that
    does not exist (a grid that is not reported) is ``None``.

    Returns
    -------
    Record
        - ``name`` (the residual grid's name), ``seed``, ``contrast``, ``variant``, ``direction``, ``gloss``,
          ``offset``; ``figure`` and ``arrays``, the names of the PNG and of the ``.npz`` next to ``headfinal.json``.
        - ``original``, ``counterfactual``: ``"adjective sentence"`` or ``"verb sentence"``.
        - ``n_pairs``, ``n_kept``, ``min_kept``, ``reported``, ``kept_text``.
        - ``site_labels`` (5, bottom to top) and ``columns``: the two axes of every ``[site][column]`` list. A column
          has ``name``, ``position`` (patched, in the original), ``position_counterfactual`` (patched from),
          ``same_index``, and pair 0's ``token`` and ``token_counterfactual`` (equal).
        - ``not_patched`` and ``not_patched_from``: the positions between ``<sep>`` and the M2 reading position without
          an aligned counterpart, in the original and in the counterfactual, each with ``position`` and pair 0's ``token``.
        - ``layout``: ``swap``, ``verb``, ``j``, ``n_original``, ``n_counterfactual``, ``read``, ``read_counterfactual``.
        - ``pair0``: ``kept``; ``original`` and ``counterfactual`` with ``tokens`` (index = position);
          ``shared_verb``, ``swapped_verb``, ``adjective``, ``noun``.
        - ``m2``: ``mean``, ``std``, ``verdict`` (``[site][column]``), and ``ld_original`` / ``ld_counterfactual``, each
          ``{"mean", "std"}`` of the unpatched ``LD``.
        - ``roles``: ``names`` (``config.ROLES``) and ``after`` (``[role][site][column]``), the rates of each role of
          the top prediction at the M2 reading position after the patch; ``flip_rate`` (``[site][column]``) is the
          rate of the counterfactual's word.
        - ``checks``: ``last_site_at_read`` (smallest and largest M2 of a kept pair in the cell of the M2 reading
          position after the last layer; 1 by construction), ``last_site_elsewhere`` (largest absolute M2 of a kept
          pair in the other cells after the last layer; 0 by construction) and ``embedding_same_index`` (largest
          absolute M2 of a kept pair in an embedding cell whose two positions have one index; 0 by construction;
          None when no column has one index).

    Examples
    --------
    >>> rec = record(blank_grid("C1", "bare", "verb_into_adj"), 42)
    >>> rec["name"], rec["figure"], rec["gloss"], rec["reported"], rec["not_patched"], rec["not_patched_from"]
    ('C1_bare_verb_into_adj_offset0', 'headfinal_C1_bare_verb_into_adj_offset0.png', 'verb sentence copied into adjective sentence', False, [{'position': 8, 'token': 'zany'}], [])
    >>> rec["columns"][1], rec["m2"]["verdict"][4]
    ({'name': 'M2 reading position', 'position': 9, 'position_counterfactual': 8, 'same_index': False, 'token': 'dog', 'token_counterfactual': 'dog'}, ['not reported', 'not reported'])
    >>> _ = json.dumps(rec, allow_nan=False)  # strict JSON: no NaN
    """
    pair, name = grid.pairs[0], grid_name(grid.contrast, grid.variant, grid.direction, grid.offset)
    original, counterfactual = pair.tokens(grid.direction)
    rates = grid.role_rates

    def stats(values: np.ndarray) -> dict[str, Any]:
        mean, std = kept_stats(values, grid.keep, grid.reported)
        return {"mean": plain(mean, None), "std": plain(std, None)}

    return {
        "name": name, "seed": seed, "contrast": grid.contrast, "variant": grid.variant, "direction": grid.direction,
        "gloss": gloss(grid.direction), "offset": grid.offset, "figure": f"{file_stem(name)}.png", "arrays": f"{file_stem(name)}.npz",
        "original": SENTENCE_NAMES[grid.direction][0], "counterfactual": SENTENCE_NAMES[grid.direction][1],
        "n_pairs": grid.n_pairs, "n_kept": grid.n_kept, "min_kept": grid.min_kept, "reported": grid.reported, "kept_text": grid.kept_text,
        "site_labels": list(grid.row_labels),
        "columns": [{"name": column.name, "position": column.position, "position_counterfactual": column.position_counterfactual,
                     "same_index": column.same_index, "token": original[column.position],
                     "token_counterfactual": counterfactual[column.position_counterfactual]} for column in grid.columns],
        "not_patched": [{"position": position, "token": original[position]} for position in grid.not_patched],
        "not_patched_from": [{"position": position, "token": counterfactual[position]} for position in grid.not_patched_from],
        "layout": {"swap": grid.swap, "verb": grid.verb, "j": grid.j, "n_original": grid.n_original, "n_counterfactual": grid.n_counterfactual,
                   "read": grid.read, "read_counterfactual": grid.read_counterfactual},
        "pair0": {"kept": bool(grid.keep[0]), "original": {"tokens": list(original)}, "counterfactual": {"tokens": list(counterfactual)},
                  "shared_verb": pair.layout.shared_verb, "swapped_verb": pair.layout.swapped_verb, "adjective": pair.layout.adjective,
                  "noun": pair.layout.noun},
        "m2": {"mean": plain(grid.m2_mean, None), "std": plain(grid.m2_std, None), "verdict": grid.m2_verdict.tolist(),
               "ld_original": stats(grid.ld_original), "ld_counterfactual": stats(grid.ld_counterfactual)},
        "roles": {"names": list(ROLES), "after": plain(rates, None)},
        "flip_rate": plain(rates[ROLES.index("counterfactual")], None),
        "checks": _checks(grid),
    }


def save_arrays(grid: HeadFinalGrid, path: Path) -> Path:
    """Store the per-pair arrays of a grid.

    Returns
    -------
    Path
        ``path``. Keys: those of ``HeadFinalGrid.arrays`` (floats as float32, ``top`` as int16, ``role`` as int8),
        ``column_names``, ``site_labels``, ``roles``, ``vocab``, ``tokens_original`` and ``tokens_counterfactual``
        (``[pair, position]``), and the scalars ``swap``, ``verb``, ``j``, ``read``, ``read_counterfactual``, ``offset``.

    Examples
    --------
    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     with np.load(save_arrays(blank_grid("C1", "bare", "verb_into_adj", n_pairs=3), Path(tmp) / "x.npz")) as stored:
    ...         print(stored["m2"].shape, stored["m2"].dtype, stored["positions"].tolist(), stored["positions_counterfactual"].tolist(), int(stored["read"]))
    (3, 5, 2) float32 [7, 9] [7, 8] 9
    """
    arrays = {}
    for name, values in grid.arrays().items():
        small = np.int8 if name == "role" else np.int16 if name == "top" else None
        arrays[name] = values.astype(np.float32) if values.dtype.kind == "f" else values.astype(small) if small is not None else values
    arrays["column_names"], arrays["site_labels"] = np.array([column.name for column in grid.columns]), np.array(grid.row_labels)
    arrays["roles"], arrays["vocab"] = np.array(ROLES), np.array(VOCAB.tokens)
    arrays["tokens_original"] = np.array([pair.tokens(grid.direction)[0] for pair in grid.pairs])
    arrays["tokens_counterfactual"] = np.array([pair.tokens(grid.direction)[1] for pair in grid.pairs])
    for name in ("swap", "verb", "j", "read", "read_counterfactual", "offset"):
        arrays[name] = np.array(getattr(grid, name))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    return path


def write_records(path: Path, seed: int, records: Iterable[Mapping[str, Any]]) -> Path:
    """Write the records of a seed as one JSON file, one line per grid (``attention.write_records`` with this
    module's kind; ``gridreport.read_grids`` reads it).

    Examples
    --------
    >>> import tempfile
    >>> from experiments.exp5.gridreport import read_grids
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     path = write_records(Path(tmp) / RECORDS_FILE, 42, [record(blank_grid("C1", "bare", "verb_into_adj", n_pairs=2), 42)])
    ...     print(json.loads(path.read_text())["kind"], list(read_grids(path, 42)))
    headfinal ['C1_bare_verb_into_adj_offset0']
    """
    return write_kind(path, seed, records, PREFIX)


# ----------------------------------------------------------------------------------------------------------------------
# the page
# ----------------------------------------------------------------------------------------------------------------------

def heading(rec: Mapping[str, Any]) -> str:
    """The heading of a grid's section.

    Examples
    --------
    >>> heading({"contrast": "C3", "variant": "det", "direction": "verb_into_adj", "gloss": gloss("verb_into_adj")})
    'C3, det, verb_into_adj (verb sentence copied into adjective sentence)'
    """
    return f"{rec['contrast']}, {rec['variant']}, {rec['direction']} ({rec['gloss']})"


def column_text(column: Mapping[str, Any]) -> str:
    """A column in a table's head: what it is, its token, and the two positions.

    Examples
    --------
    >>> column_text({"name": "M2 reading position", "position": 9, "position_counterfactual": 8, "token": "dog"})
    'M2 reading position `dog`: position 9, from position 8 of the counterfactual'
    >>> column_text({"name": "<sep>", "position": 7, "position_counterfactual": 7, "token": "<sep>"})
    '`<sep>`: position 7, from position 7 of the counterfactual'
    """
    what = f"`{column['token']}`" if column["name"] == SEP_COLUMN else f"{column['name']} `{column['token']}`"
    return f"{what}: position {column['position']}, from position {column['position_counterfactual']} of the counterfactual"


def m2_table(rec: Mapping[str, Any]) -> str:
    """M2 (mean ± std over the kept pairs) by site from the top and patched position.

    Examples
    --------
    >>> print(m2_table(record(blank_grid("C1", "bare", "verb_into_adj"), 42)))
    | Site | `<sep>`: position 7, from position 7 of the counterfactual | M2 reading position `dog`: position 9, from position 8 of the counterfactual |
    |---|---|---|
    | Layer 3 | – | – |
    | Layer 2 | – | – |
    | Layer 1 | – | – |
    | Layer 0 | – | – |
    | Embedding | – | – |
    """
    head = ["Site"] + [column_text(column) for column in rec["columns"]]
    lines = ["| " + " | ".join(head) + " |", "|---" * len(head) + "|"]
    for s in reversed(range(len(rec["site_labels"]))):
        cells = [mean_std_text(rec["m2"]["mean"][s][c], rec["m2"]["std"][s][c]) for c in range(len(rec["columns"]))]
        lines.append("| " + " | ".join([rec["site_labels"][s]] + cells) + " |")
    return "\n".join(lines)


def roles_table(rec: Mapping[str, Any]) -> str:
    """The rates of the top prediction at the M2 reading position after the patch (original's word / counterfactual's
    word / another word), by site from the top and patched position.

    Examples
    --------
    >>> print(roles_table(record(blank_grid("C1", "bare", "verb_into_adj"), 42)).splitlines()[2])
    | Layer 3 | – / – / – | – / – / – |
    """
    head = ["Site"] + [f"{'`<sep>`' if column['name'] == SEP_COLUMN else column['name']} (position {column['position']})" for column in rec["columns"]]
    lines = ["| " + " | ".join(head) + " |", "|---" * len(head) + "|"]
    after = rec["roles"]["after"]
    for s in reversed(range(len(rec["site_labels"]))):
        cells = [" / ".join("–" if after[role][s][c] is None else f"{after[role][s][c]:.2f}" for role in range(len(ROLES)))
                 for c in range(len(rec["columns"]))]
        lines.append("| " + " | ".join([rec["site_labels"][s]] + cells) + " |")
    return "\n".join(lines)


def cells_text(rec: Mapping[str, Any], wanted: str) -> str:
    """The cells of M2 with a verdict, by column and then by site from the bottom; ``none`` when there is none.

    The cell of the M2 reading position after the last layer is 1 by construction (module docstring) and is marked as
    such, so that it is not read as a finding.

    Examples
    --------
    >>> rec = {"site_labels": ["Embedding", "Layer 0", "Layer 1"], "columns": [{"name": "<sep>", "position": 7}, {"name": "M2 reading position", "position": 9}],
    ...        "m2": {"mean": [[0.0, 0.3], [0.1, 0.8], [0.0, 1.0]], "std": [[0.0, 0.1], [0.0, 0.0], [0.0, 0.0]],
    ...               "verdict": [["none", "partial"], ["none", "carries"], ["none", "carries"]]}}
    >>> cells_text(rec, "carries")
    'M2 reading position (position 9): Layer 0 0.80 ± 0.00, Layer 1 1.00 ± 0.00 (1 by construction)'
    >>> cells_text(rec, "partial")
    'M2 reading position (position 9): Embedding 0.30 ± 0.10'
    """
    assert wanted in VERDICTS, wanted
    found, last = [], len(rec["site_labels"]) - 1
    for c, column in enumerate(rec["columns"]):
        cells = [f"{label} {mean_std_text(rec['m2']['mean'][s][c], rec['m2']['std'][s][c])}"
                 + (" (1 by construction)" if s == last and column["name"] == READ_COLUMN else "")
                 for s, label in enumerate(rec["site_labels"]) if rec["m2"]["verdict"][s][c] == wanted]
        if cells:
            found.append(f"{column['name']} (position {column['position']}): {', '.join(cells)}")
    return "; ".join(found) or "none"


def grid_section(rec: Mapping[str, Any]) -> str:
    """The section of one grid: what was patched from where, the table of M2, the cells that carry and the partial
    cells, the rates of the top prediction, and the figure. A grid that is not reported has its kept count and no numbers.

    Examples
    --------
    >>> print(grid_section(record(blank_grid("C1", "bare", "verb_into_adj"), 42)))
    ### C1, bare, verb_into_adj (verb sentence copied into adjective sentence)
    <BLANKLINE>
    0 of 64 pairs translated: fewer than 16, not reported.
    """
    lines = [f"### {heading(rec)}", ""]
    if not rec["reported"]:
        return "\n".join(lines + [f"{rec['kept_text']}: fewer than {rec['min_kept']}, not reported."])
    at, pair = rec["layout"], rec["pair0"]
    notes = [f"M2 (`logit({pair['swapped_verb']}) − logit({pair['shared_verb']})` in pair 0, normalized; 0 = original, 1 = counterfactual) is read "
             f"at position {at['read']} of the original, the M2 reading position, after the noun `{pair['noun']}`. The counterfactual's own M2 "
             f"reading position is {at['read_counterfactual']}."]
    for key, text in (("not_patched", "Not patched: position {position} of the original (`{token}`), which has no aligned position in the counterfactual."),
                      ("not_patched_from", "Not patched from: position {position} of the counterfactual (`{token}`), which has no aligned "
                                           "position in the original.")):
        notes += [text.format(**entry) for entry in rec[key]]
    differing = [column["name"] for column in rec["columns"] if not column["same_index"]]
    if differing:
        notes.append(f"The two positions differ in index for: {', '.join(differing)}. There the copied vector carries the counterfactual's "
                     "position, so the Embedding cell is not 0 by construction.")
    lines += [f"{rec['kept_text']}. Original: {rec['original']}; counterfactual: {rec['counterfactual']}. Pair 0:", "",
              f"- original: `{' '.join(pair['original']['tokens'])}`", f"- counterfactual: `{' '.join(pair['counterfactual']['tokens'])}`", "",
              " ".join(notes)]
    lines += ["", m2_table(rec), "",
              f"- M2 carries (mean at least {CARRIES}): {cells_text(rec, VERDICTS[0])}",
              f"- M2 is partial (mean at least {PARTIAL}): {cells_text(rec, VERDICTS[1])}", "",
              f"Top prediction at position {at['read']} after the patch, as shares of the kept pairs: the original's word / the counterfactual's "
              "word / another word.", "", roles_table(rec), "", f"![head-final residual patch, {heading(rec)}]({rec['figure']})"]
    return "\n".join(lines)


def check_passes(rec: Mapping[str, Any], tolerance: float = CHECK_TOLERANCE) -> bool | None:
    """Whether the values of a grid known by construction are what they must be; None for a grid that is not reported.

    Examples
    --------
    >>> check_passes({"reported": True, "checks": {"last_site_at_read": [0.99999, 1.00001], "last_site_elsewhere": 1e-6, "embedding_same_index": None}})
    True
    >>> check_passes({"reported": True, "checks": {"last_site_at_read": [0.9, 1.0], "last_site_elsewhere": 0.0, "embedding_same_index": 0.0}})
    False
    >>> check_passes({"reported": False, "checks": {}}) is None
    True
    """
    if not rec["reported"]:
        return None
    checks = rec["checks"]
    low, high = checks["last_site_at_read"]
    zeros = [checks["last_site_elsewhere"]] + ([] if checks["embedding_same_index"] is None else [checks["embedding_same_index"]])
    return abs(low - 1.0) <= tolerance and abs(high - 1.0) <= tolerance and all(value <= tolerance for value in zeros)


def checks_table(records: Sequence[Mapping[str, Any]]) -> str:
    """The construction checks of every grid, every offset.

    Examples
    --------
    >>> print(checks_table([record(blank_grid("C1", "bare", "verb_into_adj"), 42)]).splitlines()[2])
    | C1_bare_verb_into_adj_offset0 | not reported | not reported | not reported |
    """
    lines = ["| Grid | M2 at (M2 reading position, Layer 3), smallest and largest kept pair (1 by construction) | Largest absolute M2 at the other "
             "positions after Layer 3 (0 by construction) | Largest absolute M2 at the Embedding where the two positions have one index (0 by "
             "construction) |", "|---|---|---|---|"]
    for rec in records:
        checks = rec["checks"]
        if not rec["reported"]:
            lines.append(f"| {rec['name']} | not reported | not reported | not reported |")
            continue
        same = "no such column" if checks["embedding_same_index"] is None else f"{checks['embedding_same_index']:.1e}"
        lines.append(f"| {rec['name']} | {checks['last_site_at_read'][0]:.6f} to {checks['last_site_at_read'][1]:.6f} | "
                     f"{checks['last_site_elsewhere']:.1e} | {same} |")
    return "\n".join(lines)


def page(records: Iterable[Mapping[str, Any]], seed: int, main_offset: int = MAIN_OFFSET) -> str:
    """The page of a seed, from the records alone: the grids of the main offset one by one, then the checks of every grid.

    Examples
    --------
    >>> print(page([record(blank_grid("C1", "bare", "verb_into_adj"), 42)], 42).splitlines()[0])
    # Experiment 5, seed 42: the head-final residual patch
    """
    records = sorted(records, key=order)
    passed = [check_passes(rec) for rec in records]
    reported = [value for value in passed if value is not None]
    verdict_line = ("No grid is reported." if not reported else
                    f"All {len(reported)} reported grids pass (tolerance {CHECK_TOLERANCE:g})." if all(reported) else
                    f"{reported.count(False)} of {len(reported)} reported grids FAIL (tolerance {CHECK_TOLERANCE:g}).")
    lines = [f"# Experiment 5, seed {seed}: the head-final residual patch", "",
             "Written by `run_headfinal.py` from `headfinal.json`. The counterfactual's residual stream is written into the original at one "
             "position from `<sep>` on and one site, and M2 (`logit(swapped verb) − logit(shared verb)`, normalized) is read at the M2 reading "
             "position, the head-final position that holds the relative clause's noun. The patched positions are `<sep>`, every head-final word "
             "before the first one on which the two translations differ, and the M2 reading position itself, each patched from the "
             "counterfactual's aligned position. The copied vector is the counterfactual's as it is: where the two positions differ in index it "
             "carries the counterfactual's position, at the Embedding as at every other site. The adjective's own head-final position in the "
             "adjective sentence has no aligned position in the verb sentence and is not patched. Statistics are over the kept pairs (both "
             f"sentences translated); a grid with fewer than {MIN_KEPT} kept pairs is not reported. Offset {main_offset} only; the other offsets "
             "are in `headfinal.json`.", "",
             f"## Grids at offset {main_offset}", ""]
    for rec in records:
        if rec["offset"] == main_offset:
            lines += [grid_section(rec), ""]
    lines += ["## Checks, every grid", "",
              "After Layer 3 the logits at a position are a function of the stream at that position alone, so the cell of the M2 reading position "
              "is 1 and the cells of the other positions are 0. At the Embedding a position with the same token and the same index holds the "
              f"same vector in both runs, so its cell is 0. {verdict_line}", "", checks_table(records)]
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------------------------------------------------
# the figure
# ----------------------------------------------------------------------------------------------------------------------

def title(rec: Mapping[str, Any]) -> str:
    """The title of a grid's heat map: what was run, how many pairs are kept, and what is measured where.

    Examples
    --------
    >>> print(title(record(blank_grid("C1", "bare", "verb_into_adj"), 42)))
    Head-final residual patch, seed 42, C1, bare, verb_into_adj (verb sentence copied into adjective sentence), offset 0: 0 of 64 pairs translated
    M2 read at position 9 of the original, after the noun "dog"; pair 0: logit("kicks") − logit("touches"), normalized (0 = original, 1 = counterfactual)
    """
    pair = rec["pair0"]
    return (f"Head-final residual patch, seed {rec['seed']}, {heading(rec)}, offset {rec['offset']}: {rec['kept_text']}\n"
            f"M2 read at position {rec['layout']['read']} of the original, after the noun \"{pair['noun']}\"; pair 0: "
            f"logit(\"{pair['swapped_verb']}\") − logit(\"{pair['shared_verb']}\"), normalized (0 = original, 1 = counterfactual)")


def draw(rec: Mapping[str, Any], path: Path) -> Path:
    """Draw the heat map of a grid from its record and save it as a PNG.

    Rows are the five sites, bottom to top; columns are the patched positions, named above the heat map, with the
    position and pair 0's token in the original and in the counterfactual under each. A cell shows the mean of M2
    over the kept pairs and, under it, the population standard deviation (where it is at least 0.005). The colour is
    the mean clipped to 0 .. 1 (the palette of ``residualpatching.heatmap``); the printed numbers are not clipped. A
    grid that is not reported is grey and states the kept count.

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
    ...     draw(record(blank_grid("C1", "bare", "verb_into_adj"), 42), Path(tmp) / "blank.png").name
    'blank.png'
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    shown, n_sites = rec["columns"], len(rec["site_labels"])
    n_columns = len(shown)
    cmap = LinearSegmentedColormap.from_list("seq", list(COLOURS))
    mean = np.array([[np.nan if value is None else value for value in row] for row in rec["m2"]["mean"]], dtype=float)
    std = np.array([[np.nan if value is None else value for value in row] for row in rec["m2"]["std"]], dtype=float)
    fig, ax = plt.subplots(figsize=(max(MIN_FIGURE_WIDTH, 1.5 * n_columns + 3.4), n_sites * CELL_HEIGHT + 2.2), layout="constrained",
                           facecolor="white")
    ax.imshow(np.nan_to_num(mean), cmap=cmap, vmin=0, vmax=1, aspect="auto", origin="lower")
    if rec["reported"]:
        for site in range(n_sites):
            for column in range(n_columns):
                value, spread = mean[site, column], std[site, column]
                if not np.isfinite(value):
                    ax.axvspan(column - 0.5, column + 0.5, site / n_sites, (site + 1) / n_sites, color=GREY, zorder=2)
                    ax.text(column, site, "–", ha="center", va="center", fontsize=7, color="black", zorder=3)
                    continue
                colour = "white" if value > WHITE_TEXT_ABOVE else "black"
                with_spread = bool(spread >= SPREAD_SHOWN_FROM)
                ax.text(column, site + 0.12 * with_spread, cell_text(value), ha="center", va="center", fontsize=7, color=colour)
                if with_spread:
                    ax.text(column, site - 0.2, f"±{spread:.2f}", ha="center", va="center", fontsize=6, color=colour)
    else:
        ax.axvspan(-0.5, n_columns - 0.5, color=GREY, zorder=2)
        ax.text((n_columns - 1) / 2, (n_sites - 1) / 2, f"{rec['kept_text']}\nfewer than {rec['min_kept']}: not reported", ha="center",
                va="center", fontsize=9, color="black", zorder=3, linespacing=1.5)
    ax.set_xlim(-0.5, n_columns - 0.5)
    ax.set_ylim(-0.5, n_sites - 0.5)
    labels = [f"{column['position']} {column['token']}\n{column['position_counterfactual']} {column['token_counterfactual']}" for column in shown]
    ax.set_xticks([-0.5, *range(n_columns)])  # the tick on the left edge names the two lines
    ax.set_xticklabels(["Original\nCounterfactual", *labels], fontsize=7)
    ax.get_xticklabels()[0].set_ha("right")
    ax.set_yticks(range(n_sites))
    ax.set_yticklabels(rec["site_labels"], fontsize=8)
    ax.tick_params(length=0)
    marks = ax.secondary_xaxis("top")
    marks.set_xticks(range(n_columns))
    marks.set_xticklabels([column["name"] for column in shown], fontsize=7, fontstyle="italic")
    marks.tick_params(length=0, pad=2)
    for edge in (*ax.spines.values(), *marks.spines.values()):
        edge.set_visible(False)
    ax.set_xlabel("Patched position: its index and pair 0's token in the original, and the position of the counterfactual it is patched from",
                  fontsize=9, color="black")
    ax.set_ylabel("Patch Layer", fontsize=9, color="black")
    bar = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1)), ax=ax, fraction=0.03, pad=0.01, ticks=[0.0, PARTIAL, CARRIES, 1.0])
    bar.ax.set_yticklabels(["0.0 original", f"{PARTIAL} partial", f"{CARRIES} carries", "1.0 counterfactual"], fontsize=7)
    bar.ax.tick_params(length=2)
    bar.set_label("M2, normalized (mean over the kept pairs)", fontsize=8, color="black")
    bar.outline.set_visible(False)
    fig.suptitle(title(rec), fontsize=9.5, color="black", linespacing=1.35)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=PNG_DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path
