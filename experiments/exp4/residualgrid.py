"""The residual-stream grid of Experiment 4: minimal pairs patched at every site and position, scored at ``<sep>``.

The grid is the paper's (Sec 4.1, ``residualpatching.patch.patch_grid``) run on the minimal pairs of
``residualpatching.counterfactuals.minimal_pairs_for_frame``: original and counterfactual differ only at head-initial
position 1 (a determiner versus an adjective on the matrix subject), so the gold tokens at ``<sep>`` are the
original's words at two positions, and LogitDif there says whether the patched run starts its translation at the
counterfactual's position (1) or the original's (0). Only the first prediction position is drawn; the grid holds
every prediction position for later use.

Pairs the model mistranslates (either sentence, at the offset of the run) are left out of the statistics and
counted. Import-only; ``run_residual_grid.py`` is the command.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from jaxtyping import Bool, Float

from experiments.exp4.config import CARRIES, MIN_KEPT, N_PAIRS, PARTIAL, TITLE, construction_name
from grammar.vocab import sequence
from residualpatching.counterfactuals import SUBJECT_PATH, CounterfactualPair, minimal_pairs_for_frame, word_source
from residualpatching.heatmap import draw_heatmap
from residualpatching.hf_patch import site_names
from residualpatching.metrics import gold_tokens, logit_dif, mean_std_over_pairs, sentence_correct, top_tokens
from residualpatching.patch import ResidualPatchResult, patch_grid

if TYPE_CHECKING:  # imported lazily elsewhere: importing transformer_lens takes several seconds
    from transformer_lens import TransformerBridge


@dataclass(frozen=True)
class GridRun:
    """One grid: a frame, a direction, an offset, and what is read off it at ``<sep>``.

    Parameters
    ----------
    frame_id, direction : str
    offset : int
    result : ResidualPatchResult
        The full grid, every prediction position.
    keep : Bool[np.ndarray, " pair"]
        Pairs whose two sentences the model translates correctly at this offset; the others enter no statistic.
    source_position : int
        Head-initial position the original's head-final side starts with (its gold token at ``<sep>``).
    target_position : int
        The same for the counterfactual: where a successful patch makes the original run start.
    mean, std : Float[np.ndarray, "site position"]
        LogitDif at ``<sep>`` over the kept pairs, mean and population standard deviation (``ddof=0``), NaN after
        ``<sep>``. Rows are the sites bottom to top (``row_labels``), columns the patched positions from ``<bos>``.
    flip : Float[np.ndarray, "site position"]
        Fraction of kept pairs whose top token at ``<sep>`` is the counterfactual's gold token (the secondary measure).
    row_labels : tuple[str, ...]
        ``Embedding``, ``Layer 0``, ...
    scored_word : int
        The head-final word the grid is scored at (``CounterfactualPair.scored_word``): 0 for ``<sep>``.

    Examples
    --------
    >>> run = GridRun("F007", "det_to_adj", 0, None, np.ones(2, bool), 1, 5, np.zeros((5, 11)), np.zeros((5, 11)),
    ...               np.zeros((5, 11)), ("Embedding", "Layer 0", "Layer 1", "Layer 2", "Layer 3"))
    >>> run.n_kept, run.prediction_position, run.sep
    (2, 10, 10)
    >>> GridRun("F010obj", "det_to_adj", 0, None, np.ones(2, bool), 4, 8, np.zeros((5, 13)), np.zeros((5, 13)),
    ...         np.zeros((5, 13)), ("Embedding",), scored_word=2).sep
    10
    """

    frame_id: str
    direction: str
    offset: int
    result: ResidualPatchResult | None
    keep: np.ndarray
    source_position: int
    target_position: int
    mean: np.ndarray
    std: np.ndarray
    flip: np.ndarray
    row_labels: tuple[str, ...]
    scored_word: int = 0

    @property
    def n_kept(self) -> int:
        """Pairs that enter the statistics."""
        return int(self.keep.sum())

    @property
    def prediction_position(self) -> int:
        """The scored query, ``<sep> + scored_word``: one less than the number of columns of ``mean``."""
        return self.mean.shape[1] - 1

    @property
    def sep(self) -> int:
        """The position of ``<sep>``."""
        return self.prediction_position - self.scored_word

    @property
    def swapped_position(self) -> int:
        """Where the two sentences differ: the determiner sentence's start, which is the original's in ``det_to_adj``
        and the counterfactual's in ``adj_to_det``."""
        return self.source_position if self.direction == "det_to_adj" else self.target_position


def flip_rate(result: ResidualPatchResult, keep: Bool[np.ndarray, " pair"], k: int) -> Float[np.ndarray, "site position"]:
    """Fraction of kept pairs whose top token at prediction position ``k`` is the counterfactual's gold token.

    Parameters
    ----------
    result : ResidualPatchResult
    keep : Bool[np.ndarray, " pair"]
    k : int
        Index into ``result.prediction_positions``.

    Returns
    -------
    Float[np.ndarray, "site position"]
        NaN where the patch is after the prediction position.

    Examples
    --------
    >>> ids = np.array([[1, 5, 2, 5]]); logits = np.zeros((1, 1, 3, 1, 6)); logits[0, 0, 2, 0, 4] = 1.0  # patched at 2 predicts token 4
    >>> result = ResidualPatchResult("F", (("<bos>", "cat", "<sep>", "cat"),), ids, np.array([[1, 4, 2, 4]]), (2,), (1,), ("noun",),
    ...                              np.zeros((1, 4, 6)), np.zeros((1, 4, 6)), logits, ("blocks.0.hook_resid_pre",))
    >>> flip_rate(result, np.array([True]), 0).tolist()
    [[0.0, 0.0, 1.0]]
    """
    _, gold_counterfactual = gold_tokens(result)
    hit = (top_tokens(result.logits[..., k, :]) == gold_counterfactual[:, None, None, k]).astype(np.float32)  # [pair, site, position]
    hit[np.isnan(result.logits[..., k, 0])] = np.nan
    hit[~keep] = np.nan
    with warnings.catch_warnings():  # a column that is NaN in every pair (after the prediction position) stays NaN
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(hit, axis=0)


def grid_run(bridge: TransformerBridge, frame_id: str, direction: str, offset: int, n_pairs: int = N_PAIRS,
             rc_adverb: bool = False, noun_path: str = SUBJECT_PATH) -> GridRun:
    """Patch the minimal pairs of a frame in one direction at one offset and read the ``<sep>`` statistics.

    Parameters
    ----------
    bridge : TransformerBridge
        From ``residualpatching.model.load_bridge``.
    frame_id, direction : str
    offset : int
    n_pairs : int
    rc_adverb : bool
        The variant with an adverb in the DP's relative clause (``counterfactuals.minimal_pairs_for_frame``).
    noun_path : str
        The DP the pairs differ at; the grid is scored at that DP's first head-final word.

    Returns
    -------
    GridRun

    Raises
    ------
    RuntimeError
        When fewer than ``config.MIN_KEPT`` pairs are translated correctly.

    Examples
    --------
    >>> from residualpatching.model import load_bridge
    >>> run = grid_run(load_bridge(), "F007", "det_to_adj", 0)  # about 4 s on 2 CPU threads  # doctest: +SKIP
    >>> run.n_kept, run.source_position, run.target_position, run.mean.shape  # doctest: +SKIP
    (32, 1, 5, (5, 11))
    """
    pairs = minimal_pairs_for_frame(frame_id, direction, n_pairs, rc_adverb, noun_path)
    result = patch_grid(bridge, pairs, offset=offset, same_layout=False)
    keep = sentence_correct(result)
    if keep.sum() < MIN_KEPT:
        raise RuntimeError(f"{frame_id} {direction} offset {offset}: only {int(keep.sum())} of {n_pairs} pairs translated correctly")
    k = pairs[0].scored_word  # the prediction position scored: <sep> for the subject, <sep> + 2 for the object
    # At other prediction positions the two gold tokens can coincide (0 / 0, NaN); the scored one never has that, by construction
    with np.errstate(invalid="ignore"):
        mean, std = mean_std_over_pairs(logit_dif(result), keep)  # [site, position, prediction]
    p = result.prediction_positions[k]
    return GridRun(construction_name(frame_id, rc_adverb, noun_path), direction, offset, result, keep, word_source(pairs[0].original, k),
                   word_source(pairs[0].counterfactual, k), mean[:, : p + 1, k], std[:, : p + 1, k],
                   flip_rate(result, keep, k)[:, : p + 1], tuple(site_names(len(result.sites) - 1)), k)


def title(run: GridRun) -> str:
    """The heat map's title: frame, direction, offset, and pair 0's two gold tokens with their positions.

    Parameters
    ----------
    run : GridRun

    Returns
    -------
    str

    Examples
    --------
    >>> from residualpatching.model import load_bridge
    >>> title(grid_run(load_bridge(), "F007", "det_to_adj", 0))  # doctest: +SKIP
    'Residual Stream Patching, F007 det_to_adj, offset 0: Predict First Head-Final Word "every" (pos 5) vs. "this" (pos 1)'
    """
    tokens = run.result.tokens_original[0]
    counterfactual = run.result.ids_counterfactual[0]
    from grammar.vocab import VOCAB

    p = run.prediction_position
    which = {0: "First", 1: "Second", 2: "Third"}.get(run.scored_word, f"{run.scored_word + 1}th")
    return TITLE.format(frame=run.frame_id, direction=run.direction, offset=run.offset, counterfactual=VOCAB.decode([int(counterfactual[p + 1])])[0],
                        target=run.target_position, original=tokens[p + 1], source=run.source_position, which=which)


def draw(run: GridRun, path: Path, label: str = "") -> Path:
    """Draw the ``<sep>`` heat map of a run, columns labelled with pair 0's two sentences, and save PNG and PDF.

    Parameters
    ----------
    run : GridRun
    path : Path
        The PNG; the PDF is written next to it. Missing parent folders are created.
    label : str, optional
        Prepended to the title, e.g. ``"seed 44, "``.

    Returns
    -------
    Path
        ``path``.

    Examples
    --------
    >>> import tempfile
    >>> from residualpatching.model import load_bridge
    >>> with tempfile.TemporaryDirectory() as tmp:  # doctest: +SKIP
    ...     draw(grid_run(load_bridge(), "F007", "det_to_adj", 0), Path(tmp) / "F007_det_to_adj_offset0.png").name
    'F007_det_to_adj_offset0.png'
    """
    from grammar.vocab import VOCAB

    original = run.result.tokens_original[0]
    counterfactual = tuple(VOCAB.decode(run.result.ids_counterfactual[0].tolist()))
    path.parent.mkdir(parents=True, exist_ok=True)
    # <bos> is left out; the labels run to the end of the sequence, so the positions after <sep> are the grey band
    return draw_heatmap(run.mean[:, 1:], run.std[:, 1:], original[1:], counterfactual[1:], path, run.row_labels, label + title(run))


@dataclass(frozen=True)
class Cell:
    """One cell of a grid at or above a cutoff.

    Examples
    --------
    >>> Cell("Layer 1", 5, 0.73, 0.04, 0.8)
    Cell(site='Layer 1', position=5, mean=0.73, std=0.04, flip=0.8)
    """

    site: str
    position: int
    mean: float
    std: float
    flip: float


def cells_above(run: GridRun, threshold: float) -> list[Cell]:
    """Every cell of the ``<sep>`` grid whose mean LogitDif is at least the threshold, by position then site.

    Parameters
    ----------
    run : GridRun
    threshold : float

    Returns
    -------
    list[Cell]

    Examples
    --------
    >>> mean = np.zeros((2, 4)); mean[1, 2] = 0.9; mean[0, 3] = 0.3
    >>> run = GridRun("F", "det_to_adj", 0, None, np.ones(1, bool), 1, 2, mean, mean / 10, mean > 0.5, ("Embedding", "Layer 0"))
    >>> cells_above(run, 0.5)
    [Cell(site='Layer 0', position=2, mean=0.9, std=0.09, flip=1.0)]
    >>> [cell.position for cell in cells_above(run, 0.2)]
    [2, 3]
    """
    found = []
    for position in range(run.mean.shape[1]):
        for s, site in enumerate(run.row_labels):
            value = run.mean[s, position]
            if not np.isnan(value) and value >= threshold:
                found.append(Cell(site, position, round(float(value), 4), round(float(run.std[s, position]), 4),
                                  round(float(run.flip[s, position]), 4)))
    return found


def verdict(run: GridRun) -> str:
    """Which reading of ``config`` the grid supports: (B) if a position other than the swapped position (where the two
    sentences differ: the original's start in ``det_to_adj``, the counterfactual's in ``adj_to_det``) and the prediction
    side (``<sep>`` and the head-final positions up to the scored query) carries the fact.

    Parameters
    ----------
    run : GridRun

    Returns
    -------
    str
        One line naming the carrying positions outside the trivial set at :data:`CARRIES` and at :data:`PARTIAL`.

    Examples
    --------
    >>> mean = np.zeros((2, 4)); mean[1, 2] = 0.9; mean[0, 1] = 1.0; mean[1, 3] = 1.0
    >>> run = GridRun("F", "det_to_adj", 0, None, np.ones(1, bool), 1, 2, mean, mean / 10, mean > 0.5, ("Embedding", "Layer 0"))
    >>> verdict(run)
    '(B): positions other than 1 and <sep> carry the fact at 0.5: [2]; at 0.2: [2]'
    >>> mean[1, 2] = 0.0
    >>> verdict(run)
    '(A): no position other than 1 and <sep> reaches 0.2'

    Scored at a later head-final word, the trivial set is the source and every position from ``<sep>`` to the query:

    >>> mean = np.zeros((2, 6)); mean[1, 2] = 1.0; mean[1, 4] = 1.0; mean[1, 5] = 1.0
    >>> verdict(GridRun("F", "det_to_adj", 0, None, np.ones(1, bool), 2, 3, mean, mean / 10, mean > 0.5, ("Embedding", "Layer 0"), scored_word=1))
    '(A): no position other than 2 and 4..5 reaches 0.2'

    In ``adj_to_det`` the swapped position is the counterfactual's start, the target:

    >>> verdict(GridRun("F", "adj_to_det", 0, None, np.ones(1, bool), 3, 2, mean, mean / 10, mean > 0.5, ("Embedding", "Layer 0"), scored_word=1))
    '(A): no position other than 2 and 4..5 reaches 0.2'
    """
    swapped = run.swapped_position
    trivial = {swapped} | set(range(run.sep, run.prediction_position + 1))
    side = "<sep>" if run.scored_word == 0 else f"{run.sep}..{run.prediction_position}"
    strong = sorted({cell.position for cell in cells_above(run, CARRIES)} - trivial)
    weak = sorted({cell.position for cell in cells_above(run, PARTIAL)} - trivial)
    if strong:
        return f"(B): positions other than {swapped} and {side} carry the fact at {CARRIES}: {strong}; at {PARTIAL}: {weak}"
    if weak:
        return f"(A) at {CARRIES}, but partial cells outside {swapped} and {side} at {PARTIAL}: {weak}"
    return f"(A): no position other than {swapped} and {side} reaches {PARTIAL}"


def offset_differences(runs: Sequence[GridRun]) -> list[tuple[int, float]]:
    """Largest absolute difference in mean LogitDif between each run and the first, cell by cell.

    Parameters
    ----------
    runs : Sequence[GridRun]
        Runs of one frame and direction at different offsets, the main offset first.

    Returns
    -------
    list[tuple[int, float]]
        ``(offset, max |mean - mean_first|)`` for every run after the first.

    Examples
    --------
    >>> mean = np.zeros((2, 3)); other = mean.copy(); other[1, 1] = 0.07
    >>> runs = [GridRun("F", "d", o, None, np.ones(1, bool), 1, 2, m, m, m, ("Embedding", "Layer 0")) for o, m in ((0, mean), (50, other))]
    >>> offset_differences(runs)
    [(50, 0.07)]
    """
    first = runs[0].mean
    return [(run.offset, round(float(np.nanmax(np.abs(run.mean - first))), 4)) for run in runs[1:]]


def grid_markdown(run: GridRun) -> str:
    """The ``<sep>`` grid of a run as a Markdown table, mean ± std and the flip rate per cell.

    Parameters
    ----------
    run : GridRun

    Returns
    -------
    str

    Examples
    --------
    >>> mean = np.array([[0.0, 1.0, np.nan]]); run = GridRun("F", "d", 0, None, np.ones(1, bool), 1, 2, mean, mean * 0, mean, ("Embedding",))
    >>> print(grid_markdown(run))
    | site | 0 | 1 | 2 |
    |---|---|---|---|
    | Embedding | 0.000 ± 0.000 (flip 0.00) | 1.000 ± 0.000 (flip 1.00) | – |
    """
    columns = range(run.mean.shape[1])
    lines = ["| site | " + " | ".join(str(c) for c in columns) + " |", "|---|" + "---|" * len(columns)]
    for s in reversed(range(len(run.row_labels))):
        cells = []
        for c in columns:
            value = run.mean[s, c]
            cells.append("–" if np.isnan(value) else f"{value:.3f} ± {run.std[s, c]:.3f} (flip {run.flip[s, c]:.2f})")
        lines.append(f"| {run.row_labels[s]} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def report(runs: Mapping[str, Sequence[GridRun]]) -> str:
    """The Markdown report of one frame: per direction, kept pairs, verdict, carrying cells, offset differences, grids.

    Parameters
    ----------
    runs : Mapping[str, Sequence[GridRun]]
        Direction -> its runs, the main offset first.

    Returns
    -------
    str

    Examples
    --------
    >>> mean = np.zeros((1, 3)); mean[0, 1] = 1.0
    >>> run = GridRun("F", "det_to_adj", 0, None, np.ones(3, bool), 1, 2, mean, mean * 0, mean, ("Embedding",))
    >>> print(report({"det_to_adj": [run]}).splitlines()[0])
    # F: residual-stream grid at <sep>, minimal pairs
    """
    first = next(iter(runs.values()))[0]
    out = [f"# {first.frame_id}: residual-stream grid at <sep>, minimal pairs", ""]
    for direction, direction_runs in runs.items():
        main = direction_runs[0]
        out += [f"## {direction}", "",
                f"Original starts its head-final side at position {main.source_position}, counterfactual at {main.target_position}."
                if main.scored_word == 0 else
                f"Scored at head-final word {main.scored_word} (position {main.prediction_position}; <sep> is {main.sep}): the original's word "
                f"there comes from position {main.source_position}, the counterfactual's from {main.target_position}.",
                f"Pairs kept per offset: " + ", ".join(f"{run.offset}: {run.n_kept}/{len(run.keep)}" for run in direction_runs) + ".",
                f"Verdict at offset {main.offset}: {verdict(main)}", ""]
        for name, threshold in (("Carrying cells", CARRIES), ("Partial cells", PARTIAL)):
            cells = [cell for cell in cells_above(main, threshold) if name == "Carrying cells" or cell.mean < CARRIES]
            out.append(f"{name} (mean LogitDif >= {threshold}" + (f", < {CARRIES}" if name == "Partial cells" else "") + "):")
            out += [f"- position {cell.position}, {cell.site}: {cell.mean:.3f} ± {cell.std:.3f}, flip {cell.flip:.2f}" for cell in cells] or ["- none"]
            out.append("")
        if len(direction_runs) > 1:
            out.append("Largest |difference| in mean LogitDif from offset " + str(main.offset) + ": "
                       + ", ".join(f"offset {o}: {d:.3f}" for o, d in offset_differences(direction_runs)) + ".")
            out.append("")
        for run in direction_runs:
            out += [f"### offset {run.offset}", "", grid_markdown(run), ""]
    return "\n".join(out)


def save_logit_dif(runs: Mapping[str, Sequence[GridRun]], path: Path) -> Path:
    """Store LogitDif of every pair, site, position and prediction position of every run, and the kept masks.

    Parameters
    ----------
    runs : Mapping[str, Sequence[GridRun]]
    path : Path
        A compressed ``.npz``.

    Returns
    -------
    Path
        Keys ``<direction>_offset<o>_logit_dif`` (``[pair, site, position, prediction]``), ``..._keep``,
        ``..._prediction_positions``; and ``sites``.

    Examples
    --------
    >>> import tempfile
    >>> from residualpatching.model import load_bridge
    >>> with tempfile.TemporaryDirectory() as tmp:  # doctest: +SKIP
    ...     save_logit_dif({"det_to_adj": [grid_run(load_bridge(), "F007", "det_to_adj", 0)]}, Path(tmp) / "x.npz").name
    'x.npz'
    """
    arrays = {}
    for direction, direction_runs in runs.items():
        for run in direction_runs:
            key = f"{direction}_offset{run.offset}"
            with np.errstate(invalid="ignore"):
                arrays[f"{key}_logit_dif"] = logit_dif(run.result).astype(np.float32)
            arrays[f"{key}_keep"] = run.keep
            arrays[f"{key}_prediction_positions"] = np.array(run.result.prediction_positions)
            arrays["sites"] = np.array(run.result.sites)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    return path


def pairs_markdown(pairs: Sequence[CounterfactualPair]) -> str:
    """The pairs as a Markdown list: original and counterfactual, head-initial side.

    Examples
    --------
    >>> print(pairs_markdown(minimal_pairs_for_frame("F007", "det_to_adj", 1)))
    - this wombat who chases every mole bites the rabbit | wild wombat who chases every mole bites the rabbit
    """
    return "\n".join(f"- {' '.join(p.original.head_initial)} | {' '.join(p.counterfactual.head_initial)}" for p in pairs)
