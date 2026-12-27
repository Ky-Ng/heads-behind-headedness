"""Seed robustness of Fig 4: residual-stream patching of other seeds and of checkpoints along training.

The paper's numbers (Fig 4, Sec 4.1) come from one model, seed 42 at step 75,000. This module repeats the patching
of Fig 4 (the frames F002 and F006, skeleton ``det``, 32 pairs) on any set of checkpoints: the other seeds of the
paper's sweep from the Hugging Face Hub, seeds trained with ``src/training/run_seeds.py``, and for each seed every
checkpoint saved along training. For each checkpoint it keeps the cells the captions of Fig 4 quote (the prediction
position and the source position at the quoted layer) and stores the whole LogitDif grid.

A weaker seed does not translate every sentence of a frame. Fig 4 averages over all 32 pairs after checking that
the model translates them (``fig4.patch_frame`` stops otherwise); here the pairs whose original or counterfactual
is mistranslated are dropped from the statistics (``metrics.sentence_correct``, as the head patching of Sec 4.2
does) and their number is recorded with every cell. Import-only; ``run_seed_robustness.py`` is the command.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from experiments.exp1migrationheads.config import FIG4_PANELS, FIG4_SKELETON, N_PAIRS, Panel
from residualpatching.counterfactuals import pairs_for_frame
from residualpatching.metrics import logit_dif, mean_std_over_pairs, sentence_correct
from residualpatching.model import hub_checkpoint, load_bridge
from residualpatching.patch import ResidualPatchResult, patch_grid

if TYPE_CHECKING:  # imported lazily elsewhere: importing transformer_lens takes several seconds
    from transformer_lens import TransformerBridge

ROW_COLUMNS: tuple[str, ...] = ("seed", "step", "panel", "frame_id", "layer", "n_kept", "prediction_mean", "prediction_std",
                                "source_mean", "source_std")
"""Columns of ``quoted_cells.csv``: the checkpoint, the panel of Fig 4 and its frame, the quoted layer, the pairs that
entered the statistics, and mean and population standard deviation of LogitDif over them at the prediction position
and at the source position."""


@dataclass(frozen=True)
class Checkpoint:
    """One checkpoint to analyse.

    Parameters
    ----------
    seed : int
    step : int
    folder : Path
        A folder with ``config.json`` and ``model.safetensors``.

    Examples
    --------
    >>> Checkpoint(43, 5_000, Path("x")).name
    's43_step005000'
    """

    seed: int
    step: int
    folder: Path

    @property
    def name(self) -> str:
        """File stem of the checkpoint's outputs: ``s<seed>_step<NNNNNN>``.

        Returns
        -------
        str

        Examples
        --------
        >>> Checkpoint(47, 75_000, Path("x")).name
        's47_step075000'
        """
        return f"s{self.seed}_step{self.step:06d}"


@dataclass(frozen=True)
class QuotedCell:
    """The cells of one panel of Fig 4 that its caption quotes, for one checkpoint.

    Parameters
    ----------
    seed, step : int
    panel : str
        ``Panel.name``.
    frame_id : str
    layer : int
        The quoted layer.
    n_kept : int
        Pairs whose two sentences the model translates; the statistics are over them.
    prediction_mean, prediction_std : float
        LogitDif at the prediction position, mean and population standard deviation over the kept pairs.
    source_mean, source_std : float
        The same at the source position.

    Examples
    --------
    >>> QuotedCell(42, 75_000, "fig4a_determiner", "F002", 3, 32, 1.0, 0.0, 0.0, 0.0).as_row()["n_kept"]
    32
    """

    seed: int
    step: int
    panel: str
    frame_id: str
    layer: int
    n_kept: int
    prediction_mean: float
    prediction_std: float
    source_mean: float
    source_std: float

    def as_row(self) -> dict[str, object]:
        """The cell as a row of ``quoted_cells.csv``.

        Returns
        -------
        dict[str, object]
            Keys :data:`ROW_COLUMNS`.

        Examples
        --------
        >>> tuple(QuotedCell(42, 75_000, "fig4a_determiner", "F002", 3, 32, 1.0, 0.0, 0.0, 0.0).as_row()) == ROW_COLUMNS
        True
        """
        return asdict(self)


def local_checkpoints(runs_dir: Path, steps: Sequence[int], architecture: str = "gpt2-4l2h256d",
                      mixture: str = "00_02_12_21_22") -> list[Checkpoint]:
    """The checkpoints of the training runs under a folder laid out as ``run_train.py`` writes it.

    Parameters
    ----------
    runs_dir : Path
        ``<runs_dir>/<mixture>/<architecture>-s<seed>/checkpoints/step<NNNNNN>/``.
    steps : Sequence[int]
        Steps to look for; a step a run has not reached is left out.
    architecture : str
    mixture : str

    Returns
    -------
    list[Checkpoint]
        Sorted by seed, then step.

    Examples
    --------
    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     folder = Path(tmp) / "00_02_12_21_22" / "gpt2-4l2h256d-s47" / "checkpoints" / "step005000"
    ...     folder.mkdir(parents=True)
    ...     _ = (folder / "config.json").write_text("{}")
    ...     [(c.seed, c.step) for c in local_checkpoints(Path(tmp), (5_000, 10_000))]
    [(47, 5000)]
    """
    found = []
    for run in sorted((runs_dir / mixture).glob(f"{architecture}-s*")):
        seed = int(run.name.rsplit("-s", 1)[1])
        for step in steps:
            folder = run / "checkpoints" / f"step{step:06d}"
            if (folder / "config.json").is_file():
                found.append(Checkpoint(seed, step, folder))
    return sorted(found, key=lambda c: (c.seed, c.step))


def hub_checkpoints(seeds: Iterable[int], steps: Sequence[int]) -> list[Checkpoint]:
    """The checkpoints of runs of the paper's sweep, downloaded from the Hub when not cached.

    Parameters
    ----------
    seeds : Iterable[int]
        Seeds 42 to 46.
    steps : Sequence[int]

    Returns
    -------
    list[Checkpoint]

    Examples
    --------
    >>> hub_checkpoints([43], [5_000])[0].name  # doctest: +SKIP
    's43_step005000'
    """
    return [Checkpoint(seed, step, hub_checkpoint(seed, step)) for seed in seeds for step in steps]


def patch_frame_tolerant(bridge: TransformerBridge, frame_id: str, skeleton: str = FIG4_SKELETON,
                         ) -> tuple[ResidualPatchResult, np.ndarray]:
    """Residual-stream patching of the pairs of a frame, with the pairs the model translates.

    Parameters
    ----------
    bridge : TransformerBridge
    frame_id : str
    skeleton : str

    Returns
    -------
    tuple[ResidualPatchResult, Bool[np.ndarray, " pair"]]
        The grid, and which pairs have both sentences translated correctly (``metrics.sentence_correct``).

    Examples
    --------
    >>> result, kept = patch_frame_tolerant(load_bridge(), "F002")  # doctest: +SKIP
    >>> result.logits.shape, int(kept.sum())  # doctest: +SKIP
    ((32, 5, 12, 5, 271), 32)
    """
    result = patch_grid(bridge, pairs_for_frame(frame_id, skeleton, N_PAIRS))
    return result, sentence_correct(result)


def quoted_cell(panel: Panel, result: ResidualPatchResult, kept: np.ndarray, seed: int, step: int) -> QuotedCell:
    """The quoted cells of one panel from a grid, averaged over the kept pairs.

    Parameters
    ----------
    panel : Panel
    result : ResidualPatchResult
        The grid of ``panel.frame_id``.
    kept : Bool[np.ndarray, " pair"]
    seed, step : int

    Returns
    -------
    QuotedCell
        NaN statistics when no pair is kept.

    Examples
    --------
    >>> result, kept = patch_frame_tolerant(load_bridge(), "F002")  # doctest: +SKIP
    >>> cell = quoted_cell(FIG4_PANELS[0], result, kept, 42, 75_000)  # doctest: +SKIP
    >>> round(cell.prediction_mean, 4), round(cell.source_mean, 4), cell.n_kept  # doctest: +SKIP
    (1.0, 0.0, 32)
    """
    mean, std = mean_std_over_pairs(logit_dif(result), kept)  # [site, position, prediction]
    site = result.sites.index(f"blocks.{panel.quoted_layer}.hook_resid_post")
    k = result.prediction_positions.index(panel.prediction_position)
    p, source = panel.prediction_position, result.source_positions[k]
    return QuotedCell(seed, step, panel.name, panel.frame_id, panel.quoted_layer, int(kept.sum()),
                      float(mean[site, p, k]), float(std[site, p, k]), float(mean[site, source, k]), float(std[site, source, k]))


def analyse_checkpoint(checkpoint: Checkpoint, out_dir: Path, panels: Sequence[Panel] = FIG4_PANELS) -> list[QuotedCell]:
    """Patch the frames of Fig 4 with one checkpoint; store its grids and return the quoted cells.

    Writes ``<out_dir>/grids/<name>.npz`` (per frame: ``<frame>_logit_dif`` ``[pair, site, position, prediction]``,
    ``<frame>_kept``, ``<frame>_prediction_positions``, ``<frame>_source_positions``; and ``sites``) and
    ``<out_dir>/cells/<name>.json`` (the quoted cells as rows). When the JSON exists already the checkpoint is not
    patched again and its rows are read back.

    Parameters
    ----------
    checkpoint : Checkpoint
    out_dir : Path
    panels : Sequence[Panel]

    Returns
    -------
    list[QuotedCell]
        One per panel.

    Examples
    --------
    >>> from residualpatching.model import checkpoint_dir
    >>> cells = analyse_checkpoint(Checkpoint(42, 75_000, checkpoint_dir()), Path("/tmp/robustness"))  # doctest: +SKIP
    >>> [(cell.panel, round(cell.prediction_mean, 2)) for cell in cells]  # doctest: +SKIP
    [('fig4a_determiner', 1.0), ('fig4b_relativizer', 0.99), ('fig4c_verb', 0.83), ('fig4d_noun', 0.78)]
    """
    cells_path = out_dir / "cells" / f"{checkpoint.name}.json"
    if cells_path.is_file():
        return [QuotedCell(**row) for row in json.loads(cells_path.read_text())]
    bridge = load_bridge(checkpoint.folder)
    results = {frame_id: patch_frame_tolerant(bridge, frame_id) for frame_id in dict.fromkeys(panel.frame_id for panel in panels)}
    arrays: dict[str, np.ndarray] = {}
    for frame_id, (result, kept) in results.items():
        arrays["sites"] = np.array(result.sites)
        arrays[f"{frame_id}_logit_dif"] = logit_dif(result).astype(np.float32)
        arrays[f"{frame_id}_kept"] = kept
        arrays[f"{frame_id}_prediction_positions"] = np.array(result.prediction_positions)
        arrays[f"{frame_id}_source_positions"] = np.array(result.source_positions)
    (out_dir / "grids").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "grids" / f"{checkpoint.name}.npz", **arrays)
    cells = [quoted_cell(panel, *results[panel.frame_id], checkpoint.seed, checkpoint.step) for panel in panels]
    cells_path.parent.mkdir(parents=True, exist_ok=True)
    cells_path.write_text(json.dumps([cell.as_row() for cell in cells], indent=1) + "\n")
    return cells


def load_cells(out_dir: Path) -> list[QuotedCell]:
    """Every quoted cell stored under an output folder, sorted by seed, step and panel order.

    Parameters
    ----------
    out_dir : Path

    Returns
    -------
    list[QuotedCell]

    Examples
    --------
    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     load_cells(Path(tmp))
    []
    """
    order = {panel.name: i for i, panel in enumerate(FIG4_PANELS)}
    cells = [QuotedCell(**row) for path in sorted((out_dir / "cells").glob("*.json")) for row in json.loads(path.read_text())]
    return sorted(cells, key=lambda cell: (cell.seed, cell.step, order.get(cell.panel, len(order))))


def format_cell(mean: float, std: float, n_kept: int | None = None, n_pairs: int = N_PAIRS) -> str:
    """``mean ± std`` at two decimals, with the kept pairs in brackets when some were dropped; ``–`` when none is kept.

    Parameters
    ----------
    mean, std : float
    n_kept : int, optional
    n_pairs : int

    Returns
    -------
    str

    Examples
    --------
    >>> format_cell(0.8251, 0.0337), format_cell(0.5, 0.1, 20), format_cell(float("nan"), float("nan"), 0)
    ('0.83 ± 0.03', '0.50 ± 0.10 [20]', '–')
    """
    if np.isnan(mean):
        return "–"
    text = f"{mean:z.2f} ± {std:.2f}"
    return text if n_kept is None or n_kept == n_pairs else f"{text} [{n_kept}]"


def pooled(values: Sequence[float]) -> str:
    """Mean and population standard deviation over seeds, NaN ignored, as ``mean ± std (n)``.

    Parameters
    ----------
    values : Sequence[float]

    Returns
    -------
    str

    Examples
    --------
    >>> pooled([1.0, 0.8, float("nan")])
    '0.90 ± 0.10 (2)'
    >>> pooled([float("nan")])
    '–'
    """
    finite = np.array([value for value in values if not np.isnan(value)])
    if finite.size == 0:
        return "–"
    return f"{finite.mean():z.2f} ± {finite.std():.2f} ({finite.size})"


def summary_markdown(cells: Sequence[QuotedCell], final_step: int = 75_000) -> str:
    """The summary page: the quoted cells per seed at the last step, and their mean over seeds along training.

    Parameters
    ----------
    cells : Sequence[QuotedCell]
    final_step : int

    Returns
    -------
    str

    Examples
    --------
    >>> cell = QuotedCell(42, 75_000, "fig4a_determiner", "F002", 3, 32, 1.0, 0.0, 0.0, 0.0)
    >>> print(summary_markdown([cell]).splitlines()[8])
    | fig4a_determiner | F002 | 3 | 1.00 ± 0.00 | 1.00 ± 0.00 (1) |
    """
    seeds = sorted({cell.seed for cell in cells})
    steps = sorted({cell.step for cell in cells})
    panels = [panel for panel in FIG4_PANELS if any(cell.panel == panel.name for cell in cells)]
    by_key: dict[tuple[int, int, str], QuotedCell] = {(cell.seed, cell.step, cell.panel): cell for cell in cells}

    def table(header: list[str], rows: list[list[str]]) -> list[str]:
        return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header), *("| " + " | ".join(row) + " |" for row in rows)]

    lines = ["# Seed robustness of Fig 4: the quoted cells across seeds and along training", "",
             "Written by `run_seed_robustness.py`. A cell is LogitDif at the prediction position of the panel, patched at the "
             "quoted layer: mean ± population standard deviation over the pairs the model translates correctly, with the "
             f"number of such pairs in brackets when fewer than {N_PAIRS}. `–`: no pair was translated. The pooled columns are "
             "mean ± standard deviation over seeds (number of seeds).", "",
             f"## At step {final_step:,}, per seed", ""]
    header = ["Panel", "Frame", "Layer", *(f"Seed {seed}" for seed in seeds), "Over seeds"]
    rows = []
    for panel in panels:
        values = [by_key.get((seed, final_step, panel.name)) for seed in seeds]
        rows.append([panel.name, panel.frame_id, str(panel.quoted_layer),
                     *(format_cell(c.prediction_mean, c.prediction_std, c.n_kept) if c else "" for c in values),
                     pooled([c.prediction_mean for c in values if c])])
    lines += table(header, rows)
    lines += ["", f"## At step {final_step:,}, the source position at the quoted layer", ""]
    rows = []
    for panel in panels:
        values = [by_key.get((seed, final_step, panel.name)) for seed in seeds]
        rows.append([panel.name, panel.frame_id, str(panel.quoted_layer),
                     *(format_cell(c.source_mean, c.source_std, c.n_kept) if c else "" for c in values),
                     pooled([c.source_mean for c in values if c])])
    lines += table(header, rows)
    lines += ["", "## Along training: the prediction position, mean over seeds", ""]
    header = ["Step", *(f"{panel.name} (L{panel.quoted_layer})" for panel in panels)]
    rows = [[f"{step:,}", *(pooled([by_key[seed, step, panel.name].prediction_mean for seed in seeds if (seed, step, panel.name) in by_key])
                            for panel in panels)] for step in steps]
    lines += table(header, rows)
    lines += ["", "## Along training: pairs translated correctly, per frame and seed", ""]
    frames = list(dict.fromkeys(panel.frame_id for panel in panels))
    header = ["Step", *(f"{frame} s{seed}" for frame in frames for seed in seeds)]
    rows = []
    for step in steps:
        row = [f"{step:,}"]
        for frame in frames:
            panel = next(panel for panel in panels if panel.frame_id == frame)
            row += [str(by_key[seed, step, panel.name].n_kept) if (seed, step, panel.name) in by_key else "" for seed in seeds]
        rows.append(row)
    lines += table(header, rows)
    return "\n".join(lines) + "\n"


def draw_figure(cells: Sequence[QuotedCell], path: Path, paper: Mapping[str, float] | None = None) -> Path:
    """One panel per panel of Fig 4: the quoted cell of every seed along training.

    Parameters
    ----------
    cells : Sequence[QuotedCell]
    path : Path
        The PNG; a PDF is written next to it.
    paper : Mapping[str, float], optional
        Panel name -> the value the paper quotes, drawn as a dashed line.

    Returns
    -------
    Path
        ``path``.

    Examples
    --------
    >>> import tempfile
    >>> cell = QuotedCell(42, 75_000, "fig4a_determiner", "F002", 3, 32, 1.0, 0.0, 0.0, 0.0)
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     draw_figure([cell], Path(tmp) / "fig.png").exists()
    True
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [panel for panel in FIG4_PANELS if any(cell.panel == panel.name for cell in cells)]
    seeds = sorted({cell.seed for cell in cells})
    fig, axes = plt.subplots(1, max(len(panels), 1), figsize=(4.2 * max(len(panels), 1), 3.4), sharey=True, squeeze=False)
    for axis, panel in zip(axes[0], panels):
        for seed in seeds:
            points = sorted((cell.step, cell.prediction_mean, cell.n_kept) for cell in cells if cell.seed == seed and cell.panel == panel.name)
            if not points:
                continue
            steps, means, kept = zip(*points)
            (line,) = axis.plot(steps, means, "-", linewidth=1.2, label=f"seed {seed}")
            full = [n == N_PAIRS for n in kept]
            axis.plot([s for s, f in zip(steps, full) if f], [m for m, f in zip(means, full) if f], "o", color=line.get_color(), markersize=3.5)
            axis.plot([s for s, f in zip(steps, full) if not f], [m for m, f in zip(means, full) if not f], "o", markerfacecolor="white",
                      color=line.get_color(), markersize=3.5)
        if paper and panel.name in paper:
            axis.axhline(paper[panel.name], color="grey", linestyle="--", linewidth=0.8, label="paper (seed 42)")
        axis.set_title(f"{panel.name}: layer {panel.quoted_layer}", fontsize=9)
        axis.set_xlabel("training step", fontsize=8)
        axis.tick_params(labelsize=7)
        axis.grid(alpha=0.3)
    axes[0, 0].set_ylabel("LogitDif at the prediction position", fontsize=8)
    axes[0, -1].legend(fontsize=6, loc="lower right")
    fig.suptitle("Residual-stream patching across seeds and training (hollow marker: some pairs mistranslated)", fontsize=9)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)
    return path
