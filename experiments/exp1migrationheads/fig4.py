"""Fig 4: residual-stream patching of the toy model, one heat map per part of speech (Sec 4.1).

Sec 4.1: "for each token t and layer l, we patch the residual stream between each transformer layer from the
counterfactual prompt to the original prompt for all token positions and layers (t, l). [...] We repeat this
process with 32 instances per frame to calculate average LogitDif per (t, l)."

A panel shows one prediction position of one frame: rows are the patched sites (embedding output, then the output
of each layer), columns the patched positions up to the prediction position. A cell is the mean of LogitDif
(Sec 3.3) over the frame's 32 pairs, with the population standard deviation over the pairs under it. The words
under the columns and in the title are a hand-written example of the frame (``config.FIG4_EXAMPLES``), not the
patched pairs. Import-only; ``run_fig4_residual_patching.py`` is the command.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from jaxtyping import Float

from experiments.exp1migrationheads.config import FIG4_EXAMPLES, FIG4_SKELETON, FIG4_TITLE, N_PAIRS, Panel
from grammar.frames import frame
from grammar.linearise import realise
from grammar.vocab import sequence
from residualpatching.counterfactuals import pairs_for_frame
from residualpatching.heatmap import draw_heatmap
from residualpatching.hf_patch import site_names
from residualpatching.metrics import logit_dif, mean_std_over_pairs, sentence_correct
from residualpatching.patch import ResidualPatchResult, patch_grid

if TYPE_CHECKING:  # imported lazily elsewhere: importing transformer_lens takes several seconds
    from transformer_lens import TransformerBridge


def example_sequences(frame_id: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The hand-written example pair of a frame as token sequences.

    Parameters
    ----------
    frame_id : str
        A key of ``config.FIG4_EXAMPLES``.

    Returns
    -------
    tuple[tuple[str, ...], tuple[str, ...]]
        Original and counterfactual, each ``<bos> head-initial <sep> head-final``.

    Examples
    --------
    >>> original, counterfactual = example_sequences("F002")
    >>> " ".join(original)
    '<bos> the dog chases this cat <sep> the dog this cat chases'
    >>> " ".join(counterfactual)
    '<bos> every bird hugs those owls <sep> every bird those owls hugs'
    """
    clause = frame(frame_id).clause
    sentences = (realise(clause, lexicalisation) for lexicalisation in FIG4_EXAMPLES[frame_id])
    original, counterfactual = (tuple(sequence(sentence.head_initial, sentence.head_final)) for sentence in sentences)
    return original, counterfactual


def panel_title(panel: Panel) -> str:
    """Title of a panel: what is predicted, then the example's counterfactual word against its original word.

    Parameters
    ----------
    panel : Panel

    Returns
    -------
    str

    Examples
    --------
    >>> from experiments.exp1migrationheads.config import FIG4_PANELS
    >>> for panel in FIG4_PANELS:
    ...     print(panel_title(panel))
    Residual Stream Patching: Predict Head-Final Determiner "those" vs. "this"
    Residual Stream Patching: Predict Head-Final Relativizer "who" vs. "which"
    Residual Stream Patching: Predict Head-Final Matrix Verb "hugs" vs. "chases"
    Residual Stream Patching: Predict Head-Final Noun "owls" vs. "cat"
    """
    original, counterfactual = example_sequences(panel.frame_id)
    predicted = panel.prediction_position + 1
    return FIG4_TITLE.format(predicted=panel.predicted, original=original[predicted], counterfactual=counterfactual[predicted])


def patch_frame(bridge: TransformerBridge, frame_id: str, skeleton: str = FIG4_SKELETON) -> ResidualPatchResult:
    """Residual-stream patching of the 32 pairs of one frame, after checking that the model translates them.

    Parameters
    ----------
    bridge : TransformerBridge
        The paper's model (``residualpatching.model.load_bridge``).
    frame_id : str
    skeleton : str
        A key of ``residualpatching.counterfactuals.SKELETONS``; default ``config.FIG4_SKELETON``.

    Returns
    -------
    ResidualPatchResult
        The grid over every site and position for ``config.N_PAIRS`` pairs.

    Raises
    ------
    RuntimeError
        When the model mistranslates the original or the counterfactual of a pair: the statistics of Sec 4.1
        are taken over all pairs, which is only meaningful when the unpatched runs produce the two sentences.

    Examples
    --------
    >>> from residualpatching.model import load_bridge
    >>> result = patch_frame(load_bridge(), "F002")  # about 2 s on 2 CPU threads  # doctest: +SKIP
    >>> result.logits.shape  # doctest: +SKIP
    (32, 5, 12, 5, 271)
    """
    result = patch_grid(bridge, pairs_for_frame(frame_id, skeleton, N_PAIRS))
    if not sentence_correct(result).all():
        raise RuntimeError(f"{frame_id}: the model mistranslates an original or a counterfactual of the {N_PAIRS} pairs")
    return result


@dataclass(frozen=True)
class PanelCells:
    """The cells of one panel of Fig 4.

    Parameters
    ----------
    panel : Panel
    source_position : int
        Head-initial position of the word the panel's prediction position predicts.
    row_labels : tuple[str, ...]
        One label per patched site, bottom row of the figure first: ``Embedding``, ``Layer 0``, ...
    mean : Float[np.ndarray, "site patched"]
        Mean LogitDif over the pairs. Columns are the patched positions ``1 .. prediction_position``, so column
        ``c`` is position ``c + 1`` (``<bos>`` at position 0 is not drawn).
    std : Float[np.ndarray, "site patched"]
        Population standard deviation of LogitDif over the pairs (``ddof=0``); the ``±`` of the figure.

    Examples
    --------
    >>> from experiments.exp1migrationheads.config import FIG4_PANELS
    >>> cells = PanelCells(FIG4_PANELS[0], 4, ("Embedding", "Layer 0"), np.zeros((2, 8)), np.zeros((2, 8)))
    >>> cells.mean.shape, cells.row_labels
    ((2, 8), ('Embedding', 'Layer 0'))
    """

    panel: Panel
    source_position: int
    row_labels: tuple[str, ...]
    mean: np.ndarray
    std: np.ndarray

    def quoted(self) -> tuple[float, float]:
        """The cell the caption quotes: the prediction position at ``panel.quoted_layer``.

        Returns
        -------
        tuple[float, float]
            Its mean and its standard deviation over the pairs.

        Examples
        --------
        >>> from experiments.exp1migrationheads.config import FIG4_PANELS
        >>> mean = np.zeros((5, 8))
        >>> mean[4, 7] = 1.0  # Layer 3 at position 8
        >>> PanelCells(FIG4_PANELS[0], 4, ("Embedding", "Layer 0", "Layer 1", "Layer 2", "Layer 3"), mean, mean / 10).quoted()
        (1.0, 0.1)
        """
        row = self.row_labels.index(f"Layer {self.panel.quoted_layer}")
        return float(self.mean[row, -1]), float(self.std[row, -1])


def panel_cells(panel: Panel, result: ResidualPatchResult) -> PanelCells:
    """Average the grid of a frame over its pairs and cut out the cells of one panel.

    Parameters
    ----------
    panel : Panel
    result : ResidualPatchResult
        The grid of ``panel.frame_id``.

    Returns
    -------
    PanelCells

    Examples
    --------
    >>> from experiments.exp1migrationheads.config import FIG4_PANELS
    >>> from residualpatching.model import load_bridge
    >>> cells = panel_cells(FIG4_PANELS[2], patch_frame(load_bridge(), "F002"))  # Fig 4c  # doctest: +SKIP
    >>> cells.source_position, cells.mean.shape  # doctest: +SKIP
    (3, (5, 10))
    >>> [round(value, 2) for value in cells.quoted()]  # doctest: +SKIP
    [0.83, 0.03]
    """
    mean, std = mean_std_over_pairs(logit_dif(result))  # [site, position, prediction]
    k = result.prediction_positions.index(panel.prediction_position)
    patched = slice(1, panel.prediction_position + 1)
    row_labels = tuple(site_names(len(result.sites) - 1))  # the sites are the embedding, then the output of each layer
    return PanelCells(panel, result.source_positions[k], row_labels, mean[:, patched, k], std[:, patched, k])


def draw_panel(cells: PanelCells, path: Path) -> Path:
    """Draw one panel of Fig 4 and save it as PNG and PDF.

    Parameters
    ----------
    cells : PanelCells
    path : Path
        The PNG; the PDF is written next to it. Missing parent folders are created.

    Returns
    -------
    Path
        ``path``.

    Examples
    --------
    >>> import tempfile
    >>> from experiments.exp1migrationheads.config import FIG4_PANELS
    >>> rows = ("Embedding", "Layer 0", "Layer 1", "Layer 2", "Layer 3")
    >>> cells = PanelCells(FIG4_PANELS[3], 5, rows, np.full((5, 9), 0.5), np.full((5, 9), 0.03))
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     out = draw_panel(cells, Path(tmp) / "fig4d_noun.png")
    ...     print(out.name, out.exists(), out.with_suffix(".pdf").exists())
    fig4d_noun.png True True
    """
    original, counterfactual = example_sequences(cells.panel.frame_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    # <bos> is left out; the labels run to the end of the sequence, so the positions after the prediction position are the grey band
    return draw_heatmap(cells.mean, cells.std, original[1:], counterfactual[1:], path, cells.row_labels, panel_title(cells.panel))


def save_logit_dif(results: Mapping[str, ResidualPatchResult], path: Path) -> Path:
    """Store LogitDif of every pair, site, position and prediction position of the frames of Fig 4.

    This is everything the panels are averaged from, without the logits over the vocabulary. It is what a
    reader needs to compute another statistic over the pairs, for example a standard error.

    Parameters
    ----------
    results : Mapping[str, ResidualPatchResult]
        Frame -> its grid.
    path : Path
        A compressed ``.npz``. Missing parent folders are created.

    Returns
    -------
    Path
        ``path``. The file holds ``sites`` (hook names, row order of the figure from the bottom) and per frame
        ``<frame>_logit_dif`` (``[pair, site, position, prediction]`` float32, NaN where the position is after the
        prediction position), ``<frame>_prediction_positions`` and ``<frame>_source_positions``.

    Examples
    --------
    >>> import tempfile
    >>> from residualpatching.model import load_bridge
    >>> results = {"F002": patch_frame(load_bridge(), "F002")}  # doctest: +SKIP
    >>> with tempfile.TemporaryDirectory() as tmp:  # doctest: +SKIP
    ...     with np.load(save_logit_dif(results, Path(tmp) / "fig4_logit_dif.npz")) as stored:
    ...         print(stored["F002_logit_dif"].shape)
    (32, 5, 12, 5)
    """
    arrays: dict[str, np.ndarray] = {}
    for frame_id, result in results.items():
        arrays["sites"] = np.array(result.sites)
        arrays[f"{frame_id}_logit_dif"] = logit_dif(result).astype(np.float32)
        arrays[f"{frame_id}_prediction_positions"] = np.array(result.prediction_positions)
        arrays[f"{frame_id}_source_positions"] = np.array(result.source_positions)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    return path


def grid_markdown(mean: Float[np.ndarray, "site patched"], std: Float[np.ndarray, "site patched"],
                  row_labels: Sequence[str]) -> str:
    """The cells of one panel as a Markdown table, laid out like the figure.

    Parameters
    ----------
    mean, std : Float[np.ndarray, "site patched"]
        As in :class:`PanelCells`.
    row_labels : Sequence[str]
        One per site, bottom row of the figure first.

    Returns
    -------
    str
        One row per site, top row of the figure first; one column per patched position, from position 1.
        Cells are ``mean ± standard deviation`` at three decimals.

    Examples
    --------
    >>> print(grid_markdown(np.array([[1.0, 0.0], [0.168, 0.8251]]), np.array([[0.0, 0.0], [0.031, 0.0337]]), ("Embedding", "Layer 0")))
    | Patch layer | 1 | 2 |
    |---|---|---|
    | Layer 0 | 0.168 ± 0.031 | 0.825 ± 0.034 |
    | Embedding | 1.000 ± 0.000 | 0.000 ± 0.000 |
    """
    n_sites, n_patched = mean.shape
    lines = ["| Patch layer | " + " | ".join(str(position) for position in range(1, n_patched + 1)) + " |",
             "|---|" + "---|" * n_patched]
    for site in reversed(range(n_sites)):
        cells = (f"{mean[site, column]:z.3f} ± {std[site, column]:.3f}" for column in range(n_patched))  # z: never -0.000
        lines.append(f"| {row_labels[site]} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def values_markdown(panels: Sequence[PanelCells]) -> str:
    """The numbers of Fig 4 as a Markdown page: the cells the captions quote, then every cell of every panel.

    Parameters
    ----------
    panels : Sequence[PanelCells]

    Returns
    -------
    str

    Examples
    --------
    >>> from experiments.exp1migrationheads.config import FIG4_PANELS
    >>> rows = ("Embedding", "Layer 0", "Layer 1", "Layer 2", "Layer 3")
    >>> page = values_markdown([PanelCells(FIG4_PANELS[3], 5, rows, np.full((5, 9), 0.7809), np.full((5, 9), 0.0346))])
    >>> print(page.splitlines()[8])
    | fig4d_noun | F002 | Head-Final Noun | 9 | 5 | Layer 2 | 0.7809 ± 0.0346 | 0.7809 ± 0.0346 |
    """
    lines = [
        "# Fig 4: LogitDif of residual-stream patching", "",
        "Written by `run_fig4_residual_patching.py`. Every value is the mean ± the population standard deviation "
        f"(`ddof=0`) of LogitDif over the {N_PAIRS} pairs of the frame (skeleton `{FIG4_SKELETON}`). It is not a "
        "standard error. Positions count from 0 at `<bos>`; position `p` predicts the token at `p + 1`.", "",
        "## The cells the captions quote", "",
        "| Panel | Frame | Predicts | Prediction position | Source position | Quoted layer | Patched at the prediction position "
        "| Patched at the source position |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for cells in panels:
        panel, row = cells.panel, cells.row_labels.index(f"Layer {cells.panel.quoted_layer}")
        mean, std = cells.quoted()
        source = cells.source_position - 1
        lines.append(f"| {panel.name} | {panel.frame_id} | {panel.predicted} | {panel.prediction_position} | {cells.source_position} "
                     f"| Layer {panel.quoted_layer} | {mean:z.4f} ± {std:.4f} | {cells.mean[row, source]:z.4f} ± {cells.std[row, source]:.4f} |")
    for cells in panels:
        panel = cells.panel
        lines += ["", f"## {panel.name}: {panel_title(panel)}", "",
                  f"Frame {panel.frame_id}, prediction position {panel.prediction_position}, source position "
                  f"{cells.source_position}. Columns are the patched positions.", "",
                  grid_markdown(cells.mean, cells.std, cells.row_labels)]
    return "\n".join(lines) + "\n"
