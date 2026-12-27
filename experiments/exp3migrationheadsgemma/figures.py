"""Figs 9, 10, 11 from the stored patching results: what is drawn and how it is labelled (Sec 6, App. B.3).

A figure has one row per patch site (embedding output and the output of each of Gemma's 34 layers) and these
columns: the five English words, the prefilled answer tokens, the prediction position, and one grey column for the
token being predicted. The chat-template tokens between the English sentence and the answer were patched too and
are in the stored results, but the paper's figures leave them out (except the last one in Fig 10, where it is the
prediction position). The column labels are the tokens of pair 1; the cell values are the mean over all pairs.

The migration-curve figures (:func:`draw_migration`, one per language) show two columns of those heat maps as lines
over the layers, for every pair and for their mean: the source English token and the prediction position.
Import-only; ``run_figures.py`` is the command.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from jaxtyping import Bool, Float, Shaped

from experiments.exp3migrationheadsgemma.config import (
    COLUMN_KINDS, FONT_FAMILIES, FONT_FILES, FONTS, MIGRATION_COLOURS, MIGRATION_Y_LIMITS, MODEL_NAME, SOURCE_WORD, SPACE,
    TARGET_TITLES,
)
from experiments.exp3migrationheadsgemma.result import PatchingResult, logit_dif
from experiments.exp3migrationheadsgemma.stimuli import LANGUAGES
from residualpatching.heatmap import PNG_DPI, cell_text, draw_heatmap
from residualpatching.hf_patch import site_names

if TYPE_CHECKING:
    from matplotlib.figure import Figure

MIGRATION_LABELS: tuple[str, str] = ("Source Token", "Prediction Position")
"""Legend entries of the two line colours of a migration-curve figure, in the order of ``config.MIGRATION_COLOURS``."""


def use_cjk_fonts() -> None:
    """Register the Japanese and Korean fonts of ``fonts/`` and make them matplotlib's fallback after DejaVu Sans.

    Changes ``matplotlib.rcParams["font.family"]``; :func:`draw_figure` calls it inside ``matplotlib.rc_context`` so
    that the change ends with the figure.

    Raises
    ------
    FileNotFoundError
        When a font file is missing.

    Examples
    --------
    >>> import matplotlib
    >>> with matplotlib.rc_context():
    ...     use_cjk_fonts()
    ...     matplotlib.rcParams["font.family"]
    ['DejaVu Sans', 'Noto Sans JP', 'Noto Sans KR']
    """
    import matplotlib
    from matplotlib import font_manager

    files = [FONTS / name for name in FONT_FILES]
    missing = [file.name for file in files if not file.exists()]
    if missing:
        raise FileNotFoundError(f"{missing} not under {FONTS}; see fonts/README.md")
    for file in files:
        font_manager.fontManager.addfont(file)
    matplotlib.rcParams["font.family"] = list(FONT_FAMILIES)


def column_label(token: str) -> str:
    """A token as printed under a heat-map column: without the word-boundary mark, a newline as ``\\n``.

    Parameters
    ----------
    token : str
        As the tokenizer names it.

    Returns
    -------
    str

    Examples
    --------
    >>> [column_label(t) for t in ("▁dog", "▁새", "を", "\\n")]
    ['dog', '새', 'を', '\\\\n']
    """
    return "\\n" if token == "\n" else token.replace(SPACE, "")


def shown_columns(kinds: Shaped[np.ndarray, " column"]) -> Bool[np.ndarray, " column"]:
    """Which stored columns a paper figure shows: every column but the chat-template ones, and always the last.

    Parameters
    ----------
    kinds : Shaped[np.ndarray, " column"]
        Strings from ``config.COLUMN_KINDS``.

    Returns
    -------
    Bool[np.ndarray, " column"]
        True for a shown column. The last column is the prediction position; for the matrix subject it is a
        template token and is kept.

    Examples
    --------
    >>> shown_columns(np.array(["english", "template", "template", "target"])).tolist()
    [True, False, False, True]
    >>> shown_columns(np.array(["english", "template", "template"])).tolist()
    [True, False, True]
    """
    shown = kinds != COLUMN_KINDS[1]
    shown[-1] = True
    return shown


def heatmap_inputs(result: PatchingResult) -> tuple[Float[np.ndarray, "site shown"], Float[np.ndarray, "site shown"],
                                                    tuple[str, ...], tuple[str, ...]]:
    """The mean and spread of LogitDif over the pairs at the shown columns, and the column labels.

    Parameters
    ----------
    result : PatchingResult

    Returns
    -------
    tuple[Float[np.ndarray, "site shown"], Float[np.ndarray, "site shown"], tuple[str, ...], tuple[str, ...]]
        Mean over pairs; population standard deviation over pairs (``ddof=0``); the original and the counterfactual
        tokens of pair 1 at the shown columns, each followed by its scored token (the grey column).

    Examples
    --------
    >>> from experiments.exp3migrationheadsgemma.config import PATCHING
    >>> result = PatchingResult.load(PATCHING / "japanese" / "patching_matrix_verb.npz")
    >>> mean, std, original, counterfactual = heatmap_inputs(result)
    >>> mean.shape, original, counterfactual
    ((35, 9), ('the', 'dog', 'chases', 'the', 'cat', '犬', 'が', '猫', 'を', '追い'), ('the', 'fox', 'watches', 'the', 'deer', '狐', 'は', '鹿', 'を', '眺'))
    """
    per_pair = logit_dif(result.logits, result.base, result.counterfactual)  # [pair, site, column]
    shown = shown_columns(result.kinds)
    labels = tuple(tuple(column_label(str(token)) for token in tokens[0, shown]) + (column_label(str(scored[0])),)
                   for tokens, scored in ((result.original_tokens, result.original_scored),
                                          (result.counterfactual_tokens, result.counterfactual_scored)))
    return per_pair.mean(0)[:, shown], per_pair.std(0)[:, shown], labels[0], labels[1]


def figure_title(result: PatchingResult) -> str:
    """The title above a figure: model, language pair, prediction target and the two scored tokens of pair 1.

    Parameters
    ----------
    result : PatchingResult

    Returns
    -------
    str
        Two lines. The counterfactual's token is named first, the original's second.

    Examples
    --------
    >>> from experiments.exp3migrationheadsgemma.config import PATCHING
    >>> print(figure_title(PatchingResult.load(PATCHING / "korean" / "patching_object_noun.npz")))
    Gemma 3 4B, English → Korean
    Residual Stream Patching: Predict Head-Final Object Noun "게" vs. "새"
    """
    original, counterfactual = column_label(str(result.original_scored[0])), column_label(str(result.counterfactual_scored[0]))
    return (f"{MODEL_NAME}, English → {LANGUAGES[result.language].name}\n"
            f'Residual Stream Patching: Predict Head-Final {TARGET_TITLES[result.target]} "{counterfactual}" vs. "{original}"')


def draw_figure(result: PatchingResult, path: Path) -> Path:
    """Draw the heat map of one language and one prediction target.

    Parameters
    ----------
    result : PatchingResult
    path : Path
        The PNG; a PDF is written next to it. Missing parent folders are created.

    Returns
    -------
    Path
        ``path``.

    Examples
    --------
    >>> import tempfile
    >>> from experiments.exp3migrationheadsgemma.config import PATCHING
    >>> result = PatchingResult.load(PATCHING / "korean" / "patching_subject_noun.npz")
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     out = draw_figure(result, Path(tmp) / "fig10b_korean_matrix_subject.png")
    ...     print(out.exists(), out.with_suffix(".pdf").exists())
    True True
    """
    import matplotlib

    mean, std, original, counterfactual = heatmap_inputs(result)
    path.parent.mkdir(parents=True, exist_ok=True)
    with matplotlib.rc_context():  # the font setting ends with this figure
        use_cjk_fonts()
        return draw_heatmap(mean, std, original, counterfactual, path, site_names(mean.shape[0] - 1), figure_title(result))


def migration_table(result: PatchingResult) -> str:
    """LogitDif per layer at the two columns the paper's text reads: the source English word and the prediction position.

    Parameters
    ----------
    result : PatchingResult

    Returns
    -------
    str
        A Markdown table, one row per patch site from the embedding upwards: mean ± population standard deviation
        over the pairs.

    Examples
    --------
    >>> from experiments.exp3migrationheadsgemma.config import PATCHING
    >>> table = migration_table(PatchingResult.load(PATCHING / "japanese" / "patching_matrix_verb.npz")).splitlines()
    >>> table[0]
    '| Patch layer | Source token `chases` | Prediction position `を` |'
    >>> table[2 + 18], table[2 + 24]
    ('| Layer 17 | 0.70 ± 0.13 | 0.11 ± 0.06 |', '| Layer 23 | 0.11 ± 0.07 | 0.79 ± 0.09 |')
    """
    per_pair = logit_dif(result.logits, result.base, result.counterfactual)
    mean, std = per_pair.mean(0), per_pair.std(0)
    source = SOURCE_WORD[result.target]
    lines = [f"| Patch layer | Source token `{column_label(str(result.original_tokens[0, source]))}` | "
             f"Prediction position `{column_label(str(result.original_tokens[0, -1]))}` |", "|---|---|---|"]
    for site, name in enumerate(site_names(mean.shape[0] - 1)):
        lines.append(f"| {name} | {cell_text(mean[site, source])} ± {std[site, source]:.2f} | "
                     f"{cell_text(mean[site, -1])} ± {std[site, -1]:.2f} |")
    return "\n".join(lines)


def migration_curves(result: PatchingResult) -> tuple[Float[np.ndarray, "pair layer"], Float[np.ndarray, "pair layer"]]:
    """LogitDif of every pair by patch layer at the two columns the word migrates between.

    Parameters
    ----------
    result : PatchingResult

    Returns
    -------
    tuple[Float[np.ndarray, "pair layer"], Float[np.ndarray, "pair layer"]]
        LogitDif when the source English token is patched, and when the prediction position is patched. Column
        ``layer`` is the patch after that layer's output (0-indexed); the embedding output, the first patch site of
        the heat maps, is left out.

    Examples
    --------
    >>> from experiments.exp3migrationheadsgemma.config import PATCHING
    >>> source, prediction = migration_curves(PatchingResult.load(PATCHING / "japanese" / "patching_matrix_verb.npz"))
    >>> source.shape, prediction.shape
    ((32, 34), (32, 34))
    >>> f"{source[:, 17].mean():.2f} {prediction[:, 17].mean():.2f} {source[:, 23].mean():.2f} {prediction[:, 23].mean():.2f}"
    '0.70 0.11 0.11 0.79'
    """
    per_layer = logit_dif(result.logits, result.base, result.counterfactual)[:, 1:]  # site 0 is the embedding output
    return per_layer[:, :, SOURCE_WORD[result.target]], per_layer[:, :, -1]


def migration_title(language: str) -> str:
    """The title above a migration-curve figure.

    Parameters
    ----------
    language : str
        Key of ``stimuli.LANGUAGES``.

    Returns
    -------
    str

    Examples
    --------
    >>> migration_title("korean")
    'Migration in English to Korean Translation'
    """
    return f"Migration in English to {LANGUAGES[language].name} Translation"


def migration_figure(results: Sequence[PatchingResult]) -> Figure:
    """The migration-curve figure of one language: one panel per prediction target, stacked on a shared layer axis.

    Every panel has LogitDif on the y-axis (ticks from 0 to 1 in steps of 0.1) and the patch layer on the x-axis (one
    labelled tick per layer). A thin light line is one pair, a thick line the mean over the pairs; blue is the source English
    token, red the prediction position (``config.MIGRATION_COLOURS``). The title is above the panels and the legend
    under the title.

    Parameters
    ----------
    results : Sequence[PatchingResult]
        Results of one language with the same number of pairs and patch sites (asserted), one per panel from the top
        down.

    Returns
    -------
    Figure
        Not saved and not closed; :func:`draw_migration` does both.

    Examples
    --------
    >>> from experiments.exp3migrationheadsgemma.config import PATCHING
    >>> results = [PatchingResult.load(PATCHING / "japanese" / f"patching_{target}.npz") for target in TARGET_TITLES]
    >>> figure = migration_figure(results)
    >>> [axes.get_title(loc="left") for axes in figure.axes]
    ['Subject Noun', 'Object Noun', 'Matrix Verb']
    >>> [text.get_text() for text in figure.legends[0].get_texts()]
    ['Source Token', 'Prediction Position', 'Mean of 32 Pairs', 'Single Pair']
    >>> import matplotlib.pyplot as plt
    >>> plt.close(figure)
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    languages = {result.language for result in results}
    shapes = {result.logits.shape[:2] for result in results}
    assert len(results) > 0 and len(languages) == 1 and len(shapes) == 1, (len(results), languages, shapes)
    n_pairs, n_sites = next(iter(shapes))
    layers = np.arange(n_sites - 1)
    pair_style = {"linewidth": 0.6, "alpha": 0.22}
    width, panel, above, below, between = 7.8, 2.3, 0.85, 0.5, 0.8  # inches; between: a panel's layer labels and the next title
    height = above + len(results) * panel + (len(results) - 1) * between + below
    fig, axes = plt.subplots(len(results), 1, sharex=True, sharey=True, squeeze=False, figsize=(width, height), facecolor="white")
    fig.subplots_adjust(left=0.65 / width, right=1 - 0.15 / width, bottom=below / height, top=1 - above / height,
                        hspace=between / panel)
    for ax, result in zip(axes[:, 0], results):
        curves = dict(zip(MIGRATION_COLOURS, migration_curves(result)))
        for kind, colour in MIGRATION_COLOURS.items():
            ax.plot(layers, curves[kind].T, color=colour, zorder=2, **pair_style)
        for kind, colour in MIGRATION_COLOURS.items():  # the means lie over every single pair
            ax.plot(layers, curves[kind].mean(0), color=colour, linewidth=2.0, zorder=3)
        ax.set_title(TARGET_TITLES[result.target], loc="left", fontsize=9, color="black")
        ax.set_ylabel("LogitDif", color="black")
        ax.set_yticks(np.linspace(0.0, 1.0, 11))
        ax.set_ylim(*MIGRATION_Y_LIMITS)
        ax.set_xticks(layers)
        ax.set_xlim(-0.5, layers[-1] + 0.5)
        ax.tick_params(labelsize=7, length=2, labelbottom=True)  # the shared axis would label the bottom panel only
        ax.set_xlabel("Patch Layer", color="black")
        ax.grid(color="#e4e3df", linewidth=0.5, zorder=0)
        ax.set_axisbelow(True)
        for edge in ("top", "right"):
            ax.spines[edge].set_visible(False)
    fig.suptitle(migration_title(next(iter(languages))), y=1 - 0.1 / height, va="top", fontsize=11, color="black")
    handles = [Line2D([], [], color=colour, linewidth=2.0, label=label)
               for colour, label in zip(MIGRATION_COLOURS.values(), MIGRATION_LABELS)]
    handles += [Line2D([], [], color="#444444", linewidth=2.0, label=f"Mean of {n_pairs} Pairs"),
                Line2D([], [], color="#444444", linewidth=pair_style["linewidth"], alpha=0.5, label="Single Pair")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1 - 0.3 / height), ncols=len(handles), frameon=False,
               fontsize=8)
    return fig


def draw_migration(results: Sequence[PatchingResult], path: Path) -> Path:
    """Draw the migration-curve figure of one language and save it as PNG and PDF.

    Parameters
    ----------
    results : Sequence[PatchingResult]
        As for :func:`migration_figure`.
    path : Path
        The PNG; a PDF is written next to it. Missing parent folders are created. The PDF carries no creation date,
        so drawing the same input twice gives the same two files.

    Returns
    -------
    Path
        ``path``.

    Examples
    --------
    >>> import tempfile
    >>> from experiments.exp3migrationheadsgemma.config import PATCHING
    >>> results = [PatchingResult.load(PATCHING / "korean" / f"patching_{target}.npz") for target in TARGET_TITLES]
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     out = draw_migration(results, Path(tmp) / "migration_curves_korean.png")
    ...     print(out.exists(), out.with_suffix(".pdf").exists())
    True True
    """
    import matplotlib
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    with matplotlib.rc_context():
        fig = migration_figure(results)
        fig.savefig(path, dpi=PNG_DPI, bbox_inches="tight", facecolor="white")
        fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", facecolor="white", metadata={"CreationDate": None})
        plt.close(fig)
    return path
