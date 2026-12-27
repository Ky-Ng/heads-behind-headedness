"""Draw Figs 9, 10, 11 (Sec 6, App. B.3) and the migration curves from the stored patching results. CPU, a few seconds.

    uv run python experiments/exp3migrationheadsgemma/run_figures.py

reads ``results/patching/<language>/patching_<target>.npz`` and writes, as PDF and PNG,

    results/figures/fig9a_japanese_matrix_verb         Fig 9a
    results/figures/fig9b_korean_matrix_verb           Fig 9b
    results/figures/fig10a_japanese_matrix_subject     Fig 10a
    results/figures/fig10b_korean_matrix_subject       Fig 10b
    results/figures/fig11a_japanese_matrix_object      Fig 11a
    results/figures/fig11b_korean_matrix_object        Fig 11b
    results/figures/migration_curves_japanese          the same two columns as lines over the layers: every pair and the mean
    results/figures/migration_curves_korean
    results/figures/migration_by_layer.md              LogitDif per layer at the source token and at the prediction position

``--smoke`` reads the trial results of ``run_patching.py --smoke`` under ``artifacts/smoke/patching/`` and writes
under ``artifacts/smoke/figures/``; there, a figure whose result is missing is skipped, and a migration-curve figure
has a panel for each prediction target whose result exists.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from experiments.exp3migrationheadsgemma.config import (
    FIGURE_NAMES, FIGURES, MIGRATION_FIGURE_NAMES, PATCHING, SMOKE, TARGET_TITLES,
)
from experiments.exp3migrationheadsgemma.figures import draw_figure, draw_migration, migration_table
from experiments.exp3migrationheadsgemma.patching import result_path
from experiments.exp3migrationheadsgemma.result import PatchingResult
from experiments.exp3migrationheadsgemma.stimuli import LANGUAGES


def main(argv: Sequence[str] | None = None) -> None:
    """Draw every figure of ``config.FIGURE_NAMES`` and ``config.MIGRATION_FIGURE_NAMES`` and write the per-layer summary.

    Parameters
    ----------
    argv : Sequence[str], optional
        Arguments without the program name; default ``sys.argv[1:]``.

    Examples
    --------
    >>> main([])  # doctest: +SKIP
    <repository>/experiments/exp3migrationheadsgemma/results/figures/fig9a_japanese_matrix_verb.png
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--smoke", action="store_true", help="draw the trial results under artifacts/smoke/ instead")
    args = parser.parse_args(argv)
    source, folder = (SMOKE / "patching", SMOKE / "figures") if args.smoke else (PATCHING, FIGURES)
    sections = ["# LogitDif per layer at the source token and at the prediction position", "",
                "Written by `run_figures.py` from the stored patching results. Mean ± population standard deviation over "
                "the pairs, at two columns of each figure: the English word whose translation is predicted, and the "
                "prediction position. Layers are 0-indexed."]
    results: dict[tuple[str, str], PatchingResult] = {}
    for (key, target), name in FIGURE_NAMES.items():
        path = result_path(source, key, target)
        if args.smoke and not path.exists():
            print(f"skipped {name}: no {path}")
            continue
        result = results[key, target] = PatchingResult.load(path)
        print(draw_figure(result, folder / f"{name}.png"))
        sections += ["", f"## {name}: {LANGUAGES[key].name}, {TARGET_TITLES[target].lower()}, {len(result.logits)} pairs", "",
                     migration_table(result)]
    for key, name in MIGRATION_FIGURE_NAMES.items():
        panels = [results[key, target] for target in TARGET_TITLES if (key, target) in results]
        if not panels:
            print(f"skipped {name}: no result of {LANGUAGES[key].name}")
            continue
        print(draw_migration(panels, folder / f"{name}.png"))
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "migration_by_layer.md").write_text("\n".join(sections) + "\n")
    print(folder / "migration_by_layer.md")


if __name__ == "__main__":
    main()
