"""Evaluate a checkpoint as in paper Sec 3.2: teacher-forced exact match on the frozen evaluation sets at the offsets 0, 50 and 99. CPU, 5 to 10 minutes.

    uv run python src/training/run_evaluate.py                       # the paper's model: seed 42, step 75,000
    uv run python src/training/run_evaluate.py --checkpoint DIR --out DIR

Without ``--checkpoint`` the paper's checkpoint is taken from ``artifacts/checkpoints/gpt2-4l2h256d-s42/step075000/``
or, when it is not there, downloaded (``residualpatching.model.checkpoint_dir``).

The evaluation sets are those of the paper's training mixture (``grammar.datasets.evaluation_sets``): ``dev``
and the ``_select`` and ``_report`` halves of the held-out constructions (0,1), (1,0), (1,1), (2,0), of the
held-out intransitive construction and of the three depth-3 splits. Writes

    src/training/results/evaluation/exact_match.md               exact match per evaluation set and offset, and the mean over the offsets
    src/training/results/evaluation/exact_match_by_frame.csv     the same per frame: subset, frame_id, offset, n, exact_match, token_accuracy

The ``_report`` rows of the first file are the numbers behind "near-ceiling generalization to the out of
distribution constructions" (Sec 3.2, "Training Results"); the ``_select`` halves are scored as in training and
used by no table (README.md, "Evaluation"). The CSV file has the rows a training run appends to its
``metrics.csv`` at one evaluation, without the ``step`` column.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from residualpatching.model import checkpoint_dir, load_hf
from training.evaluation import (
    RESULT_COLUMNS, encode_evaluation_sets, evaluate, exact_match_report, exact_match_table, result_rows, write_rows,
)

DEFAULT_OUT: Path = Path(__file__).resolve().parent / "results" / "evaluation"
"""Folder of the tracked evaluation of the paper's model."""


def main(argv: list[str] | None = None) -> None:
    """Evaluate a checkpoint and write the two result files.

    Parameters
    ----------
    argv : list[str] or None
        Command-line arguments; ``None`` reads ``sys.argv``.

    Returns
    -------
    None

    Examples
    --------
    >>> main([])  # doctest: +SKIP
    | Evaluation set | Holds | Sentences | Offset 0 | Offset 50 | Offset 99 | Mean |
    ...
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=None,
                        help="checkpoint folder (default: the paper's model, seed 42 at step 75,000)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output folder (default: src/training/results/evaluation)")
    args = parser.parse_args(argv)
    checkpoint = checkpoint_dir(args.checkpoint)
    model = load_hf(checkpoint)
    data = encode_evaluation_sets()
    rows = result_rows(data, *evaluate(model, data.ids))
    write_rows(args.out / "exact_match_by_frame.csv", rows, RESULT_COLUMNS)
    (args.out / "exact_match.md").write_text(exact_match_report(rows, checkpoint))
    print(exact_match_table(rows))


if __name__ == "__main__":
    main()
