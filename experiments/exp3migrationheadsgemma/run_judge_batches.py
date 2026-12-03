"""Write the blinded batches that the judges of Table 5 read (Sec 6, App. B.2). CPU, under a second.

    uv run python experiments/exp3migrationheadsgemma/run_judge_batches.py

reads ``results/table5/translations_<language>.csv`` of both languages, shuffles the 900 rows together (seed 0) and
writes ``results/table5/judge/batch_00.csv`` .. ``batch_11.csv`` with the columns id, target language, English
sentence, translation and expected head-final structure. The construction of a sentence is not shown.

The repository ships these twelve files together with the verdicts the judges wrote for them, and with the stored
translations this script reproduces them byte for byte. If the translations were recomputed and a batch would
change, the script stops: the stored verdicts judge the stored text. ``--force`` writes the new batches anyway.
From then on ``run_table5.py`` refuses the stored verdicts, because the batches are no longer the files recorded in
``config.JUDGED_BATCH_SHA256``, until the new batches have been judged and their digests recorded there (README,
"Judging").
``--smoke`` uses the trial translations under ``artifacts/smoke/table5/`` and writes next to them.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from experiments.exp3migrationheadsgemma.config import BATCH_FIELDS, JUDGE, SEED, SMOKE, TABLE5
from experiments.exp3migrationheadsgemma.judging import batch_rows, write_batches
from experiments.exp3migrationheadsgemma.stimuli import LANGUAGES
from experiments.exp3migrationheadsgemma.translation import read_rows, translations_path


def main(argv: Sequence[str] | None = None) -> None:
    """Write the judge batches, refusing to replace a stored batch that would change.

    Parameters
    ----------
    argv : Sequence[str], optional
        Arguments without the program name; default ``sys.argv[1:]``.

    Examples
    --------
    >>> main([])  # doctest: +SKIP
    <repository>/experiments/exp3migrationheadsgemma/results/table5/judge/batch_00.csv
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--smoke", action="store_true", help="use the trial translations under artifacts/smoke/ instead")
    parser.add_argument("--force", action="store_true",
                        help="replace stored batches that differ; run_table5.py then stops until they are judged again")
    args = parser.parse_args(argv)
    translations, folder = (SMOKE / "table5", SMOKE / "table5" / "judge") if args.smoke else (TABLE5, JUDGE)
    rows = [row for key in LANGUAGES for row in read_rows(translations_path(translations, key))]
    batches = batch_rows(rows, SEED)
    stored = sorted(folder.glob("batch_*.csv"))
    changed = [path.name for path, batch in zip(stored, batches)
               if [{field: row[field] for field in BATCH_FIELDS} for row in read_rows(path)] != batch]
    if (changed or (stored and len(stored) != len(batches))) and not (args.force or args.smoke):  # trial batches are never judged
        raise SystemExit(f"{len(stored)} stored batches under {folder}, {len(batches)} new ones; these would change: {changed}. "
                         "The stored verdicts belong to the stored batches. Use --force to replace them, then redo the verdicts.")
    for path in write_batches(folder, batches):
        print(path)
    if changed and not args.smoke:
        print(f"replaced {changed}: the stored verdicts were not written for these files, and run_table5.py stops until new "
              "verdicts are stored and config.JUDGED_BATCH_SHA256 is updated (README, \"Judging\")")


if __name__ == "__main__":
    main()
