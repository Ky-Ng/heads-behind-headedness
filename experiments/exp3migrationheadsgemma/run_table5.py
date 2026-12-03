"""Table 5 (Sec 6, App. B.2) from the stored translations and judge verdicts. CPU, under a second.

    uv run python experiments/exp3migrationheadsgemma/run_table5.py

reads ``results/table5/translations_<language>.csv`` and, under ``results/table5/judge/``, the judge batches, both
judges' verdicts (``verdicts_<judge>_batch_<k>.csv``) and ``verdicts_adjudicated.csv``; writes

    results/table5/table5.tex    the table as in the paper
    results/table5/table5.md     the same numbers in Markdown, the judges' agreement, the kinds of structure

The verdicts were written by LLM judges and are stored data (README, "Judging"). A verdict names a translation by
its id only, so the script checks two things before it uses them and stops if one fails: every translation is the
text of its id in the judge batches, and the judge batches are, byte for byte, the files the verdicts were written
for (``config.JUDGED_BATCH_SHA256``). Recomputed translations therefore cannot be scored with the stored verdicts,
whether or not ``run_judge_batches.py --force`` has rewritten the batches for them.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from experiments.exp3migrationheadsgemma.config import CONSTRUCTIONS, JUDGE, TABLE5
from experiments.exp3migrationheadsgemma.judging import batches_not_judged, load_verdicts
from experiments.exp3migrationheadsgemma.stimuli import LANGUAGES
from experiments.exp3migrationheadsgemma.table5 import construction_rates, latex_table, markdown_table
from experiments.exp3migrationheadsgemma.translation import read_rows, translations_path


def main(argv: Sequence[str] | None = None) -> None:
    """Compute the rates of Table 5 and write the LaTeX and Markdown tables.

    Parameters
    ----------
    argv : Sequence[str], optional
        Arguments without the program name; default ``sys.argv[1:]``.

    Examples
    --------
    >>> main([])  # doctest: +SKIP
    <repository>/experiments/exp3migrationheadsgemma/results/table5/table5.tex
    <repository>/experiments/exp3migrationheadsgemma/results/table5/table5.md
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.parse_args(argv)
    rows = [row for key in LANGUAGES for row in read_rows(translations_path(TABLE5, key))]
    judged = {row["id"]: row["translation"] for path in sorted(JUDGE.glob("batch_*.csv")) for row in read_rows(path)}
    stale = [row["id"] for row in rows if judged.get(row["id"]) != row["translation"]]
    if stale:
        raise SystemExit(f"{len(stale)} translations differ from the text the judges read (e.g. {stale[:3]}); "
                         "the stored verdicts do not apply to them. See README, \"Judging\".")
    replaced = batches_not_judged(JUDGE)
    if replaced:
        raise SystemExit(f"{len(replaced)} judge batches under {JUDGE} are not the files the stored verdicts were written for "
                         f"(config.JUDGED_BATCH_SHA256), e.g. {replaced[:3]}; the stored verdicts do not apply. "
                         "See README, \"Judging\".")
    verdicts, by_judge = load_verdicts(JUDGE, [row["id"] for row in rows])
    rates = construction_rates(rows, verdicts)
    table = TABLE5 / "table5.tex"
    table.write_text(latex_table(rates, len(rows) // (len(LANGUAGES) * len(CONSTRUCTIONS))))
    page = TABLE5 / "table5.md"
    page.write_text(markdown_table(rows, verdicts, by_judge, rates))
    print(table, page, sep="\n")


if __name__ == "__main__":
    main()
