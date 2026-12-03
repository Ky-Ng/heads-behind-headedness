"""Gemma-3-4b-it's greedy translations of the construction sentences: the raw material of Table 5 (Sec 6, App. B.2).

    sbatch slurm/run_gpu.sbatch experiments/exp3migrationheadsgemma/run_translate.py --smoke 2
    sbatch slurm/run_gpu.sbatch experiments/exp3migrationheadsgemma/run_translate.py --force

Needs a GPU with about 20 GB (float32) and the gated model ``google/gemma-3-4b-it`` under ``HF_HOME``; about 25
minutes for the 900 translations (50 per construction, nine constructions, two languages). Writes

    results/table5/translations_<language>.csv              one row per sentence
    results/table5/translations_<language>_run_info.json    date, model revision, library versions, seed

A translation file that already exists is not recomputed. The repository ships the two files that were judged for
Table 5, so without ``--force`` the script has nothing to do. ``--force`` replaces them (README, "Running on a
GPU"). The stored judge verdicts belong to the stored translations: if a recomputed file differs from the stored
one in any translation, ``run_table5.py`` stops until the new translations have been judged (README, "Judging").
``--smoke N`` is the trial run to make first: N sentences per construction, written under ``artifacts/smoke/table5/``
instead, leaving ``results/`` alone.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence

from experiments.exp3migrationheadsgemma.config import (
    LANGUAGE_NAMES, N_PER_CONSTRUCTION, SEED, SMOKE, TABLE5, TRANSLATION_FIELDS, TRANSLATION_MAX_NEW_TOKENS,
)
from experiments.exp3migrationheadsgemma.prompting import load_model, run_info
from experiments.exp3migrationheadsgemma.translation import translate, translations_path, write_rows


def main(argv: Sequence[str] | None = None) -> None:
    """Parse the command line, load the model if any translation file is missing, and translate.

    Parameters
    ----------
    argv : Sequence[str], optional
        Arguments without the program name; default ``sys.argv[1:]``.

    Examples
    --------
    >>> main(["--language", "korean"])  # doctest: +SKIP
    korean: .../results/table5/translations_korean.csv exists (use --force to recompute)
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--language", nargs="+", choices=tuple(LANGUAGE_NAMES), default=list(LANGUAGE_NAMES))
    parser.add_argument("--device", default="cuda", help="device the model is loaded on (default: cuda)")
    parser.add_argument("--smoke", type=int, default=None, metavar="N",
                        help="trial run: N sentences per construction, written under artifacts/smoke/")
    parser.add_argument("--force", action="store_true", help="recompute translation files that already exist")
    args = parser.parse_args(argv)
    folder = TABLE5 if args.smoke is None else SMOKE / "table5"
    n = N_PER_CONSTRUCTION if args.smoke is None else args.smoke
    todo = [key for key in args.language if args.force or not translations_path(folder, key).exists()]
    for key in args.language:
        if key not in todo:
            print(f"{key}: {translations_path(folder, key)} exists (use --force to recompute)")
    if not todo:
        return
    model, tokenizer = load_model(args.device)
    for key in todo:
        path = translations_path(folder, key)
        write_rows(path, TRANSLATION_FIELDS, translate(model, tokenizer, key, n))
        info = run_info(args.device, language=key, seed=SEED, n_per_construction=n, max_new_tokens=TRANSLATION_MAX_NEW_TOKENS)
        path.with_name(f"{path.stem}_run_info.json").write_text(json.dumps(info, indent=2) + "\n")
        print(path, flush=True)


if __name__ == "__main__":
    main()
