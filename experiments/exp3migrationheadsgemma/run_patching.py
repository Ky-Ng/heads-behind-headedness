"""Residual-stream patching of Gemma-3-4b-it, English to Japanese / Korean: the data of Figs 9, 10, 11 (Sec 6, App. B.3).

    sbatch slurm/run_gpu.sbatch experiments/exp3migrationheadsgemma/run_patching.py --smoke 2
    sbatch slurm/run_gpu.sbatch experiments/exp3migrationheadsgemma/run_patching.py --force

Needs a GPU with about 20 GB (float32) and the gated model ``google/gemma-3-4b-it`` under ``HF_HOME``; about 20
minutes for both languages. Per language it selects 32 valid original / counterfactual pairs and patches the residual
stream at every layer and position for the three prediction targets, writing

    results/patching/<language>/patching_<target>.npz              target: subject_noun, object_noun, matrix_verb
    results/patching/<language>/patching_<target>_run_info.json    date, model revision, library versions, seed

A result file that already exists is not recomputed. The repository ships the six files the paper's figures were
drawn from, so without ``--force`` the script has nothing to do. ``--force`` replaces those files (README, "Running
on a GPU"). ``--smoke N`` is the trial run to make first: N pairs per language from 2 + 8 N candidate sentences,
written under ``artifacts/smoke/patching/`` instead, leaving ``results/`` alone. ``run_figures.py`` draws the figures.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from experiments.exp3migrationheadsgemma.config import (
    LANGUAGE_NAMES, N_CANDIDATES, N_PAIRS, N_PREFILL, PATCHING, SMOKE, SMOKE_CANDIDATES_PER_PAIR,
)
from experiments.exp3migrationheadsgemma.patching import patch_language, result_path
from experiments.exp3migrationheadsgemma.prompting import load_model


def main(argv: Sequence[str] | None = None) -> None:
    """Parse the command line, load the model if any result is missing, and patch.

    Parameters
    ----------
    argv : Sequence[str], optional
        Arguments without the program name; default ``sys.argv[1:]``.

    Examples
    --------
    >>> main(["--language", "japanese"])  # doctest: +SKIP
    japanese: all results exist under .../results/patching (use --force to recompute)
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--language", nargs="+", choices=tuple(LANGUAGE_NAMES), default=list(LANGUAGE_NAMES))
    parser.add_argument("--device", default="cuda", help="device the model is loaded on (default: cuda)")
    parser.add_argument("--smoke", type=int, default=None, metavar="N",
                        help="trial run: N pairs per language from 2 + 8 N candidate sentences, written under artifacts/smoke/")
    parser.add_argument("--force", action="store_true", help="recompute results that already exist")
    args = parser.parse_args(argv)
    folder = PATCHING if args.smoke is None else SMOKE / "patching"
    n_pairs, n_candidates = (N_PAIRS, N_CANDIDATES) if args.smoke is None else (args.smoke, SMOKE_CANDIDATES_PER_PAIR * args.smoke)
    todo = {key: [target for target in N_PREFILL if args.force or not result_path(folder, key, target).exists()]
            for key in args.language}
    for key, targets in todo.items():
        if not targets:
            print(f"{key}: all results exist under {folder} (use --force to recompute)")
    if not any(todo.values()):
        return
    model, tokenizer = load_model(args.device)
    for key, targets in todo.items():
        if targets:
            patch_language(model, tokenizer, key, targets, folder, n_pairs, n_candidates, args.device)


if __name__ == "__main__":
    main()
