"""Table 5 (Sec 6, App. B.2): Same Syntax and Correct Translation per construction and language, with standard errors.

A cell of the table is the proportion of a construction's translations with the score, and its binomial standard
error ``sqrt(p (1 - p) / n)`` with ``n = 50``; the error is left out when it is zero. Import-only; ``run_table5.py``
is the command.
"""

from __future__ import annotations

import math

from experiments.exp3migrationheadsgemma.config import CONSTRUCTIONS, JUDGE_MODEL, JUDGES, KINDS, SCORES
from experiments.exp3migrationheadsgemma.judging import Verdict
from experiments.exp3migrationheadsgemma.stimuli import LANGUAGES


def rate(flags: list[bool]) -> tuple[float, float]:
    """A proportion and its binomial standard error.

    Parameters
    ----------
    flags : list[bool]

    Returns
    -------
    tuple[float, float]
        ``(p, sqrt(p * (1 - p) / n))``.

    Examples
    --------
    >>> rate([True, True, True, False])
    (0.75, 0.21650635094610965)
    """
    p = sum(flags) / len(flags)
    return p, math.sqrt(p * (1 - p) / len(flags))


def construction_rates(rows: list[dict[str, str]],
                       verdicts: dict[str, Verdict]) -> dict[tuple[str, tuple[int, int], str], tuple[float, float]]:
    """Per language and construction, the rate of each score.

    Parameters
    ----------
    rows : list[dict[str, str]]
        Translation rows of every language.
    verdicts : dict[str, Verdict]
        Final verdict per translation id.

    Returns
    -------
    dict[tuple[str, tuple[int, int], str], tuple[float, float]]
        ``(language key, construction, score) -> (proportion, standard error)`` with the scores of ``config.SCORES``.

    Examples
    --------
    >>> rows = [{"id": f"japanese-01-{i:03d}", "language": "japanese", "subject_degree": "0", "object_degree": "1"}
    ...         for i in range(4)]
    >>> verdicts = {row["id"]: Verdict("same", i < 2) for i, row in enumerate(rows)}
    >>> rates = construction_rates(rows, verdicts)
    >>> rates["japanese", (0, 1), "same_syntax"], rates["japanese", (0, 1), "correct"]
    ((1.0, 0.0), (0.5, 0.25))
    """
    out = {}
    for key in LANGUAGES:
        for construction in CONSTRUCTIONS:
            mine = [r["id"] for r in rows
                    if r["language"] == key and (int(r["subject_degree"]), int(r["object_degree"])) == construction]
            if mine:
                for score in SCORES:
                    out[key, construction, score] = rate([getattr(verdicts[i], score) for i in mine])
    return out


def latex_number(p: float, se: float) -> str:
    r"""One table cell: ``$0.86 \pm 0.05$``, without the error when it is zero.

    Parameters
    ----------
    p, se : float

    Returns
    -------
    str

    Examples
    --------
    >>> latex_number(0.86, 0.049), latex_number(1.0, 0.0)
    ('$0.86 \\pm 0.05$', '$1.00$')
    """
    return f"${p:.2f} \\pm {se:.2f}$" if se > 0 else f"${p:.2f}$"


def latex_table(rates: dict[tuple[str, tuple[int, int], str], tuple[float, float]], n: int) -> str:
    r"""Table 5 in LaTeX: one row per construction, Same Syntax and Correct Translation per language.

    Parameters
    ----------
    rates : dict
        From :func:`construction_rates`, complete over languages and constructions.
    n : int
        Sentences per construction and language (for the caption).

    Returns
    -------
    str
        A ``table*`` environment (``booktabs``). The caption is the caption of Table 5 as printed in the paper, with
        two substitutions: the judge is named as it was recorded (``config.JUDGE_MODEL``; the paper prints "Opus
        5.5") and the number of examples is ``n``. Its example "owl translated as bird" is the paper's
        illustration; ``owl`` is in neither word list. The label ``tab:gemma_translation`` is this repository's.

    Examples
    --------
    >>> rates = {(key, c, score): (0.5, 0.07) for key in LANGUAGES for c in CONSTRUCTIONS for score in SCORES}
    >>> latex_table(rates, 50).splitlines()[9]
    '        $(0,0)$ & $0.50 \\pm 0.07$ & $0.50 \\pm 0.07$ & $0.50 \\pm 0.07$ & $0.50 \\pm 0.07$ \\\\'
    """
    keys = list(LANGUAGES)
    lines = ["\\begin{table*}[t]", "    \\centering", "    \\small", "    \\begin{tabular}{l" + "cc" * len(keys) + "}", "        \\toprule",
             "        & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{LANGUAGES[key].name}}}" for key in keys) + " \\\\",
             "        " + "".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(keys))),
             "        Construction & " + " & ".join("Same Syntax & Correct Translation" for _ in keys) + " \\\\", "        \\midrule"]
    for construction in CONSTRUCTIONS:
        cells = [latex_number(*rates[key, construction, score]) for key in keys for score in SCORES]
        lines.append(f"        $({construction[0]},{construction[1]})$ & " + " & ".join(cells) + " \\\\")
    lines += ["        \\bottomrule", "    \\end{tabular}",
              "    \\caption{Gemma-3-4b-it translates English sentences of each construction $(s, o)$, with $s$ relative "
              "clauses nested at the matrix subject and $o$ at the matrix object. \\emph{Same Syntax}: the translated sentence "
              "matches the structure of the source (e.g. relative clauses attached to the correct noun); lexical items may be "
              "translated incorrectly (e.g. owl translated as bird is marked as correct). \\emph{Correct Translation}: the "
              "translation has the same syntax as the source and correctly translates each lexical item. Correctness is "
              f"determined by LLM judge ({JUDGE_MODEL}) across {n} examples per construction. Standard error shown when "
              "non-zero.}",
              "    \\label{tab:gemma_translation}", "\\end{table*}"]
    return "\n".join(lines) + "\n"


def markdown_table(rows: list[dict[str, str]], verdicts: dict[str, Verdict], by_judge: dict[str, dict[str, Verdict]],
                   rates: dict[tuple[str, tuple[int, int], str], tuple[float, float]]) -> str:
    """Table 5 in Markdown, followed by how the two judges agree and what the translations without the same syntax are.

    Parameters
    ----------
    rows : list[dict[str, str]]
        Translation rows of every language.
    verdicts : dict[str, Verdict]
        Final verdict per translation id.
    by_judge : dict[str, dict[str, Verdict]]
        Each judge's own verdicts.
    rates : dict
        From :func:`construction_rates`, complete over languages and constructions.

    Returns
    -------
    str

    Examples
    --------
    >>> rows = [{"id": f"{key}-{s}{o}-000", "language": key, "subject_degree": str(s), "object_degree": str(o)}
    ...         for key in LANGUAGES for s, o in CONSTRUCTIONS]
    >>> verdicts = {row["id"]: Verdict("same", row["language"] == "japanese") for row in rows}
    >>> page = markdown_table(rows, verdicts, {"a": verdicts, "b": verdicts}, construction_rates(rows, verdicts))
    >>> page.splitlines()[6]
    '| (0, 0) | 1.00 | 1.00 | 1.00 | 0.00 |'
    >>> "| Japanese | 9 | 9 | 9 / 9 / 9 | 9 / 9 / 9 |" in page, "| `same` | 9 | 9 |" in page
    (True, True)
    """
    keys = list(LANGUAGES)
    ids = {key: [row["id"] for row in rows if row["language"] == key] for key in keys}
    n = len(rows) // (len(keys) * len(CONSTRUCTIONS))
    lines = ["# Table 5: translation accuracy of Gemma-3-4b-it by construction", "",
             f"Written by `run_table5.py` from the stored translations and judge verdicts. Proportion of {n} sentences per "
             "construction ± binomial standard error (left out when zero). A construction (s, o) has s relative clauses "
             "nested at the matrix subject and o at the matrix object.", "",
             "| Construction | " + " | ".join(f"{LANGUAGES[key].name}: Same Syntax | {LANGUAGES[key].name}: Correct Translation"
                                              for key in keys) + " |",
             "|---|" + "---|---|" * len(keys)]
    for construction in CONSTRUCTIONS:
        numbers = [f"{p:.2f} ± {se:.2f}" if se > 0 else f"{p:.2f}"
                   for key in keys for p, se in (rates[key, construction, score] for score in SCORES)]
        lines.append(f"| ({construction[0]}, {construction[1]}) | " + " | ".join(numbers) + " |")
    first, second = (by_judge[judge] for judge in JUDGES)
    lines += ["", "## Judges", "",
              f"Two independent readings of every translation by {JUDGE_MODEL} (judges `a` and `b`). The judges agree on a "
              "translation when they give the same two scores. The final verdict is the adjudicated one where "
              "`judge/verdicts_adjudicated.csv` has a row, else judge `a`'s.", "",
              "| Language | Translations | Judges agree | Same Syntax: a / b / final | Correct Translation: a / b / final |",
              "|---|---|---|---|---|"]
    for key in keys:
        counts = [" / ".join(str(sum(getattr(source[i], score) for i in ids[key])) for source in (first, second, verdicts))
                  for score in SCORES]
        agree = sum(first[i].scores == second[i].scores for i in ids[key])
        lines.append(f"| {LANGUAGES[key].name} | {len(ids[key])} | {agree} | {counts[0]} | {counts[1]} |")
    lines += ["", "## Kinds of structure", "", "Final verdicts. Only `same` counts as Same Syntax.", "",
              "| Kind | " + " | ".join(LANGUAGES[key].name for key in keys) + " |", "|---|" + "---|" * len(keys)]
    for kind in KINDS:
        lines.append(f"| `{kind}` | " + " | ".join(str(sum(verdicts[i].kind == kind for i in ids[key])) for key in keys) + " |")
    return "\n".join(lines) + "\n"
