"""Table 5 (``table5``, ``run_table5.py``): every cell of the paper's table from the stored translations and verdicts."""

from __future__ import annotations

import math

import pytest

from experiments.exp3migrationheadsgemma import run_judge_batches, run_table5
from experiments.exp3migrationheadsgemma.config import CONSTRUCTIONS, JUDGE, TABLE5, VERDICT_FIELDS
from experiments.exp3migrationheadsgemma.judging import Verdict, load_verdicts
from experiments.exp3migrationheadsgemma.stimuli import LANGUAGES
from experiments.exp3migrationheadsgemma.table5 import construction_rates, latex_number, latex_table, markdown_table, rate
from experiments.exp3migrationheadsgemma.translation import read_rows, translations_path, write_rows

PAPER_TABLE5 = {
    # construction -> ((Japanese Same Syntax, SE), (Japanese Correct Translation, SE), (Korean Same Syntax, SE),
    # (Korean Correct Translation, SE)) as printed in Table 5 of the paper; None where the paper prints no error
    (0, 0): ((0.98, 0.02), (0.84, 0.05), (0.96, 0.03), (0.82, 0.05)),
    (0, 1): ((0.72, 0.06), (0.54, 0.07), (0.74, 0.06), (0.40, 0.07)),
    (0, 2): ((0.14, 0.05), (0.08, 0.04), (0.18, 0.05), (0.04, 0.03)),
    (1, 0): ((0.42, 0.07), (0.26, 0.06), (0.52, 0.07), (0.30, 0.06)),
    (1, 1): ((0.38, 0.07), (0.24, 0.06), (0.48, 0.07), (0.14, 0.05)),
    (1, 2): ((0.04, 0.03), (0.00, None), (0.14, 0.05), (0.02, 0.02)),
    (2, 0): ((0.20, 0.06), (0.10, 0.04), (0.18, 0.05), (0.04, 0.03)),
    (2, 1): ((0.12, 0.05), (0.06, 0.03), (0.10, 0.04), (0.06, 0.03)),
    (2, 2): ((0.04, 0.03), (0.00, None), (0.00, None), (0.00, None)),
}

COUNTS_OF_50 = {
    # construction -> the same four cells as numbers of translations out of 50, counted from the stored verdicts
    (0, 0): (49, 42, 48, 41), (0, 1): (36, 27, 37, 20), (0, 2): (7, 4, 9, 2), (1, 0): (21, 13, 26, 15), (1, 1): (19, 12, 24, 7),
    (1, 2): (2, 0, 7, 1), (2, 0): (10, 5, 9, 2), (2, 1): (6, 3, 5, 3), (2, 2): (2, 0, 0, 0),
}

TABULAR_ROWS = r"""        $(0,0)$ & $0.98 \pm 0.02$ & $0.84 \pm 0.05$ & $0.96 \pm 0.03$ & $0.82 \pm 0.05$ \\
        $(0,1)$ & $0.72 \pm 0.06$ & $0.54 \pm 0.07$ & $0.74 \pm 0.06$ & $0.40 \pm 0.07$ \\
        $(0,2)$ & $0.14 \pm 0.05$ & $0.08 \pm 0.04$ & $0.18 \pm 0.05$ & $0.04 \pm 0.03$ \\
        $(1,0)$ & $0.42 \pm 0.07$ & $0.26 \pm 0.06$ & $0.52 \pm 0.07$ & $0.30 \pm 0.06$ \\
        $(1,1)$ & $0.38 \pm 0.07$ & $0.24 \pm 0.06$ & $0.48 \pm 0.07$ & $0.14 \pm 0.05$ \\
        $(1,2)$ & $0.04 \pm 0.03$ & $0.00$ & $0.14 \pm 0.05$ & $0.02 \pm 0.02$ \\
        $(2,0)$ & $0.20 \pm 0.06$ & $0.10 \pm 0.04$ & $0.18 \pm 0.05$ & $0.04 \pm 0.03$ \\
        $(2,1)$ & $0.12 \pm 0.05$ & $0.06 \pm 0.03$ & $0.10 \pm 0.04$ & $0.06 \pm 0.03$ \\
        $(2,2)$ & $0.04 \pm 0.03$ & $0.00$ & $0.00$ & $0.00$ \\"""
"""The nine body rows of the table, copied from ``paper_assets/resid_patch/gemma3_4b_it/translation_ladder_table.tex`` of the
research repository, the file the paper's Table 5 was typeset from."""

COLUMNS = (("japanese", "same_syntax"), ("japanese", "correct"), ("korean", "same_syntax"), ("korean", "correct"))


@pytest.fixture(scope="module")
def stored():
    """Stored translation rows, final verdicts, per-judge verdicts and rates."""
    rows = [row for key in LANGUAGES for row in read_rows(translations_path(TABLE5, key))]
    verdicts, by_judge = load_verdicts(JUDGE, [row["id"] for row in rows])
    return rows, verdicts, by_judge, construction_rates(rows, verdicts)


@pytest.mark.parametrize("construction", CONSTRUCTIONS)
def test_every_cell_of_the_paper_table(stored, construction):
    """All 36 values of Table 5 and their standard errors, at the two decimals the paper prints."""
    rates = stored[3]
    for (key, score), (value, error), count in zip(COLUMNS, PAPER_TABLE5[construction], COUNTS_OF_50[construction]):
        p, se = rates[key, construction, score]
        assert p == count / 50 and f"{p:.2f}" == f"{value:.2f}", (construction, key, score)
        assert se == pytest.approx(math.sqrt(p * (1 - p) / 50))  # binomial standard error, n = 50
        if error is None:
            assert se == 0.0 and latex_number(p, se) == f"${value:.2f}$"
        else:
            assert f"{se:.2f}" == f"{error:.2f}" and latex_number(p, se) == f"${value:.2f} \\pm {error:.2f}$"


def test_the_table_has_36_cells_and_50_sentences_each(stored):
    rows, _, _, rates = stored
    assert len(rates) == 36 and len(rows) == 900
    for key in LANGUAGES:
        for construction in CONSTRUCTIONS:
            assert sum(r["language"] == key and (int(r["subject_degree"]), int(r["object_degree"])) == construction for r in rows) == 50


def test_latex_table_body_is_the_paper_table(stored):
    table = latex_table(stored[3], 50)
    lines = table.splitlines()
    assert "\n".join(lines[9:18]) == TABULAR_ROWS
    assert lines[:9] == [r"\begin{table*}[t]", r"    \centering", r"    \small", r"    \begin{tabular}{lcccc}", r"        \toprule",
                         r"        & \multicolumn{2}{c}{Japanese} & \multicolumn{2}{c}{Korean} \\", r"        \cmidrule(lr){2-3}\cmidrule(lr){4-5}",
                         r"        Construction & Same Syntax & Correct Translation & Same Syntax & Correct Translation \\", r"        \midrule"]
    assert lines[18:20] == [r"        \bottomrule", r"    \end{tabular}"] and lines[-1] == r"\end{table*}"
    assert "LLM judge (Claude Opus) across 50 examples per construction. Standard error shown when non-zero.}" in lines[20]
    assert table == (TABLE5 / "table5.tex").read_text()  # the tracked file is what the code writes


def test_rate_and_latex_number():
    assert rate([True, True, True, False]) == (0.75, pytest.approx(math.sqrt(0.75 * 0.25 / 4)))
    assert rate([False] * 50) == (0.0, 0.0) and rate([True] * 50) == (1.0, 0.0)
    assert latex_number(0.86, 0.049) == r"$0.86 \pm 0.05$" and latex_number(1.0, 0.0) == "$1.00$"


def test_markdown_table(stored):
    rows, verdicts, by_judge, rates = stored
    page = markdown_table(rows, verdicts, by_judge, rates)
    assert page == (TABLE5 / "table5.md").read_text()  # the tracked file is what the code writes
    assert "| (0, 0) | 0.98 ± 0.02 | 0.84 ± 0.05 | 0.96 ± 0.03 | 0.82 ± 0.05 |" in page
    assert "| (2, 2) | 0.04 ± 0.03 | 0.00 | 0.00 | 0.00 |" in page
    assert "| Japanese | 450 | 445 | 152 / 151 / 152 | 107 / 108 / 106 |" in page
    assert "| Korean | 450 | 444 | 163 / 164 / 165 | 92 / 93 / 91 |" in page
    kinds = {"same": (152, 165), "scrambled": (3, 4), "gap_changed": (39, 82), "passive": (35, 15), "attachment_changed": (26, 21),
             "not_relative": (114, 71), "missing_or_extra": (61, 73), "other": (20, 19)}
    assert all(f"| `{kind}` | {japanese} | {korean} |" in page for kind, (japanese, korean) in kinds.items())
    assert sum(japanese for japanese, _ in kinds.values()) == sum(korean for _, korean in kinds.values()) == 450


def test_run_table5_writes_both_files(tmp_path, monkeypatch, capsys):
    """The command, with its output redirected: reads the stored translations and verdicts, writes the two tables."""
    for key in LANGUAGES:
        (tmp_path / f"translations_{key}.csv").write_bytes(translations_path(TABLE5, key).read_bytes())
    monkeypatch.setattr(run_table5, "TABLE5", tmp_path)
    run_table5.main([])
    assert (tmp_path / "table5.tex").read_text() == (TABLE5 / "table5.tex").read_text()
    assert (tmp_path / "table5.md").read_text() == (TABLE5 / "table5.md").read_text()
    assert capsys.readouterr().out.splitlines() == [str(tmp_path / "table5.tex"), str(tmp_path / "table5.md")]


def test_run_table5_refuses_translations_the_judges_did_not_read(tmp_path, monkeypatch):
    """A recomputed translation that differs from the judged text makes the stored verdicts inapplicable."""
    for key in LANGUAGES:
        rows = read_rows(translations_path(TABLE5, key))
        if key == "korean":
            rows[3]["translation"] += " (changed)"
        write_rows(translations_path(tmp_path, key), tuple(rows[0]), rows)
    monkeypatch.setattr(run_table5, "TABLE5", tmp_path)
    with pytest.raises(SystemExit, match=r"1 translations differ from the text the judges read \(e.g. \['korean-00-003'\]\)"):
        run_table5.main([])
    assert not (tmp_path / "table5.tex").exists()


def test_stored_verdicts_are_refused_after_retranslating_and_rewriting_the_batches(tmp_path, monkeypatch, capsys):
    """The documented way to new translations: translate again, ``run_judge_batches.py --force``, then the table.

    After the second step every translation equals the text in the batches again, but the stored verdicts were
    written for other batches. The table must not be made from them.
    """
    judge = tmp_path / "judge"
    judge.mkdir()
    for path in JUDGE.iterdir():
        (judge / path.name).write_bytes(path.read_bytes())
    for key in LANGUAGES:
        rows = read_rows(translations_path(TABLE5, key))
        if key == "korean":
            rows[6]["translation"] = "개가 새를 본다."  # what a rerun on the GPU may write for korean-00-006
        write_rows(translations_path(tmp_path, key), tuple(rows[0]), rows)
    for module in (run_judge_batches, run_table5):
        monkeypatch.setattr(module, "TABLE5", tmp_path)
        monkeypatch.setattr(module, "JUDGE", judge)
    with pytest.raises(SystemExit, match="1 translations differ from the text the judges read"):
        run_table5.main([])
    with pytest.raises(SystemExit, match="these would change"):
        run_judge_batches.main([])
    run_judge_batches.main(["--force"])
    changed = [path.name for path in sorted(judge.glob("batch_*.csv")) if path.read_bytes() != (JUDGE / path.name).read_bytes()]
    assert len(changed) == 1 and f"replaced {changed}" in capsys.readouterr().out
    with pytest.raises(SystemExit, match=rf"1 judge batches under .* are not the files the stored verdicts were written for .*{changed[0]}"):
        run_table5.main([])
    assert not (tmp_path / "table5.tex").exists() and not (tmp_path / "table5.md").exists()
    (judge / changed[0]).write_bytes((JUDGE / changed[0]).read_bytes())  # the judged batch back, the new translation kept
    with pytest.raises(SystemExit, match="1 translations differ from the text the judges read"):
        run_table5.main([])


def test_table_from_made_up_verdicts(tmp_path):
    """Two sentences per construction and language; the first has the same syntax, and its words are right in Japanese only."""
    rows = [{"id": f"{key}-{s}{o}-{index:03d}", "language": key, "subject_degree": str(s), "object_degree": str(o)}
            for key in LANGUAGES for s, o in CONSTRUCTIONS for index in range(2)]
    ids = [row["id"] for row in rows]
    for judge in ("a", "b"):
        verdicts = [{"id": i, "kind": "same" if i.endswith("000") else ("passive" if judge == "a" else "other"),
                     "words_correct": str(int(i.endswith("000") and i.startswith("japanese") and not (judge == "b" and i == "japanese-11-000"))),
                     "reason": ""} for i in ids]
        write_rows(tmp_path / f"verdicts_{judge}_batch_00.csv", VERDICT_FIELDS, verdicts)
    with pytest.raises(AssertionError, match="japanese-11-000: the judges disagree"):
        load_verdicts(tmp_path, ids)
    write_rows(tmp_path / "verdicts_adjudicated.csv", VERDICT_FIELDS,
               [{"id": "japanese-11-000", "kind": "same", "words_correct": "1", "reason": "ruling"}])
    final, by_judge = load_verdicts(tmp_path, ids)
    assert final["japanese-11-000"] == Verdict("same", True) and final["japanese-00-001"].kind == "passive" and by_judge["b"]["japanese-00-001"].kind == "other"
    rates = construction_rates(rows, final)
    half = (0.5, pytest.approx(0.5 / 2 ** 0.5))
    assert all(rates[key, c, "same_syntax"] == half for key in LANGUAGES for c in CONSTRUCTIONS)
    assert all(rates["japanese", c, "correct"] == half and rates["korean", c, "correct"] == (0.0, 0.0) for c in CONSTRUCTIONS)
    table = latex_table(rates, 2)
    assert table.count(r"$0.50 \pm 0.35$") == 27 and table.count("$0.00$") == 9 and r"$(2,1)$ & " in table and table.count(r"\\") == 11
    page = markdown_table(rows, final, by_judge, rates)
    assert "| (0, 0) | 0.50 ± 0.35 | 0.50 ± 0.35 | 0.50 ± 0.35 | 0.00 |" in page
    assert "| Japanese | 18 | 17 | 9 / 9 / 9 | 9 / 8 / 9 |" in page and "| Korean | 18 | 18 | 9 / 9 / 9 | 0 / 0 / 0 |" in page
    assert "| `same` | 9 | 9 |" in page and "| `passive` | 9 | 9 |" in page and "| `other` | 0 | 0 |" in page
