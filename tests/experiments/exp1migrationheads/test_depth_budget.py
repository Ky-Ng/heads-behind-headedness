"""The depth-budget summary (``depth_budget``, ``run_depth_budget.py``): the claims of Sec 4.1 that have no figure."""

from __future__ import annotations

import hashlib
from collections import Counter

import numpy as np
import pytest

from experiments.exp1migrationheads import run_depth_budget
from experiments.exp1migrationheads.config import FRAMES, RESULTS
from experiments.exp1migrationheads.depth_budget import (
    DepthBudgetRow, by_site_table, position_rows, spread_text, summary_markdown, tally, write_positions,
)
from residualpatching.metrics import ResidualPosition

SITES = ("Embedding", "Layer 0", "Layer 1", "Layer 2", "Layer 3")

RESEARCH_SUMMARY_SHA256 = "51ca1bcf5ed9c23ce3bda927b95079dc6c415490138895a422fe2195f68e34fe"
"""sha256 over the 171 rows of the research repository's analysis/summary_gpt2-4l2h256d-s42_full.md (written by its
``run.py summary --seed 42 --skeleton full``), one line per prediction position in file order:
``frame|predicts|prediction pos|source|migration site|source released at|stored copy|other positions intact``, joined
by newlines, with its site names ``L2 mid`` and ``L3 mid`` written as ``Layer 2`` and ``Layer 3``. The research code
also patched the stream after each layer's attention; a migration at ``L2 mid`` is a migration by the output of
layer 2, the first of this code's sites after it."""

MIGRATION_SITES = {
    # (part of speech, migration site) -> prediction positions, counted in that file
    ("relativizer", "Layer 2"): 21, ("determiner", "Layer 3"): 28, ("noun", "Layer 2"): 28, ("adjective", "Layer 2"): 28,
    ("verb", "Layer 2"): 33, ("adverb", "Layer 2"): 30, ("adverb", "Layer 3"): 3,
}


def row(part_of_speech: str = "verb", migration: str = "Layer 2", at_layer_2: float = 0.83, copy: str = "no",
        elsewhere: float = 0.01, frame_id: str = "F002") -> DepthBudgetRow:
    """A hand-made prediction position."""
    summary = ResidualPosition(10, "11_rescues", part_of_speech, 3, "3_rescues", migration, migration, copy, int(copy != "no"), 1.0)
    return DepthBudgetRow(frame_id, summary, dict(zip(SITES, (0.0, 0.0, 0.0, at_layer_2, 1.0))),
                          dict(zip(SITES, (1.0, 1.0, 1.0, 1.0 - at_layer_2, 0.0))), elsewhere)


def designed_values(n_pairs: int = 4) -> np.ndarray:
    """LogitDif ``[pair, site, position, prediction]`` of F002 in which every word migrates at layer 2 as in Fig 4c.

    At each prediction position: 0, 0, 0, 0.8, 1 from the embedding to layer 3; at its source position: 1, 1, 1, 0.2, 0;
    0.01 everywhere else.
    """
    predictions, sources = (6, 7, 8, 9, 10), (1, 2, 4, 5, 3)
    values = np.full((n_pairs, 5, 12, 5), 0.01)
    for k, (own, source) in enumerate(zip(predictions, sources)):
        values[:, :, own, k] = (0.0, 0.0, 0.0, 0.8, 1.0)
        values[:, :, source, k] = (1.0, 1.0, 1.0, 0.2, 0.0)
    return values


def test_position_rows_on_a_designed_grid(synthetic_grid):
    rows = position_rows(synthetic_grid("F002", designed_values()))
    assert [r.frame_id for r in rows] == ["F002"] * 5
    assert [r.summary.part_of_speech for r in rows] == ["determiner", "noun", "determiner", "noun", "verb"]
    assert [(r.summary.prediction_position, r.summary.source_position) for r in rows] == [(6, 1), (7, 2), (8, 4), (9, 5), (10, 3)]
    for r in rows:
        assert (r.summary.migration_site, r.summary.source_release_site, r.summary.stored_copy, r.summary.n_copies) == ("Layer 2", "Layer 2", "no", 0)
        assert list(r.at_prediction) == list(r.at_source) == list(SITES)
        assert list(r.at_prediction.values()) == pytest.approx([0.0, 0.0, 0.0, 0.8, 1.0], abs=1e-5)
        assert list(r.at_source.values()) == pytest.approx([1.0, 1.0, 1.0, 0.2, 0.0], abs=1e-5)
        assert r.elsewhere == pytest.approx(0.01, abs=1e-5) and r.summary.others_intact == 1.0


def test_position_rows_report_a_stored_copy(synthetic_grid):
    """A third position that carries the word shows up as a stored copy and in ``elsewhere``."""
    values = designed_values()
    values[:, 1, 5, 4] = 0.9  # the matrix verb (prediction 4) can also be changed from position 5 at layer 0
    rows = position_rows(synthetic_grid("F002", values))
    verb = rows[4]
    assert verb.summary.stored_copy.startswith("5_") and verb.summary.stored_copy.endswith(" at Layer 0 (IIA 1.00)")
    assert verb.summary.n_copies == 1 and verb.elsewhere == pytest.approx(0.9, abs=1e-5)
    assert all(r.summary.stored_copy == "no" and r.elsewhere == pytest.approx(0.01, abs=1e-5) for r in rows[:4])


def test_tally_and_spread_text():
    assert tally(["Layer 3", "Layer 2", "Layer 2"]) == "Layer 2: 2, Layer 3: 1" and tally([]) == ""
    assert spread_text([0.428, 0.866, 0.692]) == "0.662 [0.428, 0.866]"
    assert spread_text([-0.0004, -0.0001]) == "0.000 [0.000, 0.000]"  # never -0.000


def test_by_site_table():
    lines = by_site_table({"Verb": [row(at_layer_2=0.8), row(at_layer_2=0.9)], "Adverb": [row("adverb", at_layer_2=0.43)]},
                          lambda r: r.at_prediction)
    assert lines == ["| Part of speech | Positions | Embedding | Layer 0 | Layer 1 | Layer 2 | Layer 3 |", "|---|---|---|---|---|---|---|",
                     "| Verb | 2 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.850 [0.800, 0.900] | 1.000 [1.000, 1.000] |",
                     "| Adverb | 1 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.430 [0.430, 0.430] | 1.000 [1.000, 1.000] |"]


def test_summary_markdown_on_hand_made_rows():
    rows = [row("adverb", "Layer 2", 0.87), row("adverb", "Layer 3", 0.43, frame_id="F001"), row("determiner", "Layer 3", 0.0),
            row("noun", "Layer 2", 0.8, copy="4_this at Layer 1 (IIA 0.75)", elsewhere=0.6)]
    page = summary_markdown(rows)
    lines = page.splitlines()
    assert lines[0] == "# Depth budget and backup positions (Sec 4.1)"
    assert lines[2].startswith("Written by `run_depth_budget.py`: residual-stream patching of the checkpoint it loaded (default: the "
                               "paper's); the 2 frames F002, F001; skeleton `full`; 32 pairs per frame; 4 prediction positions. ")
    assert [line for line in lines if line.startswith("## ")] == [
        "## Where each part of speech migrates", "## LogitDif when the head-final prediction position is patched",
        "## LogitDif when the head-initial source position is patched", "## Other positions (backup positions)"]
    assert "| Adverb | 2 | Layer 2: 1, Layer 3: 1 | Layer 2: 1, Layer 3: 1 |" in lines
    assert "| Adverb | 2 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.650 [0.430, 0.870] | 1.000 [1.000, 1.000] |" in lines
    assert "| Adverb | 2 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.350 [0.130, 0.570] | 0.000 [0.000, 0.000] |" in lines
    assert "| Noun | 1 | 1 | 0.600 | 100.000% |" in lines and "| Determiner | 1 | 0 | 0.010 | 100.000% |" in lines
    # rows in the order of Table 2, parts of speech without positions left out
    assert [line.split(" | ")[0] for line in lines if line.endswith("% |")] == ["| Determiner", "| Noun", "| Adverb"]


def test_write_positions(tmp_path):
    lines = write_positions([row(), row("adverb", "Layer 3", 0.43, frame_id="F003")], tmp_path / "sub" / "depth_budget_positions.csv").read_text().splitlines()
    assert lines[0] == ("frame_id,construction,trained,prediction_position,predicts,part_of_speech,source_position,source_token,migration_site,"
                        "source_release_site,stored_copy,n_copies,others_intact,prediction_embedding,prediction_layer0,prediction_layer1,"
                        "prediction_layer2,prediction_layer3,source_embedding,source_layer0,source_layer1,source_layer2,source_layer3,elsewhere")
    assert lines[1] == ('F002,"(0,0)",yes,10,11_rescues,verb,3,3_rescues,Layer 2,Layer 2,no,0,1.000000,0.000000,0.000000,0.000000,0.830000,1.000000,'
                        "1.000000,1.000000,1.000000,0.170000,0.000000,0.010000")
    assert lines[2].startswith("F003,intransitive (1),no,10,11_rescues,adverb,3,3_rescues,Layer 3,Layer 3,no,0,") and len(lines) == 3


def test_runner_writes_summary_and_positions(tmp_path, monkeypatch, capsys):
    """The runner with the patching replaced by hand-made rows."""
    monkeypatch.setattr(run_depth_budget, "load_bridge", lambda checkpoint: checkpoint)
    monkeypatch.setattr(run_depth_budget, "patch_frames", lambda bridge: [row(), row("adverb", "Layer 3", 0.43)])
    run_depth_budget.main(["--out", str(tmp_path / "out")])
    assert sorted(path.name for path in (tmp_path / "out").iterdir()) == ["depth_budget.md", "depth_budget_positions.csv"]
    assert capsys.readouterr().out.splitlines()[0].endswith("depth_budget.md")


def test_runner_starts_by_path(run_script):
    done = run_script("run_depth_budget.py", "--help")
    assert done.returncode == 0, done.stderr
    assert "uv run python experiments/exp1migrationheads/run_depth_budget.py" in done.stdout
    assert "--checkpoint DIR" in done.stdout and "--out DIR" in done.stdout


# ---------------------------------------------------------------------------------------------------------------------
# With the paper's checkpoint: the residual stream of the twelve frames is patched again (about 3 minutes)
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.checkpoint
@pytest.mark.slow
def test_rows_equal_the_research_summary(depth_budget_rows):
    """Every prediction position: same word, source, migration site, release site and stored-copy verdict as the research run."""
    assert len(depth_budget_rows) == 171 and list(dict.fromkeys(r.frame_id for r in depth_budget_rows)) == list(FRAMES)
    lines = ["|".join([r.frame_id, r.summary.predicts, str(r.summary.prediction_position), r.summary.source_token, r.summary.migration_site,
                       r.summary.source_release_site, r.summary.stored_copy, f"{100 * r.summary.others_intact:.1f}%"]) for r in depth_budget_rows]
    assert hashlib.sha256("\n".join(lines).encode()).hexdigest() == RESEARCH_SUMMARY_SHA256
    assert Counter((r.summary.part_of_speech, r.summary.migration_site) for r in depth_budget_rows) == MIGRATION_SITES


@pytest.mark.checkpoint
@pytest.mark.slow
def test_claims_of_sec_4_1(depth_budget_rows):
    """Depth budget per part of speech, LogitDif 0 too early and after the depth budget, no backup positions."""
    by_part: dict[str, list[DepthBudgetRow]] = {}
    for r in depth_budget_rows:
        by_part.setdefault(r.summary.part_of_speech, []).append(r)
    at_layer_2 = {part: float(np.mean([r.at_prediction["Layer 2"] for r in rows])) for part, rows in by_part.items()}
    # "determiners migrate only at layer 3", "relativizers migrate completely at layer 2", "content words such as nouns,
    # verbs, adjectives, and adverbs migrate mostly by layer 2 and completely by layer 3"
    assert at_layer_2 == pytest.approx({"determiner": -0.0016, "relativizer": 0.9990, "noun": 0.8062, "adjective": 0.8047, "verb": 0.7922,
                                        "adverb": 0.6624}, abs=5e-4)
    assert min(r.at_prediction["Layer 2"] for r in by_part["adverb"]) == pytest.approx(0.428, abs=1e-3)  # adverbs of intransitive verbs: about half
    assert all(r.at_prediction["Layer 3"] == pytest.approx(1.0, abs=1e-3) for r in depth_budget_rows)
    # "patching the head-final residual stream too early ... for all parts of speech also results in LogitDif = 0"
    assert max(abs(r.at_prediction[site]) for r in depth_budget_rows for site in ("Embedding", "Layer 0", "Layer 1")) < 0.05
    assert all(abs(r.at_prediction[site]) < 0.01 for r in depth_budget_rows for site in ("Embedding", "Layer 0", "Layer 1")
               if r.summary.part_of_speech != "determiner")
    # "Patching the head-initial residual stream after the depth-budget ... results in LogitDif = 0"
    assert max(abs(r.at_source["Layer 3"]) for r in depth_budget_rows) < 1e-3
    assert max(abs(r.at_source["Layer 2"]) for r in by_part["relativizer"]) < 1e-3
    assert all(r.at_source[site] == pytest.approx(1.0, abs=0.03) for r in depth_budget_rows for site in ("Embedding", "Layer 0", "Layer 1"))
    # "there are no downstream positions with copies of the source token ('backup positions')"
    assert all(r.summary.stored_copy == "no" and r.summary.n_copies == 0 for r in depth_budget_rows)
    # a patch aimed at one word leaves the other predictions alone: in all but about 1 in 100,000 patched runs of F101, and always elsewhere
    assert all(r.summary.others_intact == 1.0 for r in depth_budget_rows if r.frame_id != "F101")
    assert min(r.summary.others_intact for r in depth_budget_rows) > 0.99999
    assert max(r.elsewhere for r in depth_budget_rows) < 0.03


@pytest.mark.checkpoint
@pytest.mark.slow
def test_stored_results_are_current(depth_budget_rows, tmp_path, same_up_to_numbers):
    """``results/depth_budget.md`` and ``results/depth_budget_positions.csv`` are what the runner computes now."""
    assert same_up_to_numbers((RESULTS / "depth_budget.md").read_text(), summary_markdown(depth_budget_rows), 2e-3)
    recomputed = write_positions(depth_budget_rows, tmp_path / "depth_budget_positions.csv").read_text()
    assert same_up_to_numbers((RESULTS / "depth_budget_positions.csv").read_text(), recomputed, 2e-5)
    assert recomputed.count("\n") == 1 + 171


@pytest.mark.checkpoint
def test_docstring_examples_that_need_the_checkpoint(run_skipped_examples):
    """The examples marked ``+SKIP`` in ``depth_budget.py`` hold on the paper's model."""
    from experiments.exp1migrationheads import depth_budget
    assert run_skipped_examples(depth_budget) == (0, 8)
