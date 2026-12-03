"""Tests of training/evaluation.py: teacher-forced exact match at the offsets 0, 50, 99; the paper's checkpoint reproduces the research run."""

from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn
from transformers import GPT2LMHeadModel

from grammar.datasets import evaluation_sets
from grammar.vocab import VOCAB
from training.batches import encode
from training.evaluation import (
    POOLED_COLUMNS, REPOSITORY, RESULT_COLUMNS, EvaluationData, checkpoint_label, evaluate, exact_match, exact_match_report,
    exact_match_table, markdown_table, mean_over_offsets, pool_frames, read_rows, result_rows, split_label, write_rows,
)

RESULTS = Path(__file__).resolve().parents[2] / "src" / "training" / "results" / "evaluation"

# From the research run of the paper's model (gpt2-4l2h256d-s42, five-construction mixture), file metrics.csv, the
# 2,778 rows of its last evaluation (step 75000, written on the GPU that trained it):
# sha256 of those rows without the `step` column, as CSV text with the header and \r\n line ends ...
STEP_75000_SHA256 = "b12abde01489c6f560804e289fbcbe9ed1aa0d70fd4fadcff7936a60aacaab9c"
# ... and, summed over frames, the number of exactly translated sentences of the `_report` halves at the offsets
# (0, 50, 99) and the number of sentences. The means over the offsets are the paper run's final numbers:
# (1,1) 99.97 %, (0,1) 95.74 %, (1,0) 99.97 %, (2,0) 95.48 %.
REPORT_EXACT = {
    "subj1_obj1_report": ((1007, 1008, 1008), 1008),
    "subj0_obj1_report": ((926, 977, 975), 1002),
    "subj1_obj0_report": ((1001, 1002, 1002), 1002),
    "subj2_obj0_report": ((967, 966, 937), 1002),
    "intransitive_subj1_report": ((1002, 1002, 1002), 1002),
    "rc_rc_rc_matrix_subject_report": ((0, 0, 0), 1320),
    "rc_rc_rc_matrix_object_report": ((2, 5, 1), 1200),
    "rc_rc_rc_matrix_both_report": ((0, 0, 0), 1440),
}
PAPER_NUMBERS = {"subj1_obj1_report": 99.97, "subj0_obj1_report": 95.74, "subj1_obj0_report": 99.97, "subj2_obj0_report": 95.48}


class Oracle(nn.Module):
    """A stand-in model that predicts the gold next token everywhere, except at the positions listed in ``wrong``."""

    def __init__(self, ids: torch.Tensor, wrong: dict[int, list[int]] | None = None) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1))
        self.config = SimpleNamespace(n_positions=189)
        self.rows = {tuple(row[:-1]): i for i, row in enumerate(ids.tolist())}
        self.ids, self.wrong = ids, wrong or {}
        self.first_positions: list[int] = []

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, position_ids: torch.Tensor) -> SimpleNamespace:
        self.first_positions.append(int(position_ids[0, 0]))
        logits = torch.zeros(*input_ids.shape, 271)
        for b, row in enumerate(input_ids.tolist()):
            i = self.rows[tuple(row)]
            targets = self.ids[i, 1:].clone()
            for position in self.wrong.get(i, []):
                targets[position] = (targets[position] + 1) % 271
            logits[b, torch.arange(len(row)), targets] = 1.0
        return SimpleNamespace(logits=logits)


def toy_ids() -> torch.Tensor:
    return torch.tensor([encode(("cats", "sleep"), ("cats", "sleep")),
                         encode(("the", "dog", "chases", "cats"), ("the", "dog", "cats", "chases"))])


def test_evaluation_sets_are_the_grammar_s(evaluation_data: EvaluationData) -> None:
    sets = evaluation_sets()
    assert len(evaluation_data.subsets) == 20_016 == sum(len(examples) for examples in sets.values())
    assert tuple(dict.fromkeys(evaluation_data.subsets)) == tuple(sets) and len(sets) == 17
    assert tuple(evaluation_data.ids.shape) == (20_016, 90) and evaluation_data.ids.dtype == torch.long
    first = sets["subj1_obj0_report"][0]
    i = evaluation_data.subsets.index("subj1_obj0_report")
    assert evaluation_data.frame_ids[i] == first.frame_id == "F006"
    n = len(first.head_initial)
    assert VOCAB.decode(evaluation_data.ids[i, :2 * n + 2].tolist()) == ["<bos>", *first.head_initial, "<sep>", *first.head_final]


def test_exact_match_is_teacher_forced_over_the_head_final_positions() -> None:
    ids = toy_ids()
    exact, token_accuracy = evaluate(Oracle(ids), ids)
    assert exact.shape == (3, 2) and exact.all() and (token_accuracy == 1.0).all()
    # sentence 0: a wrong prediction of its second head-final word (target index 4); sentence 1: a wrong head-initial
    # word (index 1) and a wrong <sep> (index 4), neither of which counts
    exact, token_accuracy = evaluate(Oracle(ids, {0: [4], 1: [1, 4]}), ids)
    assert exact.tolist() == [[False, True]] * 3
    assert token_accuracy.tolist() == [[0.5, 1.0]] * 3
    assert exact.dtype == bool and token_accuracy.dtype == np.float32


def test_every_sentence_is_scored_at_the_offsets_0_50_99() -> None:
    ids = toy_ids()
    model = Oracle(ids)
    evaluate(model, ids, batch_size=1)
    assert model.first_positions == [0, 0, 50, 50, 99, 99]


def test_evaluate_restores_the_training_mode() -> None:
    ids = toy_ids()
    model = Oracle(ids).train()
    evaluate(model, ids)
    assert model.training
    model.eval()
    evaluate(model, ids)
    assert not model.training


def test_result_rows_and_their_means() -> None:
    data = EvaluationData(("dev", "dev", "dev", "x_report"), ("F002", "F001", "F002", "F009"), torch.zeros(4, 90, dtype=torch.long))
    exact = np.array([[True, False, False, True], [True, True, True, True], [False, False, False, True]])
    accuracy = np.array([[1.0, 0.5, 0.25, 1.0], [1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 1.0]], dtype=np.float32)
    rows = result_rows(data, exact, accuracy)
    assert RESULT_COLUMNS == ("subset", "frame_id", "offset", "n", "exact_match", "token_accuracy")
    assert [tuple(row) for row in rows] == [RESULT_COLUMNS] * 9
    assert [(row["subset"], row["frame_id"], row["offset"], row["n"]) for row in rows] == [
        ("dev", "F001", 0, 1), ("dev", "F001", 50, 1), ("dev", "F001", 99, 1),
        ("dev", "F002", 0, 2), ("dev", "F002", 50, 2), ("dev", "F002", 99, 2),
        ("x_report", "F009", 0, 1), ("x_report", "F009", 50, 1), ("x_report", "F009", 99, 1)]
    assert [row["exact_match"] for row in rows] == [0.0, 1.0, 0.0, 0.5, 1.0, 0.0, 1.0, 1.0, 1.0]
    assert rows[3]["token_accuracy"] == 0.625
    scores = exact_match(rows)
    assert scores == {"dev": {0: 1 / 3, 50: 1.0, 99: 0.0}, "x_report": {0: 1.0, 50: 1.0, 99: 1.0}}
    assert mean_over_offsets(scores["dev"]) == pytest.approx(4 / 9)       # the mean over all (sentence, offset) pairs
    pooled = pool_frames(rows)
    assert POOLED_COLUMNS == ("subset", "offset", "n", "exact_match", "token_accuracy")
    assert [tuple(row) for row in pooled] == [POOLED_COLUMNS] * 6
    assert [(row["subset"], row["offset"], row["n"]) for row in pooled] == [
        ("dev", 0, 3), ("dev", 50, 3), ("dev", 99, 3), ("x_report", 0, 1), ("x_report", 50, 1), ("x_report", 99, 1)]
    assert pooled[0]["exact_match"] == 1 / 3 and pooled[0]["token_accuracy"] == pytest.approx((0.5 + 2 * 0.625) / 3)
    assert pool_frames([{key: str(value) for key, value in row.items()} for row in rows]) == pooled   # rows read back from a file


def test_rows_are_written_as_csv_with_one_header(tmp_path: Path) -> None:
    rows = [{"subset": "dev", "frame_id": "F001", "offset": 0, "n": 24, "exact_match": 1.0, "token_accuracy": 0.9990234375}]
    path = write_rows(tmp_path / "run" / "metrics.csv", rows, RESULT_COLUMNS)
    write_rows(path, rows, RESULT_COLUMNS, append=True)
    assert path.read_bytes() == (b"subset,frame_id,offset,n,exact_match,token_accuracy\r\n"
                                 b"dev,F001,0,24,1.0,0.9990234375\r\ndev,F001,0,24,1.0,0.9990234375\r\n")
    assert read_rows(path) == [{key: str(value) for key, value in rows[0].items()}] * 2
    write_rows(path, rows, RESULT_COLUMNS)                               # without append the file is replaced
    assert len(read_rows(path)) == 1


def test_the_columns_given_are_the_header_and_a_misfit_row_leaves_the_file_alone(tmp_path: Path) -> None:
    row = {"n": 24, "subset": "dev"}
    path = write_rows(tmp_path / "rows.csv", [row], ("subset", "n"))     # the header is the columns, not the key order
    assert path.read_bytes() == b"subset,n\r\ndev,24\r\n"
    for misfit in ({"subset": "dev"}, {**row, "step": 1}):               # a missing key, an extra key
        with pytest.raises(ValueError, match="are not the columns"):
            write_rows(path, [row, misfit], ("subset", "n"))
        assert path.read_bytes() == b"subset,n\r\ndev,24\r\n"
    assert write_rows(tmp_path / "empty.csv", [], ("subset", "n")).read_bytes() == b"subset,n\r\n"


def test_split_labels() -> None:
    assert [split_label(s) for s in ("dev", "subj1_obj1", "subj0_obj1", "subj1_obj0", "subj2_obj0")] == [
        "training frames", "(1,1)", "(0,1)", "(1,0)", "(2,0)"]
    assert split_label("intransitive_subj1") == "intransitive (1)"
    assert split_label("rc_rc_rc_matrix_subject") == "depth 3, subject"


def test_exact_match_table_and_report() -> None:
    assert markdown_table(["a", "b"], [["1", "2"], ["3", "4"]]) == "| a | b |\n|---|---|\n| 1 | 2 |\n| 3 | 4 |"
    rows = [{"subset": "subj2_obj0_report", "frame_id": f, "offset": o, "n": 2, "exact_match": e, "token_accuracy": e}
            for f, o, e in (("F037", 0, 1.0), ("F038", 0, 0.5), ("F037", 50, 1.0), ("F038", 50, 1.0), ("F037", 99, 0.0), ("F038", 99, 0.0))]
    table = exact_match_table(rows)
    assert table.splitlines() == [
        "| Evaluation set | Holds | Sentences | Offset 0 | Offset 50 | Offset 99 | Mean |",
        "|---|---|---|---|---|---|---|",
        "| `subj2_obj0_report` | (2,0) | 4 | 75.00 | 100.00 | 0.00 | 58.33 |"]
    text = exact_match_report(rows, REPOSITORY / "artifacts" / "training" / "00_22" / "gpt2-4l4h256d-s43" / "checkpoints" / "step075000")
    assert text.splitlines()[0] == "# Exact match of `artifacts/training/00_22/gpt2-4l4h256d-s43/checkpoints/step075000`"
    assert text.endswith(table + "\n") and "`_report` halves" in text and "run_evaluate.py" in text


def test_checkpoint_label_never_holds_an_absolute_path() -> None:
    assert REPOSITORY == Path(__file__).resolve().parents[2]
    inside = REPOSITORY / "artifacts" / "training" / "00_22" / "gpt2-4l4h256d-s43" / "checkpoints" / "step075000"
    assert checkpoint_label(inside) == "artifacts/training/00_22/gpt2-4l4h256d-s43/checkpoints/step075000"
    assert checkpoint_label(Path("/somewhere/else/gpt2-4l2h256d-s42/step075000")) == "gpt2-4l2h256d-s42/step075000"


# ----------------------------------------------------------------------------------------------- the paper's checkpoint

@pytest.mark.checkpoint
def test_paper_checkpoint_translates_the_training_frames(checkpoint_dir: Path, evaluation_data: EvaluationData) -> None:
    model = GPT2LMHeadModel.from_pretrained(checkpoint_dir).eval()
    exact, token_accuracy = evaluate(model, evaluation_data.ids[:96])    # dev sentences of F001 .. F045
    assert set(evaluation_data.subsets[:96]) == {"dev"}
    assert exact.all() and (token_accuracy == 1.0).all()


@pytest.mark.checkpoint
@pytest.mark.slow
def test_paper_checkpoint_reproduces_the_final_numbers_of_the_research_run(checkpoint_dir: Path, evaluation_data: EvaluationData) -> None:
    """The four held-out constructions of Sec 3.2, report halves: about two minutes on a CPU."""
    model = GPT2LMHeadModel.from_pretrained(checkpoint_dir).eval()
    keep = [i for i, subset in enumerate(evaluation_data.subsets) if subset in PAPER_NUMBERS]
    data = EvaluationData(tuple(evaluation_data.subsets[i] for i in keep), tuple(evaluation_data.frame_ids[i] for i in keep),
                          evaluation_data.ids[torch.tensor(keep)])
    rows = result_rows(data, *evaluate(model, data.ids))
    for subset, by_offset in exact_match(rows).items():
        counts, n = REPORT_EXACT[subset]
        assert tuple(round(by_offset[offset] * n) for offset in (0, 50, 99)) == counts, subset
        assert round(100 * mean_over_offsets(by_offset), 2) == PAPER_NUMBERS[subset]
    stored = [row for row in read_rows(RESULTS / "exact_match_by_frame.csv") if row["subset"] in PAPER_NUMBERS]
    assert stored == [{key: str(value) for key, value in row.items()} for row in rows]


# -------------------------------------------------------------------------------- the tracked results of run_evaluate.py

def test_tracked_rows_equal_the_last_evaluation_of_the_research_run() -> None:
    """``results/evaluation/exact_match_by_frame.csv`` was computed here on a CPU from the checkpoint; the research
    run computed its rows on the GPU at the end of training. The files are byte-identical."""
    path = RESULTS / "exact_match_by_frame.csv"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == STEP_75000_SHA256
    assert len(read_rows(path)) == 2_778 == 3 * (86 + 2 * (24 + 396))    # offsets x (dev frames + two halves of the others)


def test_tracked_numbers_are_the_paper_s() -> None:
    rows = read_rows(RESULTS / "exact_match_by_frame.csv")
    scores = exact_match(rows)
    sentences = {subset: sum(int(row["n"]) for row in rows if row["subset"] == subset and row["offset"] == "0") for subset in scores}
    for subset, (counts, n) in REPORT_EXACT.items():
        assert sentences[subset] == n
        assert tuple(round(scores[subset][offset] * n) for offset in (0, 50, 99)) == counts
    assert {subset: round(100 * mean_over_offsets(scores[subset]), 2) for subset in PAPER_NUMBERS} == PAPER_NUMBERS
    assert mean_over_offsets(scores["dev"]) == 1.0
    assert all(mean_over_offsets(scores[f"rc_rc_rc_matrix_{where}_report"]) < 0.003 for where in ("subject", "object", "both"))


def test_tracked_table_is_the_table_of_the_tracked_rows() -> None:
    text = (RESULTS / "exact_match.md").read_text()
    assert text.startswith("# Exact match of `artifacts/checkpoints/gpt2-4l2h256d-s42/step075000`\n")
    assert text == exact_match_report(read_rows(RESULTS / "exact_match_by_frame.csv"),
                                      REPOSITORY / "artifacts" / "checkpoints" / "gpt2-4l2h256d-s42" / "step075000")
    assert "| `subj0_obj1_report` | (0,1) | 1002 | 92.42 | 97.50 | 97.31 | 95.74 |" in text
