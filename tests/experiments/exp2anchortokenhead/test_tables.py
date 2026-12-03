"""Tests of the result files of Experiment 2: CSV rows, Markdown tables, the example of Fig 8."""

from __future__ import annotations

import csv

import numpy as np
import pytest

from experiments.exp2anchortokenhead import tables
from experiments.exp2anchortokenhead.anchor_attention import ClassAttention
from experiments.exp2anchortokenhead.config import FIG7A, FIG7C, SWAP_CONDITIONS
from experiments.exp2anchortokenhead.replacement import FrameCount
from experiments.exp2anchortokenhead.stimuli import sample_alternating
from experiments.exp2anchortokenhead.swap import SwapOutput, traded_target
from experiments.exp2anchortokenhead.tables import (
    ANCHOR_ATTENTION_FIELDS, REPLACEMENT_FIELDS, SPLIT_NAMES, SWAP_FIELDS, TRADED_PARTS, anchor_attention_markdown,
    anchor_attention_rows, attention_table, fig7_markdown, fig8_markdown, replacement_markdown, replacement_rows, swap_markdown,
    swap_rows, write_csv,
)

COUNTS = [FrameCount("F002", "(0,0)", True, 64, 64, 64), FrameCount("F001", "intransitive (0)", True, 64, 64, 64),
          FrameCount("F006", "(1,0)", False, 64, 64, 60), FrameCount("F007", "(1,0)", False, 64, 62, 31),
          FrameCount("F045", "(0,2)", True, 64, 64, 0)]


def outputs(n: int = 4, offsets: tuple[int, ...] = (0, 1)) -> list[SwapOutput]:
    """Hand-made outputs of F031, bare: under ``swap`` the traded target except for sentence 0 at offset 0; the controls unchanged."""
    sentences = sample_alternating("F031", n)
    target = traded_target(sentences, (3, 4), (6, 7))
    original = sentences.ids[:, 10:].numpy()
    made = []
    for offset in offsets:
        swapped = target.copy()
        if offset == 0:
            swapped[0, 3] = original[0, 3]  # the noun after the inner relativizer stays: "snake ... who snake ..."
        made += [SwapOutput("F031", "bare", offset, "swap", 128, sentences, target, swapped),
                 SwapOutput("F031", "bare", offset, "same class", 128, sentences, target, original),
                 SwapOutput("F031", "bare", offset, "random", 128, sentences, target, original)]
    return made


def test_constants():
    assert REPLACEMENT_FIELDS == ("frame_id", "construction", "split", "n_drawn", "n_recipients", "n_correct")
    assert TRADED_PARTS == ("noun", "verb", "determiner", "adjective", "adverb")
    assert SWAP_FIELDS[:12] == ("frame_id", "construction", "split", "anchor_a", "anchor_b", "skeleton", "offset", "condition",
                                "n_drawn", "n", "complete_trades", "unchanged")
    assert SWAP_FIELDS[12:18] == ("noun_traded", "noun_kept", "noun_slots", "verb_traded", "verb_kept", "verb_slots")
    assert len(SWAP_FIELDS) == 12 + 3 * 5
    assert dict(SPLIT_NAMES) == {True: "trained", False: "held out"}


def test_page_texts_name_their_runner():
    for text, runner in ((tables.FIG7_TEXT, "run_fig7_attention.py"), (tables.ANCHOR_ATTENTION_TEXT[0], "run_anchor_attention.py"),
                         (tables.ONE_MEAN_TEXT[0], "run_mean_replacement.py"), (tables.CLASS_MEAN_TEXT[0], "run_class_mean_replacement.py"),
                         (tables.SWAP_TEXT[0], "run_swap.py")):
        assert text.startswith("Written by `") and runner in text
    assert "necessity" in tables.ONE_MEAN_TITLE and "shared across constructions" in tables.CLASS_MEAN_TITLE
    assert "110 frames" in tables.ANCHOR_ATTENTION_TITLE


def test_rate_keeps_one_lost_sentence_visible():
    assert tables._rate(5503, 5504) == "5503 / 5504 (0.9998)" and tables._rate(7039, 7040) == "7039 / 7040 (0.9999)"
    assert tables._rate(1536, 1536) == "1536 / 1536 (1.0000)" and tables._rate(1, 7040) == "1 / 7040 (0.0001)"


def test_attention_table_and_fig7_page():
    attention = np.tril(np.full((6, 6), 0.125))
    attention[3, 3] = 0.995
    lines = attention_table(attention, ("<bos>", "the", "dog", "chases", "this", "cat"))
    assert lines[:2] == ["| Query | `<bos>` | `the` | `dog` | `chases` | `this` | `cat` |", "|---|---|---|---|---|---|---|"]
    assert lines[2] == "| `the` | 0.12 | 0.12 |  |  |  |  |" and lines[4] == "| `chases` | 0.12 | 0.12 | 0.12 | 0.99 |  |  |"
    assert len(lines) == 2 + 5  # <bos> is no query
    page = fig7_markdown([(FIG7A, attention), (FIG7C, np.tril(np.full((11, 11), 0.5)))])
    assert page.startswith("# Fig 7: attention of the Anchor Token Head (layer 1, head 0)\n\nWritten by `uv run python experiments/")
    assert "## fig7a_dog_this_cat: frame F002, construction (0,0), in the training mixture" in page
    assert "## fig7c_dog_birds_cat: frame F038, construction (2,0), held out from training" in page
    assert "Head-initial: `the dog which birds who fly see chases this cat`. Head-final: `the fly who birds see which dog this cat chases`." in page
    assert "\n".join(lines) in page and page.endswith("|\n")


MEASURED = [ClassAttention("F002", "<bos>", 32, 32, (0.9, 0.0, None, None, None, None)),
            ClassAttention("F002", "matrix verb", 64, 64, (0.0, 0.95, None, None, None, None)),
            ClassAttention("F047", "matrix object relativizer 2", 96, 90, (0.0, 0.0, None, None, 0.25, 0.75)),
            ClassAttention("F049", "matrix object relativizer 2", 96, 0, (0.0, 0.01, None, None, 0.9, 0.09))]


def test_anchor_attention_rows():
    rows = anchor_attention_rows(MEASURED)
    assert all(tuple(row) == ANCHOR_ATTENTION_FIELDS for row in rows)
    assert ANCHOR_ATTENTION_FIELDS[-6:] == ("to_bos", "to_matrix_verb", "to_subject_relativizer_1", "to_subject_relativizer_2",
                                            "to_object_relativizer_1", "to_object_relativizer_2")
    last = rows[-1]
    assert (last["frame_id"], last["construction"], last["split"], last["frame"]) == ("F049", "(0,2)", "trained", "N V N [N [_ V N] V _]")
    assert (last["anchor_class"], last["n_positions"], last["n_most_attended"]) == ("matrix object relativizer 2", 96, 0)
    assert [last[name] for name in ANCHOR_ATTENTION_FIELDS[-6:]] == ["0.0000", "0.0100", "", "", "0.9000", "0.0900"]


def test_anchor_attention_markdown():
    lines = anchor_attention_markdown("A title", ["Text."], MEASURED).splitlines()
    assert lines[:3] == ["# A title", "", "Text."]
    assert "| `<bos>` | 1 | 32 | 0.900 | 0.900, 0.900 | 32 / 32 (1.0000) | 1 | 0 | 0 |" in lines
    # two frames have the class: one follows the rule at some positions, one at none; the mean is over the 192 positions
    assert "| matrix object relativizer 2 | 2 | 192 | 0.420 | 0.090, 0.750 | 90 / 192 (0.4688) | 0 | 1 | 1 |" in lines
    assert "| all | 3 | 288 | 0.591 | 0.090, 0.950 | 186 / 288 (0.6458) |  |  |  |" in lines
    listed = [line for line in lines if line.startswith("| F0")]
    assert listed == [
        "| F047 | (0,2) | trained | N V N [_ V N [_ V N]] | matrix object relativizer 2 | 90 / 96 | 0.750 | matrix object relativizer 2 | 0.750 |",
        "| F049 | (0,2) | trained | N V N [N [_ V N] V _] | matrix object relativizer 2 | 0 / 96 | 0.090 | matrix object relativizer 1 | 0.900 |"]
    assert [line for line in lines if line.startswith("## ")] == [
        "## By anchor class", "## Frames and classes with a position whose most-attended token is not the anchor token"]


def test_write_csv_round_trip(tmp_path):
    rows = replacement_rows(COUNTS)
    path = write_csv(tmp_path / "deep" / "counts.csv", REPLACEMENT_FIELDS, rows)
    with path.open(newline="") as handle:
        read = list(csv.DictReader(handle))
    assert [r["frame_id"] for r in read] == ["F002", "F001", "F006", "F007", "F045"]
    assert read[2] == {"frame_id": "F006", "construction": "(1,0)", "split": "held out", "n_drawn": "64", "n_recipients": "64",
                       "n_correct": "60"}
    assert path.read_text().splitlines()[0] == ",".join(REPLACEMENT_FIELDS)


def test_replacement_markdown_totals_and_construction_order():
    page = replacement_markdown("A title", ["First line.", "Second line."], COUNTS)
    lines = page.splitlines()
    assert lines[:4] == ["# A title", "", "First line.", "Second line."]
    assert "| trained | 3 | 192 | 192 | 128 / 192 (0.6667) |" in lines
    assert "| held out | 2 | 128 | 126 | 91 / 126 (0.7222) |" in lines   # the rate is over the recipients, not the drawn sentences
    assert "| all | 5 | 320 | 318 | 219 / 318 (0.6887) |" in lines
    constructions = [line.split("|")[1].strip() for line in lines[lines.index("| Construction | Split | Frames | Recipients | Exact match under the replacement |") + 2:] if line]
    assert constructions == ["(0,0)", "(0,2)", "(1,0)", "intransitive (0)"]   # transitive constructions first, then intransitive
    assert "| (1,0) | held out | 2 | 126 | 91 / 126 (0.7222) |" in lines
    assert "| (0,2) | trained | 1 | 64 | 0 / 64 (0.0000) |" in lines
    assert page.endswith("\n")


def test_swap_rows():
    rows = swap_rows(outputs())
    assert len(rows) == 6 and all(tuple(row) == SWAP_FIELDS for row in rows)
    first = rows[0]
    assert (first["frame_id"], first["construction"], first["split"], first["skeleton"], first["offset"], first["condition"]) == \
        ("F031", "intransitive (2)", "trained", "bare", 0, "swap")
    assert (first["anchor_a"], first["anchor_b"]) == ("matrix subject relativizer 1", "matrix subject relativizer 2")
    assert (first["n_drawn"], first["n"], first["complete_trades"], first["unchanged"]) == (128, 4, 3, 0)
    assert (first["noun_traded"], first["noun_kept"], first["noun_slots"]) == (7, 1, 8)
    assert (first["verb_traded"], first["verb_kept"], first["verb_slots"]) == (8, 0, 8)
    assert all(first[f"{part}_{count}"] == 0 for part in ("determiner", "adjective", "adverb") for count in ("traded", "kept", "slots"))
    assert [(r["offset"], r["condition"], r["complete_trades"], r["unchanged"]) for r in rows[1:]] == [
        (0, "same class", 0, 4), (0, "random", 0, 4), (1, "swap", 4, 0), (1, "same class", 0, 4), (1, "random", 0, 4)]


def test_swap_markdown():
    page = swap_markdown(["Text."], swap_rows(outputs()))
    lines = page.splitlines()
    assert lines[0].startswith("# Swapping the values of two relativizers") and lines[2] == "Text."
    assert "| Frame | Construction | Split | Swapped anchor tokens | Skeleton | Sentences | Offset 0 | Offset 1 |" in lines
    assert "| F031 | intransitive (2) | trained | matrix subject relativizer 1, matrix subject relativizer 2 | bare | 4 of 128 | 3 | 4 |" in lines
    assert "| Frame | Skeleton | Nouns | Verbs | Determiners | Adjectives | Adverbs |" in lines
    assert "| F031 | bare | 15 / 16 | 16 / 16 |  |  |  |" in lines          # summed over the two offsets
    assert "| F031 | 8 / 8 | 0 | 8 / 8 | 0 |" in lines                      # controls: unchanged over both offsets, complete trades
    assert "| Condition | Cells | Sentences | Unchanged | Complete trades |" in lines
    assert ["| swap | 2 | 8 | 0 | 7 |", "| same class | 2 | 8 | 8 | 0 |", "| random | 2 | 8 | 8 | 0 |"] == lines[-3:]
    assert [line for line in lines if line.startswith("## ")] == ["## Complete trades under the swap",
                                                                    "## Words traded under the swap, by part of speech", "## Controls"]


def test_fig8_markdown():
    page = fig8_markdown(outputs())
    lines = page.splitlines()
    assert lines[0] == "# The example of Fig 8"
    assert "`which` (position 2) and `who` (position 5)" in lines[2]
    assert "| Head-initial input | cat which drags snake who observes fox vanishes |  |" in lines
    assert "| Original translation | fox observes who snake drags which cat vanishes |  |" in lines
    assert "| Traded target | snake drags who fox observes which cat vanishes |  |" in lines
    assert "| Output under the swap, position offset 0 | snake drags who snake observes which cat vanishes | no |" in lines
    assert "| Output under the swap, position offset 1 | snake drags who fox observes which cat vanishes | yes |" in lines
    assert sum("Output under the swap" in line for line in lines) == 2  # the controls are not listed


def test_fig8_markdown_needs_the_sentence():
    made = outputs()
    without = [SwapOutput(o.frame_id, o.skeleton, o.offset, o.condition, o.n_drawn, o.sentences.keep(np.arange(4) > 0), o.target[1:],
                          o.decoded[1:]) for o in made]
    with pytest.raises(ValueError, match="Fig 8"):
        fig8_markdown(without)
    with pytest.raises(ValueError, match="Fig 8"):
        fig8_markdown([o for o in made if o.condition != SWAP_CONDITIONS[0]])
