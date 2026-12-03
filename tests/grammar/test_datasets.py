"""Tests of grammar/datasets.py: the generated files against the research code's, sizes, seeds, offsets, the stream."""

from __future__ import annotations

import csv
import hashlib
import random
from collections import Counter
from pathlib import Path

import pytest

from grammar import datasets as D
from grammar import lexicon
from grammar.constructions import PAPER_MIXTURE, SWEEP_MIXTURES, split_of
from grammar.frames import FRAMES, frame
from grammar.vocab import VOCAB, sequence

# Reference digests. They were computed once from the files the research code generated on 2026-11-08: the
# research repository keeps one dataset folder per training mixture under its grammar package (five folders, one
# for each mixture of `SWEEP_MIXTURES`, the paper's among them), each holding `frames.csv` and `filled/*.csv`.
# Nothing is read from there at test time.
#
# `filled/*.csv`: hashlib.sha256(path.read_bytes()) of the research file as it is.
# `frames.csv`: the research file has 18 columns. The digest is of that file with three columns dropped (its
# 4th, 6th and 7th: the research code's name of the mixture and two columns that restated the construction as
# labels of relative-clause chains) and six columns renamed in the header (FRAME_COLUMNS_IN_THE_RESEARCH_CODE
# below), written with csv.DictWriter defaults. Reading the research file with csv.DictReader and writing all 18
# columns back reproduces its bytes, so the projection changes nothing else.
PAPER_FILES_SHA256 = {
    "frames.csv": "84f04b128698396ef0a8d10df817e3051ae2ca57ccf507b64e96fe12938bb14c",
    "filled/dev.csv": "fdec18efcbbb198ad226f5c5dfb1a889fe7f443904f24738c15b8deaf4869a1e",
    "filled/intransitive_subj1_report.csv": "e9de93de2ef71eec654768ae816a27bdc803e8a429682a34a039e3e33aa59619",
    "filled/intransitive_subj1_select.csv": "df6ef6916fc555bde7776852d3f4f569841537d66f60a2cbd87b3db77618aaad",
    "filled/rc_rc_rc_matrix_both_report.csv": "1187a834fdea8d7518de882e49bc520b5004045aafef26cddecd9be88635c1d9",
    "filled/rc_rc_rc_matrix_both_select.csv": "9c01e51b9763ee39df983f5d398552362de06ceff1e7b117b279e10d218c8953",
    "filled/rc_rc_rc_matrix_object_report.csv": "d84eab0569c633ddc332e98f901ac160c2bd3b9f75f40cf8013596ac196f1f92",
    "filled/rc_rc_rc_matrix_object_select.csv": "5362bc3e81b78910927c889da39e465ec972ff11b09ff04b52b436ae2e2493d8",
    "filled/rc_rc_rc_matrix_subject_report.csv": "3f35ba4999642509c7280b94552688cfb8506c1f69029ac89a6ac73dfc15f368",
    "filled/rc_rc_rc_matrix_subject_select.csv": "f71e540e282301bcfb1a92b8539538ebf22e7a2c04fe28a18d4577bbc9afad93",
    "filled/subj0_obj1_report.csv": "9c66688fcb23c0ef5211614d00ffba2ea760e674cc33c2dc3c627e217098fd3d",
    "filled/subj0_obj1_select.csv": "e3cc365b06d4be4affcbd97077a71917f804d2b43cf05141e75951b4e91c4991",
    "filled/subj1_obj0_report.csv": "a8286e090b69d15a71245d726b69a7ddeb5b5c6e91c9557314f38511f2350cd0",
    "filled/subj1_obj0_select.csv": "d23226b29aa364bd2af36735f75e2e31ff260cff7b2f3a4a832cd0389011c11c",
    "filled/subj1_obj1_report.csv": "82cd3631acdfc0a76fecd412ea458222ea5f768a9e487458cc658703faf396c7",
    "filled/subj1_obj1_select.csv": "3c6cccf2bedac32d5c79d16f8814325fef6a45746ed5b54a2dc41aa69c2e3d67",
    "filled/subj2_obj0_report.csv": "c35fcea91e33f0d6e8ad3adcdc519b6f6c69ff2007f48969a70cfbaf11a032f7",
    "filled/subj2_obj0_select.csv": "66257168b2bc2adddc4638ed469302fd9316bc65966460584bf9a90d8b5c83b9",
    "filled/train_sample.csv": "375d4b8122c600f35cb57c92018f732f9735379c4707f8b75b6627aae37fa762",
}
# Per mixture of the sweep, from the same five folders: the number of files in `filled/`; sha256 of
# "\n".join(f"{relative path} {sha256 of the file's bytes}") over those files sorted by relative path
# ("filled/dev.csv" ...); and the digest of `frames.csv` projected as described above.
SWEEP_FILES_SHA256 = {
    "00_22": (24, "ffab306ee2ccd3ca92484aaabbc21aa0cab02aea881bdfe332801a2acaf22357",
              "d1ee3d592c58f677ffd97e6cce3ad0e2696e9cf9387455cc35f2e0b1ec59b763"),
    "00_11_22": (22, "a73e632685bea19014d040e54908a42302ae7befd17668a93ee6c139e6f3d955",
                 "cccebf4be33d35578b79276fe4f08863be7defd9b2ecdd28ef9069763a2cc647"),
    "00_02_12_22": (20, "a4e9c396d7e1d9490eaefdd188395f3235a71d4b2bef8a0bc43f6e0a3b226963",
                    "9ae0d404b87991dc040df1e691406ec104b77a6ffe151d1f87bfe1c94b742049"),
    "00_02_12_21_22": (18, "381dd3a14c694c4393492ec9cdca9a7391869e4920fda097a7927bc0f65ef1ad",
                       "84f04b128698396ef0a8d10df817e3051ae2ca57ccf507b64e96fe12938bb14c"),
    "00_02_12_20_21_22": (16, "a9df2fd29752735dba6b5ab554e731f4bb3f8f765f5ff4791b65432f5bd874b2",
                          "e4c0529b620ee7b4348fbce9f52a374c0bb7cad79d2dc7224418f26f4d7bd975"),
}
# Column of this repository's frames.csv -> the header the same column has in the research code's frames.csv.
FRAME_COLUMNS_IN_THE_RESEARCH_CODE = {
    "frame_id": "frame_id", "split": "split", "construction": "cell", "bucket": "buckets",
    "root_vclass": "root_vclass", "depth": "depth", "n_clauses": "n_clauses", "n_rc_sgap": "n_rc_sgap",
    "n_rc_ogap": "n_rc_ogap", "n_tokens": "n_tokens", "longest_sequence": "longest_pair",
    "head_final_twins": "same_zapanese_as", "clause_path": "clause_path", "head_initial": "english",
    "head_final": "zapanese",
}


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def dataset_digests(folder: Path) -> tuple[int, str, str]:
    """Number of files in ``filled/``, their combined digest, and the digest of ``frames.csv`` (see SWEEP_FILES_SHA256)."""
    assert sorted(p.name for p in folder.iterdir()) == ["filled", "frames.csv"]
    files = sorted(p.relative_to(folder).as_posix() for p in (folder / "filled").iterdir())
    lines = [f"{name} {hashlib.sha256((folder / name).read_bytes()).hexdigest()}" for name in files]
    frames = hashlib.sha256((folder / "frames.csv").read_bytes()).hexdigest()
    return len(files), hashlib.sha256("\n".join(lines).encode()).hexdigest(), frames


# ----------------------------------------------------------------------------- constants

def test_constants() -> None:
    assert D.SEED == 0
    assert D.EVAL_OFFSETS == (0, 50, 99)                    # Sec 3.2: "evaluate at the offsets 0, 50, and 99"
    assert (D.MIN_PER_FRAME, D.MIN_PER_SPLIT, D.MAX_REJECTIONS, D.TRAIN_SAMPLE_SIZE) == (20, 2_000, 100, 25_600)
    assert D.FILLED_COLUMNS == ("frame_id", "frame_split", "subset", "source", "target", "length")
    assert D.TRAIN_SAMPLE_COLUMNS == D.FILLED_COLUMNS + ("bucket", "offset")
    assert D.FRAME_COLUMNS == (
        "frame_id", "split", "construction", "bucket", "root_vclass", "depth", "n_clauses", "n_rc_sgap", "n_rc_ogap",
        "n_tokens", "longest_sequence", "head_final_twins", "clause_path", "head_initial", "head_final")
    assert D.FRAME_COLUMNS == tuple(FRAME_COLUMNS_IN_THE_RESEARCH_CODE)


def test_position_table_and_training_offsets() -> None:
    """189 = longest sequence (90) + largest evaluation offset (99); training offsets 0..123 = 189 - 66."""
    assert D.MAX_SEQUENCE_LENGTH == 90 == max(f.longest_sequence for f in FRAMES)
    assert D.N_POSITIONS == 189 == D.MAX_SEQUENCE_LENGTH + max(D.EVAL_OFFSETS)
    assert D.train_max_offset() == 123
    assert {name: D.train_max_offset(mixture) for name, mixture in SWEEP_MIXTURES.items()} == dict.fromkeys(SWEEP_MIXTURES, 123)


# ----------------------------------------------------------------------------- files against the research code

def test_paper_dataset_files_equal_the_research_code(paper_dataset: Path, sha256_file) -> None:
    written = sorted(p.relative_to(paper_dataset).as_posix() for p in paper_dataset.rglob("*") if p.is_file())
    assert written == sorted(PAPER_FILES_SHA256)
    assert {name: sha256_file(paper_dataset / name) for name in written} == PAPER_FILES_SHA256
    assert dataset_digests(paper_dataset) == SWEEP_FILES_SHA256["00_02_12_21_22"]


@pytest.mark.slow
@pytest.mark.parametrize("name", ["00_22", "00_11_22", "00_02_12_22", "00_02_12_20_21_22"])
def test_sweep_dataset_files_equal_the_research_code(name: str, tmp_path: Path) -> None:
    D.write_dataset(tmp_path, SWEEP_MIXTURES[name])
    assert dataset_digests(tmp_path) == SWEEP_FILES_SHA256[name]


def test_files_are_the_in_memory_data(paper_dataset: Path) -> None:
    assert read_rows(paper_dataset / "frames.csv") == D.frame_rows()
    for subset, examples in D.evaluation_sets().items():
        assert read_rows(paper_dataset / "filled" / f"{subset}.csv") == D.evaluation_rows(examples)
    assert read_rows(paper_dataset / "filled" / "train_sample.csv") == D.train_sample_rows()


# ----------------------------------------------------------------------------- evaluation sets

def test_evaluation_set_sizes() -> None:
    sets = D.evaluation_sets()
    sizes = {
        "dev": 2_064,
        "subj1_obj1_select": 1_008, "subj1_obj1_report": 1_008,
        "subj0_obj1_select": 1_002, "subj0_obj1_report": 1_002,
        "subj1_obj0_select": 1_002, "subj1_obj0_report": 1_002,
        "subj2_obj0_select": 1_002, "subj2_obj0_report": 1_002,
        "intransitive_subj1_select": 1_002, "intransitive_subj1_report": 1_002,
        "rc_rc_rc_matrix_subject_select": 1_320, "rc_rc_rc_matrix_subject_report": 1_320,
        "rc_rc_rc_matrix_object_select": 1_200, "rc_rc_rc_matrix_object_report": 1_200,
        "rc_rc_rc_matrix_both_select": 1_440, "rc_rc_rc_matrix_both_report": 1_440,
    }
    assert {name: len(rows) for name, rows in sets.items()} == sizes
    assert tuple(sets) == tuple(sizes) and len(sets) == 17      # the order of evaluation
    assert sum(len(rows) for rows in sets.values()) == 20_016
    held_out = [name for name in sets if name.startswith(("subj", "intransitive"))]
    assert sum(len(sets[name]) for name in held_out) == 10_032


def test_fillings_per_frame() -> None:
    assert [D.fillings_per_frame(n) for n in (86, 9, 3, 6, 132, 120, 144)] == [24, 224, 668, 334, 20, 20, 20]
    assert D.fillings_per_frame(7) == 286                   # ceil(2000 / 7) = 286, already even
    assert D.fillings_per_frame(15) == 134                  # ceil(2000 / 15) = 134
    assert D.fillings_per_frame(23) == 88                   # ceil(2000 / 23) = 87, rounded up to even


def test_select_and_report_halves() -> None:
    sets = D.evaluation_split("subj1_obj0")
    for frame_id in ("F006", "F007", "F008"):
        select = [e for e in sets["subj1_obj0_select"] if e.frame_id == frame_id]
        report = [e for e in sets["subj1_obj0_report"] if e.frame_id == frame_id]
        assert len(select) == len(report) == 334
        drawn = D.fill(frame(frame_id).clause, 668, random.Random(f"0:{frame_id}"))
        assert [(e.head_initial, e.head_final) for e in select + report] == drawn
        assert len({e.head_initial for e in select + report}) == 668           # no sentence in both halves
        assert all(sorted(e.head_initial) == sorted(e.head_final) for e in select + report)
    assert {e.split for rows in sets.values() for e in rows} == {"subj1_obj0"}


def test_evaluation_sentences_do_not_depend_on_the_mixture() -> None:
    """The per-frame seed makes a held-out construction's sentences identical across mixtures that hold it out
    with the same number of frames."""
    assert D.evaluation_split("subj1_obj0", SWEEP_MIXTURES["00_22"]) == D.evaluation_split("subj1_obj0", PAPER_MIXTURE)


def test_fill_rejects_duplicates(monkeypatch: pytest.MonkeyPatch) -> None:
    pairs = D.fill(frame("F001").clause, 400, random.Random(0))
    assert len(pairs) == len({head_initial for head_initial, _ in pairs}) == 400
    monkeypatch.setattr(D, "MAX_REJECTIONS", 3)
    with pytest.raises(RuntimeError):
        D.fill(frame("F001").clause, 10**6, random.Random(0))


def test_examples_hold_words_not_strings() -> None:
    """Like ``SentencePair``, the examples hold tuples of words, ready for ``vocab.sequence``."""
    example = D.evaluation_split("train")["dev"][0]
    assert (example.head_initial, example.head_final) == (
        ("the", "young", "yak", "sleeps", "gently"), ("the", "young", "yak", "gently", "sleeps"))
    tokens = sequence(example.head_initial, example.head_final)
    assert VOCAB.decode(VOCAB.encode(tokens)) == ["<bos>", "the", "young", "yak", "sleeps", "gently", "<sep>",
                                                  "the", "young", "yak", "gently", "sleeps"]
    drawn = D.sample_training(1, random.Random(0))[0]
    assert isinstance(drawn.head_initial, tuple) and isinstance(drawn.head_final, tuple)


# ----------------------------------------------------------------------------- training stream

def test_training_stream_is_reproducible_from_the_seed() -> None:
    assert D.sample_training(50, random.Random("0:7")) == D.sample_training(50, random.Random("0:7"))
    first = D.sample_training(2, random.Random("0:train_sample"))
    assert [(e.frame_id, e.bucket, e.offset) for e in first] == [("F077", "subj2_obj1", 111), ("F064", "subj2_obj1", 50)]
    assert " ".join(first[1].head_initial) == ("the yak who sees warmly the lions who laugh daily visits these zebras "
                                               "which every angry horse watches")
    assert " ".join(first[1].head_final) == ("the the daily laugh who lions warmly sees who yak these every angry horse "
                                             "watches which zebras visits")


def test_training_stream_statistics() -> None:
    """Counts over the 25,600 examples of the stream sample (`train_sample.csv` of the research code)."""
    examples = D.sample_training(D.TRAIN_SAMPLE_SIZE, random.Random("0:train_sample"))
    assert Counter(e.bucket for e in examples) == {
        "subj2_obj1": 4648, "subj2_obj2": 4605, "subj0_obj2": 4599, "subj0_obj0": 4591, "subj1_obj2": 4584,
        "intransitive": 2573}
    assert (min(e.offset for e in examples), max(e.offset for e in examples)) == (0, 123)
    lengths = [len(e.head_initial) for e in examples]
    assert (min(lengths), max(lengths)) == (2, 31)
    assert all(frame(e.frame_id).trained for e in examples)

    words = Counter(word for e in examples for word in e.head_initial)
    plural_nouns = {plural for _, plural in lexicon.NOUNS}
    nouns = sum(words[form] for pair in lexicon.NOUNS for form in pair)
    verbs = sum(words[form] for pairs in lexicon.VERBS.values() for pair in pairs for form in pair)
    determiners = sum(words[w] for w in {w for ws in lexicon.DETERMINERS.values() for w in ws})
    assert (nouns, verbs) == (96_709, 85_318)
    # Table 3 caption: determiner 0.75, adjective 0.5, adverb 0.5, plural 0.5, who 0.5
    assert determiners / nouns == pytest.approx(0.7505, abs=5e-5)
    assert sum(words[w] for w in lexicon.ADJECTIVES) / nouns == pytest.approx(0.4979, abs=5e-5)
    assert sum(words[w] for w in lexicon.ADVERBS) / verbs == pytest.approx(0.5039, abs=5e-5)
    assert sum(words[w] for w in plural_nouns) / nouns == pytest.approx(0.4984, abs=5e-5)
    assert words["who"] / (words["who"] + words["which"]) == pytest.approx(0.4968, abs=5e-5)


def test_training_stream_of_another_mixture() -> None:
    examples = D.sample_training(500, random.Random(0), SWEEP_MIXTURES["00_22"])
    assert {e.bucket for e in examples} == {"subj0_obj0", "subj2_obj2", "intransitive"}
    assert all(split_of(frame(e.frame_id).clause, SWEEP_MIXTURES["00_22"]) == "train" for e in examples)


# ----------------------------------------------------------------------------- frames.csv

def test_frame_rows() -> None:
    rows = {row["frame_id"]: row for row in D.frame_rows()}
    assert len(rows) == 506 and all(tuple(row) == D.FRAME_COLUMNS for row in rows.values())
    assert rows["F002"] == {
        "frame_id": "F002", "split": "train", "construction": "(0,0)", "bucket": "subj0_obj0", "root_vclass": "V_dp",
        "depth": "0", "n_clauses": "1", "n_rc_sgap": "0", "n_rc_ogap": "0", "n_tokens": "5", "longest_sequence": "18",
        "head_final_twins": "", "clause_path": "S:V_dp", "head_initial": "the aardvark admires the bird",
        "head_final": "the aardvark the bird admires"}
    assert rows["F033"]["construction"] == "intransitive (2)" and rows["F033"]["bucket"] == "intransitive"
    assert rows["F033"]["head_final_twins"] == "F031, F032, F034"
    assert (rows["F033"]["n_clauses"], rows["F033"]["n_rc_sgap"], rows["F033"]["n_rc_ogap"]) == ("3", "1", "1")
    assert rows["F493"]["construction"] == "depth 3: rc_rc_rc_matrix_subject" and rows["F493"]["bucket"] == ""


def test_frame_rows_of_another_mixture_differ_in_split_and_bucket_only() -> None:
    paper, other = D.frame_rows(), D.frame_rows(SWEEP_MIXTURES["00_22"])
    differing = {column for a, b in zip(paper, other, strict=True) for column in D.FRAME_COLUMNS if a[column] != b[column]}
    assert differing == {"split", "bucket"}
    by_id = {row["frame_id"]: row for row in other}
    assert (by_id["F045"]["split"], by_id["F045"]["bucket"]) == ("subj0_obj2", "")      # (0,2) is trained in the paper's mixture only
    assert (by_id["F101"]["split"], by_id["F101"]["bucket"]) == ("train", "subj2_obj2")
