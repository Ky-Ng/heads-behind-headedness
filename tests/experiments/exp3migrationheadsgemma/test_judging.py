"""Judge batches and stored verdicts of Table 5 (``judging``, ``run_judge_batches.py``)."""

from __future__ import annotations

import pytest

from experiments.exp3migrationheadsgemma import run_judge_batches
from experiments.exp3migrationheadsgemma.config import BATCH_FIELDS, CONSTRUCTIONS, JUDGE, KINDS, SEED, TABLE5, TRANSLATION_FIELDS, VERDICT_FIELDS
from experiments.exp3migrationheadsgemma.constructions import FrameSentence, build_frame, construction_sentences
from experiments.exp3migrationheadsgemma.judging import (
    Verdict, batch_rows, batches_not_judged, expected_structure, load_verdicts, parse_verdict, read_verdicts, settle, write_batches,
)
from experiments.exp3migrationheadsgemma.stimuli import LANGUAGES
from experiments.exp3migrationheadsgemma.translation import read_rows, source_rows, translations_path, write_rows


@pytest.fixture(scope="module")
def stored_rows() -> list[dict[str, str]]:
    """The 900 stored translation rows, Japanese first."""
    return [row for key in LANGUAGES for row in read_rows(translations_path(TABLE5, key))]


def test_expected_structure_brackets_each_clause_before_its_head_noun():
    one = FrameSentence(build_frame(("object_gap",), ()), ("horse", "monkey", "bee"), ("grabs", "observes"))
    assert expected_structure(one) == "[monkey-SUBJ grabs] horse-SUBJ bee-OBJ observes"
    both = FrameSentence(build_frame(("subject_gap",), ("object_gap", "subject_gap")),
                         ("dog", "cat", "bird", "cow", "crab"), ("sees", "bites", "lifts", "drags"))
    assert both.english == "the dog that sees the cat bites the bird that the cow that lifts the crab drags"
    assert expected_structure(both) == "[cat-OBJ sees] dog-SUBJ [[crab-OBJ lifts] cow-SUBJ drags] bird-OBJ bites"
    for language in LANGUAGES.values():
        for construction in CONSTRUCTIONS:
            for sentence in construction_sentences(language, construction, 16, SEED):
                expected = expected_structure(sentence)
                words = expected.replace("[", "").replace("]", "").replace("-SUBJ", "").replace("-OBJ", "").split()
                assert words == [sentence.word(slot) for slot in sentence.frame.slots]  # the head-final order
                assert expected.count("[") == expected.count("]") == sum(construction)
                assert expected.count("-SUBJ") + expected.count("-OBJ") == 2 + sum(construction)


def test_batches_reproduce_the_stored_batch_files_byte_for_byte(tmp_path, stored_rows):
    batches = batch_rows(stored_rows, SEED)
    assert [len(batch) for batch in batches] == [75] * 12
    paths = write_batches(tmp_path, batches)
    stored = sorted(JUDGE.glob("batch_*.csv"))
    assert [path.name for path in paths] == [path.name for path in stored] == [f"batch_{k:02d}.csv" for k in range(12)]
    for new, old in zip(paths, stored):
        assert new.read_bytes() == old.read_bytes(), old.name


def test_batches_are_blind_to_the_construction_and_mix_the_languages(stored_rows):
    batches = batch_rows(stored_rows, SEED)
    judged = [row for batch in batches for row in batch]
    assert sorted(row["id"] for row in judged) == sorted(row["id"] for row in stored_rows)
    assert all(tuple(row) == BATCH_FIELDS for row in judged)
    assert not {"subject_degree", "object_degree", "frame"} & set(BATCH_FIELDS)
    assert {row["target_language"] for row in batches[0]} == {"Japanese", "Korean"}
    first = batches[0][0]
    assert (first["id"], first["english"], first["expected"]) == (
        "japanese-20-016", "the monkey that chases the hawk that observes the bear kicks the pig",
        "[[bear-OBJ observes] hawk-OBJ chases] monkey-SUBJ pig-OBJ kicks")


def test_verdict_scores():
    assert Verdict("same", True).scores == (True, True) and Verdict("same", False).scores == (True, False)
    for kind in KINDS[1:]:
        assert Verdict(kind, True).scores == (False, False)  # Correct Translation needs Same Syntax
    assert parse_verdict({"id": "x", "kind": "same", "words_correct": "1", "reason": ""}) == Verdict("same", True)
    with pytest.raises(AssertionError):
        parse_verdict({"id": "x", "kind": "coordination", "words_correct": "1", "reason": ""})
    with pytest.raises(AssertionError):
        parse_verdict({"id": "x", "kind": "same", "words_correct": "yes", "reason": ""})
    with pytest.raises(AssertionError):
        parse_verdict({"id": "x", "kind": "same", "words_correct": "1"})  # not the columns of a verdict file
    with pytest.raises(AssertionError):
        parse_verdict({"id": "x", "translation": "犬", "kind": "same", "words_correct": "1", "reason": ""})


def test_batches_not_judged_names_changed_missing_and_extra_batches(tmp_path):
    """The stored verdicts apply only to the twelve batch files they were written for, byte for byte."""
    assert batches_not_judged(JUDGE) == []
    for path in JUDGE.glob("batch_*.csv"):
        (tmp_path / path.name).write_bytes(path.read_bytes())
    assert batches_not_judged(tmp_path) == []
    rows = read_rows(tmp_path / "batch_04.csv")
    rows[10]["translation"] += "。"
    write_rows(tmp_path / "batch_04.csv", BATCH_FIELDS, rows)
    (tmp_path / "batch_09.csv").unlink()
    (tmp_path / "batch_12.csv").write_bytes((tmp_path / "batch_00.csv").read_bytes())
    assert batches_not_judged(tmp_path) == ["batch_04.csv", "batch_09.csv", "batch_12.csv"]
    assert len(batches_not_judged(tmp_path / "no_such_folder")) == 12


def test_judge_instructions_name_every_kind():
    text = (JUDGE / "judge_instructions.md").read_text()
    assert all(f"`{kind}`" in text for kind in KINDS) and "id,kind,words_correct,reason" in text


def test_stored_verdicts(stored_rows):
    """Two judges read all 900 translations; 14 rows are adjudicated, 11 of them because the judges' scores differ."""
    ids = [row["id"] for row in stored_rows]
    by_judge, adjudicated = read_verdicts(JUDGE, ids)
    assert sorted(by_judge) == ["a", "b"] and all(sorted(verdicts) == sorted(ids) for verdicts in by_judge.values())
    assert len(sorted(JUDGE.glob("verdicts_a_batch_*.csv"))) == len(sorted(JUDGE.glob("verdicts_b_batch_*.csv"))) == 12
    disagree = [i for i in ids if by_judge["a"][i].scores != by_judge["b"][i].scores]
    assert len(disagree) == 11 and set(disagree) <= set(adjudicated) and len(adjudicated) == 14
    assert sorted(set(adjudicated) - set(disagree)) == ["japanese-01-033", "japanese-10-020", "korean-01-013"]
    assert sum(by_judge["a"][i].kind == by_judge["b"][i].kind for i in ids) == 791
    assert all(row["reason"] for row in read_rows(JUDGE / "verdicts_adjudicated.csv"))
    for judge in ("a", "b"):  # each verdict file answers its batch, row for row
        for k in range(12):
            batch, verdicts = read_rows(JUDGE / f"batch_{k:02d}.csv"), read_rows(JUDGE / f"verdicts_{judge}_batch_{k:02d}.csv")
            assert [row["id"] for row in batch] == [row["id"] for row in verdicts] and tuple(verdicts[0]) == VERDICT_FIELDS
    final, _ = load_verdicts(JUDGE, ids)
    assert final["japanese-00-018"] == Verdict("same", False)  # 追いかける (chase) is not accepted for "follows"
    assert final["japanese-01-033"] == Verdict("same", True)   # 追う is
    totals = {key: (sum(final[i].same_syntax for i in ids if i.startswith(key)), sum(final[i].correct for i in ids if i.startswith(key)))
              for key in LANGUAGES}
    assert totals == {"japanese": (152, 106), "korean": (165, 91)}


def test_settle_needs_agreement_or_an_adjudicated_verdict():
    a = {"x": Verdict("same", True), "y": Verdict("same", True), "z": Verdict("passive", False)}
    b = {"x": Verdict("same", True), "y": Verdict("same", False), "z": Verdict("other", False)}
    with pytest.raises(AssertionError, match="y: the judges disagree"):
        settle(["x", "y", "z"], {"a": a, "b": b}, {})
    final = settle(["x", "y", "z"], {"a": a, "b": b}, {"y": Verdict("same", False)})
    assert final == {"x": Verdict("same", True), "y": Verdict("same", False), "z": Verdict("passive", False)}  # z: judge a's kind
    # an adjudicated verdict also overrules two judges who agree (one ruling applied to every row)
    assert settle(["x"], {"a": a, "b": b}, {"x": Verdict("same", False)}) == {"x": Verdict("same", False)}


def test_read_verdicts_needs_every_translation_from_every_judge(tmp_path):
    rows = [{"id": "x", "kind": "same", "words_correct": "1", "reason": ""}]
    write_rows(tmp_path / "verdicts_a_batch_00.csv", VERDICT_FIELDS, rows)
    with pytest.raises(AssertionError, match="judge b: 1 translations without a verdict"):
        read_verdicts(tmp_path, ["x"])
    write_rows(tmp_path / "verdicts_b_batch_00.csv", VERDICT_FIELDS, rows)
    assert read_verdicts(tmp_path, ["x"]) == ({"a": {"x": Verdict("same", True)}, "b": {"x": Verdict("same", True)}}, {})


def smoke_translations(folder) -> list[dict[str, str]]:
    """Two made-up translations per construction and language under ``folder``, as ``run_translate.py --smoke 2`` leaves them."""
    rows = []
    for key in LANGUAGES:
        mine = [dict(row, translation=f"<{row['english']}>", finished="1") for row in source_rows(key, 2)]
        write_rows(translations_path(folder, key), TRANSLATION_FIELDS, mine)
        rows += mine
    return rows


def test_run_judge_batches_smoke(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(run_judge_batches, "SMOKE", tmp_path)
    monkeypatch.setattr(run_judge_batches, "JUDGE", tmp_path / "must_not_be_written")
    rows = smoke_translations(tmp_path / "table5")
    run_judge_batches.main(["--smoke"])
    written = sorted((tmp_path / "table5" / "judge").iterdir())
    assert [path.name for path in written] == ["batch_00.csv"] and capsys.readouterr().out.strip().endswith("batch_00.csv")
    judged = read_rows(written[0])
    assert sorted(row["id"] for row in judged) == sorted(row["id"] for row in rows) and len(judged) == 36
    assert not (tmp_path / "must_not_be_written").exists()
    write_rows(translations_path(tmp_path / "table5", "korean"), TRANSLATION_FIELDS,
               [dict(row, translation="another answer") for row in rows if row["language"] == "korean"])
    run_judge_batches.main(["--smoke"])  # trial batches are never judged, so new trial translations replace them freely
    assert b"another answer" in written[0].read_bytes() and "config.JUDGED_BATCH_SHA256" not in capsys.readouterr().out


def test_run_judge_batches_does_not_replace_batches_that_were_judged(tmp_path, monkeypatch, capsys):
    """Rewriting unchanged batches is fine; changed translations need ``--force`` because the verdicts belong to the old text."""
    monkeypatch.setattr(run_judge_batches, "TABLE5", tmp_path)
    monkeypatch.setattr(run_judge_batches, "JUDGE", tmp_path / "judge")
    rows = smoke_translations(tmp_path)
    run_judge_batches.main([])
    before = (tmp_path / "judge" / "batch_00.csv").read_bytes()
    run_judge_batches.main([])  # nothing changed
    assert (tmp_path / "judge" / "batch_00.csv").read_bytes() == before
    changed = [dict(row, translation="another answer") if row["id"] == "korean-11-001" else row for row in rows if row["language"] == "korean"]
    write_rows(translations_path(tmp_path, "korean"), TRANSLATION_FIELDS, changed)
    with pytest.raises(SystemExit, match=r"these would change: \['batch_00.csv'\]"):
        run_judge_batches.main([])
    assert (tmp_path / "judge" / "batch_00.csv").read_bytes() == before
    capsys.readouterr()
    run_judge_batches.main(["--force"])
    assert b"another answer" in (tmp_path / "judge" / "batch_00.csv").read_bytes()
    assert "replaced ['batch_00.csv']" in capsys.readouterr().out  # with the reminder that the stored verdicts no longer apply


def test_run_judge_batches_reproduces_the_stored_batches(tmp_path, monkeypatch):
    """On the stored translations the command accepts the stored batches as unchanged and writes the same bytes."""
    stored = {path.name: path.read_bytes() for path in JUDGE.glob("batch_*.csv")}
    for name, content in stored.items():
        (tmp_path / name).write_bytes(content)
    monkeypatch.setattr(run_judge_batches, "JUDGE", tmp_path)
    run_judge_batches.main([])  # no --force needed: nothing would change
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == stored and len(stored) == 12
