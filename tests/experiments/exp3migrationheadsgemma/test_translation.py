"""Translating the construction sentences (``translation``, ``run_translate.py``) end to end on the stand-in model."""

from __future__ import annotations

import json
import os

import pytest

from experiments.exp3migrationheadsgemma import run_translate
from experiments.exp3migrationheadsgemma.config import CONSTRUCTIONS, N_PER_CONSTRUCTION, TABLE5, TRANSLATION_FIELDS
from experiments.exp3migrationheadsgemma.stimuli import LANGUAGES
from experiments.exp3migrationheadsgemma.translation import read_rows, sentence_of, source_rows, translate, translations_path, write_rows


@pytest.mark.parametrize("key", LANGUAGES)
def test_source_rows_are_the_stored_rows(key):
    """Regenerating the sentences reproduces every column but the model's two (translation, finished) of the stored files."""
    stored = read_rows(translations_path(TABLE5, key))
    regenerated = source_rows(key, N_PER_CONSTRUCTION)
    assert len(stored) == len(regenerated) == 450 and tuple(stored[0]) == TRANSLATION_FIELDS
    for old, new in zip(stored, regenerated):
        assert {field: old[field] for field in new} == new
        assert sentence_of(old).english == old["english"]
    assert [row["id"] for row in regenerated[:2]] + [regenerated[-1]["id"]] == [f"{key}-00-000", f"{key}-00-001", f"{key}-22-049"]


def test_stored_translations():
    japanese, korean = (read_rows(translations_path(TABLE5, key)) for key in LANGUAGES)
    assert japanese[1]["english"] == "the cow chases the fox" and japanese[1]["translation"] == "牛が狐を追いかける。"
    assert korean[0]["id"] == "korean-00-000" and all(row["language"] == "korean" for row in korean)
    unfinished = [row["id"] for row in japanese + korean if row["finished"] != "1"]
    assert unfinished == ["japanese-22-005"]  # the one translation that reached the 96-token limit
    assert all(row["translation"] for row in japanese + korean)


def test_translate_on_the_stand_in(model, tokenizer, capsys):
    rows = translate(model, tokenizer, "japanese", 2)
    assert len(rows) == 2 * len(CONSTRUCTIONS) and all(tuple(row) == TRANSLATION_FIELDS for row in rows)
    assert all(call == {"max_new_tokens": 96} for call in model.generate_calls) and len(model.generate_calls) == len(rows)
    first = rows[0]
    assert (first["id"], first["english"], first["translation"], first["finished"]) == \
        ("japanese-00-000", "the tiger grabs the snake", "虎が蛇を掴る。", "1")
    deep = rows[-1]  # construction (2, 2): six nouns, five verbs, 23 answer tokens
    assert deep["id"] == "japanese-22-001" and deep["finished"] == "1" and deep["translation"].count("を") == 5
    assert capsys.readouterr().out.count("→") == len(CONSTRUCTIONS)  # one progress line per construction


def test_translate_marks_an_answer_that_reaches_the_limit(model, tokenizer, monkeypatch):
    from experiments.exp3migrationheadsgemma import translation
    monkeypatch.setattr(translation, "TRANSLATION_MAX_NEW_TOKENS", 6)
    rows = translate(model, tokenizer, "korean", 1)
    assert rows[0]["finished"] == "0" and rows[0]["translation"].count(" ") == 2  # cut after the verb's first token
    assert {row["finished"] for row in rows} == {"0"}


def test_rows_round_trip_with_commas_and_line_breaks(tmp_path):
    rows = [{"id": "a", "translation": "犬は、猫を見る。\n(inu wa, neko o miru)"}, {"id": "b", "translation": 'say "x", then'}]
    write_rows(tmp_path / "deep" / "rows.csv", ("id", "translation"), rows)
    assert read_rows(tmp_path / "deep" / "rows.csv") == rows


def test_run_translate_smoke_end_to_end(model, tokenizer, tmp_path, monkeypatch, capsys):
    """``run_translate.py --smoke N --device cpu``: writes under the smoke folder, skips what exists, recomputes with ``--force``."""
    loads = []
    monkeypatch.setattr(run_translate, "SMOKE", tmp_path / "smoke")
    monkeypatch.setattr(run_translate, "TABLE5", tmp_path / "results")
    monkeypatch.setattr(run_translate, "load_model", lambda device: loads.append(device) or (model, tokenizer))
    run_translate.main(["--smoke", "1", "--device", "cpu"])
    folder = tmp_path / "smoke" / "table5"
    assert sorted(path.name for path in folder.iterdir()) == ["translations_japanese.csv", "translations_japanese_run_info.json",
                                                              "translations_korean.csv", "translations_korean_run_info.json"]
    assert loads == ["cpu"] and not (tmp_path / "results").exists()
    korean = read_rows(translations_path(folder, "korean"))
    assert len(korean) == 9 and korean[0]["english"] == source_rows("korean", 1)[0]["english"] and korean[0]["translation"].endswith(".")
    info = json.loads((folder / "translations_korean_run_info.json").read_text())
    assert (info["language"], info["seed"], info["n_per_construction"], info["max_new_tokens"], info["device"]) == ("korean", 0, 1, 96, "cpu")

    capsys.readouterr()
    run_translate.main(["--smoke", "1", "--device", "cpu"])  # both files exist: the model is not loaded
    assert loads == ["cpu"] and capsys.readouterr().out.count("exists (use --force to recompute)") == 2
    translations_path(folder, "japanese").unlink()
    run_translate.main(["--smoke", "1", "--device", "cpu"])
    assert loads == ["cpu", "cpu"] and translations_path(folder, "japanese").exists()
    # Some file systems keep modification times to the second: date the file back so that a rewrite is visible.
    old = translations_path(folder, "korean").stat().st_mtime_ns - 10**10
    os.utime(translations_path(folder, "korean"), ns=(old, old))
    run_translate.main(["--smoke", "1", "--device", "cpu", "--language", "korean", "--force"])
    assert loads == ["cpu"] * 3 and translations_path(folder, "korean").stat().st_mtime_ns > old


def test_run_translate_without_smoke_uses_the_paper_settings(model, tokenizer, tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(run_translate, "TABLE5", tmp_path)
    monkeypatch.setattr(run_translate, "load_model", lambda device: (model, tokenizer))
    monkeypatch.setattr(run_translate, "translate", lambda m, t, key, n: calls.append((key, n)) or [])
    run_translate.main(["--language", "japanese"])
    assert calls == [("japanese", 50)] and translations_path(tmp_path, "japanese").exists()


def test_the_stored_translations_exist_so_the_default_run_has_nothing_to_do(monkeypatch, capsys):
    monkeypatch.setattr(run_translate, "load_model", lambda device: pytest.fail("the model must not be loaded"))
    run_translate.main([])
    assert capsys.readouterr().out.count("exists (use --force to recompute)") == 2
