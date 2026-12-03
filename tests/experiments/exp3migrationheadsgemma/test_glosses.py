"""The reconstructed MeCab gloss printer (``run_glosses.py``). Skipped when the optional extra ``japanese`` is not installed."""

from __future__ import annotations

import pytest

from experiments.exp3migrationheadsgemma import run_glosses
from experiments.exp3migrationheadsgemma.config import TABLE5
from experiments.exp3migrationheadsgemma.translation import read_rows, translations_path

pytest.importorskip("fugashi")
pytest.importorskip("unidic_lite")


def test_analyse_gives_dictionary_forms_and_parts_of_speech():
    morphemes = run_glosses.analyse("猿が掴む馬は、蜂を観察する。")
    assert [m.surface for m in morphemes] == ["猿", "が", "掴む", "馬", "は", "、", "蜂", "を", "観察", "する", "。"]
    assert [m.pos for m in morphemes] == ["名詞", "助詞", "動詞", "名詞", "助詞", "補助記号", "名詞", "助詞", "名詞", "動詞", "補助記号"]
    clause_verb = morphemes[2]
    assert clause_verb == run_glosses.Morpheme("掴む", "掴む", "動詞", "一般", "連体形-一般")  # the form before a noun: a relative clause
    assert morphemes[1].pos2 == "格助詞" and morphemes[4].pos2 == "係助詞" and morphemes[0].conj_form == ""


def test_japanese_part_drops_the_romanised_reading():
    assert run_glosses.japanese_part("虎が蛇をつかむ (Tora ga hebi o tsukamu)") == "虎が蛇をつかむ"
    assert run_glosses.japanese_part("狼は犬を追いかける。\n(Ōkami wa inu o oikakeru.)") == "狼は犬を追いかける。"
    assert run_glosses.japanese_part(" 牛が狐を追いかける。 ") == "牛が狐を追いかける。"


def test_gloss_of_a_stored_translation():
    row = read_rows(translations_path(TABLE5, "japanese"))[1]
    assert run_glosses.gloss(row).splitlines() == [
        "japanese-00-001  (0, 0)",
        "  english      the cow chases the fox",
        "  expected     cow-SUBJ fox-OBJ chases",
        "  translation  牛が狐を追いかける。",
        "    牛  牛  noun  普通名詞",
        "    が  が  particle  格助詞",
        "    狐  狐  noun  普通名詞",
        "    を  を  particle  格助詞",
        "    追いかける  追い掛ける  verb  一般  終止形-一般",
        "    。  。  punctuation  句点",
    ]


def test_main_prints_the_first_translations_of_each_construction(capsys):
    run_glosses.main(["--per-construction", "2"])
    blocks = capsys.readouterr().out.strip().split("\n\n")
    assert len(blocks) == 18
    assert [block.splitlines()[0] for block in blocks[:3]] == ["japanese-00-000  (0, 0)", "japanese-00-001  (0, 0)", "japanese-01-000  (0, 1)"]
    assert blocks[-1].splitlines()[0] == "japanese-22-001  (2, 2)"
    assert "Tora" not in blocks[0].split("translation", 1)[1].split("\n", 1)[1]  # the romanised reading is not analysed


def test_main_prints_chosen_ids(capsys):
    run_glosses.main(["--ids", "japanese-10-020", "japanese-00-018"])
    printed = capsys.readouterr().out
    assert printed.count("  english  ") == 2 and printed.startswith("japanese-00-018  (0, 0)") and "japanese-10-020  (1, 0)" in printed


def test_a_missing_analyzer_is_reported(monkeypatch):
    run_glosses._tagger.cache_clear()
    monkeypatch.setattr(run_glosses, "fugashi", None)
    with pytest.raises(SystemExit, match="uv sync --extra japanese"):
        run_glosses.analyse("犬")
    run_glosses._tagger.cache_clear()
