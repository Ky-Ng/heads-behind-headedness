"""Every constant of Experiment 3 (``config``), asserted literally, and the stored data it points at."""

from __future__ import annotations

import hashlib
from types import MappingProxyType

from experiments.exp3migrationheadsgemma import config

STORED_SHA256 = {
    # sha256 of the files copied from the research repository (artifacts of the runs of 2026-11-30 and 2026-12-01),
    # obtained with `sha256sum` on the originals before copying
    "results/patching/japanese/patching_subject_noun.npz": "f7795e8009ed3851da4bd77ebf64d8e0190c1bb614bdb1c5229adbe9d4a23986",
    "results/patching/japanese/patching_object_noun.npz": "e6b03311b964065c8fe92c6d0084717c9231d8a2f366b2638cb56c230fb07c0e",
    "results/patching/japanese/patching_matrix_verb.npz": "54706498dc8cf74da3731224662dc68dd23f41b6c73204c2a02a4db7dc7d5952",
    "results/patching/korean/patching_subject_noun.npz": "48665e6753831259d41bfe13e20ffe1d07fb8c8cfaf34f2e06d1fab14aee24c8",
    "results/patching/korean/patching_object_noun.npz": "783f0b28307935c88d0e850ae087fae5f3adf3cf079bcf8e630a618eaa5444aa",
    "results/patching/korean/patching_matrix_verb.npz": "848b7899880fec3ee6de497a3eb1877e605f4c516944da38567adca35567d1a4",
    "results/table5/translations_japanese.csv": "c5dd9120dca17418372ac94730c974c2cc4377b7ca73e477a198144199aaaf29",
    "results/table5/translations_korean.csv": "981f70cbf0cb836ff477b4761078f6e4ff33a2e7ef018b3eb5789b849a00b37e",
    "results/table5/judge/judge_instructions.md": "e5dc6f0185feec684e9c446254da51096d55bde788ab579d2a2b1c4b0f6b83c6",
    "fonts/NotoSansJP-Regular.ttf": "9e5d0732bf3322938db4589b4158fa6a1e6ff6e6f5025598e3eae5998c7108cd",
    "fonts/NotoSansKR-Regular.ttf": "6d67c2dbffee505544f4aa6d0915dfee15daaf3f9b5d21566187aba990cd0c59",
}
JUDGE_CSV_SHA256 = "8cd56b9a9d0bdf020a8ea413e402ea9597fbcaf8bb3740622103a58dff16b8a4"
"""sha256 over name and bytes of the 37 CSV files of the judge folder in sorted order (12 batches, 24 verdict files, the
adjudicated verdicts), computed on the copies; the copies were checked against the originals with ``diff -r``."""


def test_model_and_prompt():
    assert config.MODEL_ID == "google/gemma-3-4b-it"
    assert config.MODEL_REVISION == "093f9f388b31de276ce2de164bdc2081324b9767"
    assert config.MODEL_NAME == "Gemma 3 4B" and config.MODEL_DTYPE == "float32"
    assert config.USER_PROMPT == "Translate the following sentence from English to {language}. Output only the translation: {english}"
    assert "\n" not in config.USER_PROMPT
    assert config.END_OF_TURN == "<end_of_turn>" and config.SPACE == "▁"
    assert dict(config.LANGUAGE_NAMES) == {"japanese": "Japanese", "korean": "Korean"}


def test_word_lists():
    """The lists themselves are asserted literally in ``test_stimuli.py``; here their shape and the constants around them."""
    assert list(config.NOUNS) == list(config.VERBS) == list(config.LANGUAGE_NAMES) == ["japanese", "korean"]
    assert {key: (len(config.NOUNS[key]), len(config.VERBS[key])) for key in config.NOUNS} == {"japanese": (20, 14), "korean": (8, 15)}
    assert dict(config.SUBJECT_PARTICLES) == {"japanese": ("は", "が"), "korean": ("는", "은", "가", "이")}
    assert dict(config.OBJECT_PARTICLES) == {"japanese": ("を",), "korean": ("를", "을")}
    assert dict(config.SPACED) == {"japanese": False, "korean": True}
    assert dict(config.EXAMPLE_PAIRS) == {"japanese": (("dog", "chases", "cat"), ("bird", "hugs", "horse")),
                                          "korean": (("dog", "follows", "bird"), ("cow", "grabs", "crab"))}
    for key in config.NOUNS:
        assert isinstance(config.NOUNS[key], MappingProxyType) and isinstance(config.VERBS[key], MappingProxyType)


def test_patching_constants():
    assert (config.N_PAIRS, config.SEED, config.N_CANDIDATES, config.SELECTION_MAX_NEW_TOKENS) == (32, 0, 400, 16)
    assert config.SMOKE_CANDIDATES_PER_PAIR == 8
    assert list(config.N_PREFILL.items()) == [("subject_noun", 0), ("object_noun", 2), ("matrix_verb", 4)]
    assert dict(config.TARGET_TITLES) == {"subject_noun": "Subject Noun", "object_noun": "Object Noun", "matrix_verb": "Matrix Verb"}
    assert dict(config.SOURCE_WORD) == {"subject_noun": 1, "object_noun": 4, "matrix_verb": 2}
    assert config.COLUMN_KINDS == ("english", "template", "target")
    assert dict(config.FIGURE_NAMES) == {
        ("japanese", "matrix_verb"): "fig9a_japanese_matrix_verb", ("korean", "matrix_verb"): "fig9b_korean_matrix_verb",
        ("japanese", "subject_noun"): "fig10a_japanese_matrix_subject", ("korean", "subject_noun"): "fig10b_korean_matrix_subject",
        ("japanese", "object_noun"): "fig11a_japanese_matrix_object", ("korean", "object_noun"): "fig11b_korean_matrix_object"}
    assert dict(config.MIGRATION_FIGURE_NAMES) == {"japanese": "migration_curves_japanese", "korean": "migration_curves_korean"}
    assert dict(config.MIGRATION_COLOURS) == {"source": "#257de0", "prediction": "#ec4647"}  # blue, red
    assert config.MIGRATION_Y_LIMITS == (-0.15, 1.2)


def test_table5_constants():
    assert config.DEGREES == (0, 1, 2)
    assert config.CONSTRUCTIONS == ((0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2), (2, 0), (2, 1), (2, 2))
    assert config.GAPS == ("subject_gap", "object_gap")
    assert (config.N_PER_CONSTRUCTION, config.TRANSLATION_MAX_NEW_TOKENS, config.BATCH_SIZE) == (50, 96, 75)
    assert config.TRANSLATION_FIELDS == ("id", "language", "subject_degree", "object_degree", "frame", "nouns", "verbs", "english",
                                         "translation", "finished")
    assert config.JUDGES == ("a", "b") and config.JUDGE_MODEL == "Claude Opus"
    assert config.KINDS == ("same", "scrambled", "gap_changed", "passive", "attachment_changed", "not_relative", "missing_or_extra", "other")
    assert config.BATCH_FIELDS == ("id", "target_language", "english", "translation", "expected")
    assert config.VERDICT_FIELDS == ("id", "kind", "words_correct", "reason") and config.SCORES == ("same_syntax", "correct")


def test_judged_batches_are_the_stored_batches():
    """The digests that tie the stored verdicts to the text the judges read name exactly the twelve stored batch files."""
    assert list(config.JUDGED_BATCH_SHA256) == [f"batch_{k:02d}.csv" for k in range(12)]
    assert config.JUDGED_BATCH_SHA256["batch_00.csv"] == "45b72255ac8bec19a0d90bf12fd07351481bc582568b79ea2e00b41bf92b220a"
    assert config.JUDGED_BATCH_SHA256["batch_11.csv"] == "724ba6f47c4049ce0a8785ea0102fdf19738ab9b2a6f4285dd58aeed6190fdce"
    for name, digest in config.JUDGED_BATCH_SHA256.items():
        assert hashlib.sha256((config.JUDGE / name).read_bytes()).hexdigest() == digest, name


def test_part_of_speech_names():
    assert len(config.UNIDIC_PART_OF_SPEECH) == 16
    assert (config.UNIDIC_PART_OF_SPEECH["名詞"], config.UNIDIC_PART_OF_SPEECH["動詞"], config.UNIDIC_PART_OF_SPEECH["助詞"]) == ("noun", "verb", "particle")


def test_mappings_are_read_only():
    for name in ("LANGUAGE_NAMES", "NOUNS", "VERBS", "SUBJECT_PARTICLES", "OBJECT_PARTICLES", "SPACED", "EXAMPLE_PAIRS", "N_PREFILL",
                 "TARGET_TITLES", "SOURCE_WORD", "FIGURE_NAMES", "MIGRATION_FIGURE_NAMES", "MIGRATION_COLOURS", "JUDGED_BATCH_SHA256",
                 "UNIDIC_PART_OF_SPEECH"):
        assert isinstance(getattr(config, name), MappingProxyType), name


def test_paths_are_inside_the_experiment_folder():
    assert config.FOLDER.name == "exp3migrationheadsgemma" and config.FOLDER.parent.name == "experiments"
    relative = {name: getattr(config, name).relative_to(config.FOLDER).as_posix()
                for name in ("RESULTS", "PATCHING", "FIGURES", "TABLE5", "JUDGE", "FONTS", "SMOKE")}
    assert relative == {"RESULTS": "results", "PATCHING": "results/patching", "FIGURES": "results/figures", "TABLE5": "results/table5",
                        "JUDGE": "results/table5/judge", "FONTS": "fonts", "SMOKE": "artifacts/smoke"}
    assert config.FONT_FILES == ("NotoSansJP-Regular.ttf", "NotoSansKR-Regular.ttf")
    assert config.FONT_FAMILIES == ("DejaVu Sans", "Noto Sans JP", "Noto Sans KR")


def test_stored_data_is_the_data_of_the_paper():
    for path, digest in STORED_SHA256.items():
        assert hashlib.sha256((config.FOLDER / path).read_bytes()).hexdigest() == digest, path
    files = sorted(config.JUDGE.glob("*.csv"))
    assert len(files) == 37
    combined = hashlib.sha256()
    for file in files:
        combined.update(file.name.encode())
        combined.update(file.read_bytes())
    assert combined.hexdigest() == JUDGE_CSV_SHA256
