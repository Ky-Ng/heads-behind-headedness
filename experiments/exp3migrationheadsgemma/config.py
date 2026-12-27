"""Constants of Experiment 3, Migration Heads in Gemma-3-4b-it (Sec 6, App. B, Figs 9-11, Table 5). Data only."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType

# ---------------------------------------------------------------------------------------------------------------------
# Model and prompt (Sec 6, App. B.1)
# ---------------------------------------------------------------------------------------------------------------------

MODEL_ID: str = "google/gemma-3-4b-it"
"""The Hugging Face repository of the model of Sec 6. It is gated: the licence has to be accepted on the Hub."""

MODEL_REVISION: str = "093f9f388b31de276ce2de164bdc2081324b9767"
"""Commit of ``MODEL_ID`` that produced the stored results.

The original runs (2026-11-30 and 2026-12-01) passed no revision; this is the one snapshot that was in the authors'
cache at that time (downloaded 2026-11-22). It is pinned here so that a later change of the repository's main branch
cannot change the weights or the chat template.
"""

MODEL_NAME: str = "Gemma 3 4B"
"""The model's name in the figure titles."""

MODEL_DTYPE: str = "float32"
"""Precision the model is loaded in (name of a ``torch`` dtype); the stored results were computed in float32."""

USER_PROMPT: str = "Translate the following sentence from English to {language}. Output only the translation: {english}"
"""The whole user turn, on one line.

App. B.1 prints it over three lines because of the column width; what the model receives has single spaces and no
line break. ``{language}`` is ``Japanese`` or ``Korean``; ``{english}`` is lower case without a final period.
The chat markup around it (``<bos><start_of_turn>user`` ... ``<start_of_turn>model``) comes from the tokenizer's chat
template with the generation prompt added.
"""

END_OF_TURN: str = "<end_of_turn>"
"""The token that closes a turn: the English sentence ends right before it, and a greedy answer ends at it."""

SPACE: str = "▁"
"""The tokenizer's word-boundary mark (SentencePiece), in front of every word that follows a space."""

LANGUAGE_NAMES: Mapping[str, str] = MappingProxyType({"japanese": "Japanese", "korean": "Korean"})
"""Key of a head-final target language (file names, command line) -> its name as written in the prompt (Sec 6)."""

# ---------------------------------------------------------------------------------------------------------------------
# Word lists (Sec 6: "each English word and its head-final counterpart ... are single tokens")
# ---------------------------------------------------------------------------------------------------------------------
# The lists are hard-coded. They were read off Gemma's greedy translations of ``the N V the N`` sentences on
# 2026-11-30; the code that scouted them was not kept. They are not the lexicon of the toy grammar (Table 3).

NOUNS: Mapping[str, Mapping[str, str]] = MappingProxyType({
    "japanese": MappingProxyType({
        "bear": "熊", "bee": "蜂", "bird": "鳥", "cat": "猫", "chicken": "鶏", "cow": "牛", "crane": "鶴", "deer": "鹿",
        "dog": "犬", "fish": "魚", "fox": "狐", "hawk": "鷹", "horse": "馬", "monkey": "猿", "pig": "豚", "pigeon": "鳩",
        "sheep": "羊", "snake": "蛇", "tiger": "虎", "wolf": "狼"}),
    "korean": MappingProxyType({
        "bee": "벌", "bird": "새", "cow": "소", "crab": "게", "crane": "학", "dog": "개", "dragon": "용", "sheep": "양"}),
})
"""Language key -> English noun -> the target noun: 20 for Japanese, 8 for Korean.

A noun is listed when Gemma writes it as one token both as subject and as object. The order of each mapping fixes
the random streams of the candidate sentences and of the Table 5 sentences; do not reorder.
"""

VERBS: Mapping[str, Mapping[str, str]] = MappingProxyType({
    "japanese": MappingProxyType({
        "bites": "噛", "chases": "追い", "drags": "引っ", "follows": "追い", "grabs": "掴", "hugs": "抱", "kicks": "蹴",
        "mocks": "嘲", "observes": "観察", "pushes": "押し", "rescues": "助", "upsets": "驚", "visits": "訪", "watches": "眺"}),
    "korean": MappingProxyType({
        "bites": "물", "drags": "끌", "follows": "따라", "grabs": "잡", "ignores": "무", "lifts": "들어", "mocks": "비",
        "observes": "관", "pushes": "밀", "rescues": "구", "sees": "본", "touches": "만", "upsets": "놀", "visits": "방문",
        "watches": "바라"}),
})
"""Language key -> English verb -> the first token of the verb Gemma writes: 14 for Japanese, 15 for Korean.

Verbs are longer than one token (``追い`` + ``かける``) and only this first token is scored. A verb is listed when
its translation takes the object particle and starts with a distinctive token; Japanese ``chases`` and ``follows``
share ``追い`` and are never paired. The order fixes the random streams; do not reorder.
"""

SUBJECT_PARTICLES: Mapping[str, tuple[str, ...]] = MappingProxyType({"japanese": ("は", "が"), "korean": ("는", "은", "가", "이")})
"""Language key -> tokens accepted after the subject noun of a valid translation (topic and nominative markers)."""

OBJECT_PARTICLES: Mapping[str, tuple[str, ...]] = MappingProxyType({"japanese": ("を",), "korean": ("를", "을")})
"""Language key -> tokens accepted after the object noun of a valid translation (accusative markers)."""

SPACED: Mapping[str, bool] = MappingProxyType({"japanese": False, "korean": True})
"""Language key -> whether the language is written with spaces, so that every word after the first starts with
``SPACE`` in the tokenizer's naming (Korean)."""

EXAMPLE_PAIRS: Mapping[str, tuple[tuple[str, str, str], tuple[str, str, str]]] = MappingProxyType({
    "japanese": (("dog", "chases", "cat"), ("bird", "hugs", "horse")),
    "korean": (("dog", "follows", "bird"), ("cow", "grabs", "crab")),
})
"""Language key -> (subject, verb, object) of the two sentences tried first as original and counterfactual.

Pair 1 labels the figures' columns, so the labels are these two sentences when both are valid. The Japanese second
sentence was not valid, and Fig 9a shows ``the fox watches the deer`` instead.
"""

# ---------------------------------------------------------------------------------------------------------------------
# Residual-stream patching (Sec 6, App. B.3, Figs 9-11)
# ---------------------------------------------------------------------------------------------------------------------

N_PAIRS: int = 32
"""Original / counterfactual pairs per language (Sec 6: "we sample 32 original and counterfactual pairs")."""

SEED: int = 0
"""Seed of the candidate sentences of the patching runs, of the construction sentences of Table 5 and of the shuffle
of the judge batches."""

N_CANDIDATES: int = 400
"""Random ``the N V the N`` sentences per language, after the language's two example sentences, whose greedy
translation is checked before pairs are drawn from the valid ones. 402 were checked per language; 318 (Japanese)
and 304 (Korean) were valid."""

SELECTION_MAX_NEW_TOKENS: int = 16
"""Length limit of the greedy translation of a candidate sentence. Only its first five tokens are checked."""

SMOKE_CANDIDATES_PER_PAIR: int = 8
"""Random candidate sentences per wanted pair in a trial run (``run_patching.py --smoke N`` checks 2 + 8 N
sentences): enough for N pairs although some candidates are not valid. Not used for the paper's runs."""

N_PREFILL: Mapping[str, int] = MappingProxyType({"subject_noun": 0, "object_noun": 2, "matrix_verb": 4})
"""Prediction target -> number of answer tokens prefilled after the prompt (the ANSWER PREFIX of App. B.1).

A valid translation starts with subject noun, subject particle, object noun, object particle, first token of the
verb. The scored token is the one right after the prefill: with no prefill the subject noun (Fig 10), after the
subject and its particle the object noun (Fig 11), after all four the verb (Fig 9). The order is the order the runs
were made in.
"""

TARGET_TITLES: Mapping[str, str] = MappingProxyType({"subject_noun": "Subject Noun", "object_noun": "Object Noun",
                                                     "matrix_verb": "Matrix Verb"})
"""Prediction target -> its words in the figure title."""

SOURCE_WORD: Mapping[str, int] = MappingProxyType({"subject_noun": 1, "object_noun": 4, "matrix_verb": 2})
"""Prediction target -> index, among the five English words ``the N V the N``, of the word whose translation is
predicted. That column is where LogitDif starts at 1 in the low layers (the source token of Sec 4.1)."""

COLUMN_KINDS: tuple[str, ...] = ("english", "template", "target")
"""Kinds of patched positions, in prompt order: the five English words, the five chat-template tokens after them
(``<end_of_turn>``, newline, ``<start_of_turn>``, ``model``, newline), the prefilled answer tokens."""

FIGURE_NAMES: Mapping[tuple[str, str], str] = MappingProxyType({
    ("japanese", "matrix_verb"): "fig9a_japanese_matrix_verb",
    ("korean", "matrix_verb"): "fig9b_korean_matrix_verb",
    ("japanese", "subject_noun"): "fig10a_japanese_matrix_subject",
    ("korean", "subject_noun"): "fig10b_korean_matrix_subject",
    ("japanese", "object_noun"): "fig11a_japanese_matrix_object",
    ("korean", "object_noun"): "fig11b_korean_matrix_object",
})
"""(language, prediction target) -> file name, without suffix, of the paper figure drawn from it."""

MIGRATION_FIGURE_NAMES: Mapping[str, str] = MappingProxyType({"japanese": "migration_curves_japanese",
                                                              "korean": "migration_curves_korean"})
"""Language -> file name, without suffix, of its migration-curve figure: LogitDif by patch layer at the source token
and at the prediction position, one line per pair and their mean, one panel per prediction target in the order of
``TARGET_TITLES``. Drawn from the results of Figs 9-11; not one of the paper's numbered figures."""

MIGRATION_COLOURS: Mapping[str, str] = MappingProxyType({"source": "#257de0", "prediction": "#ec4647"})
"""Line colours of the migration-curve figures: blue where the source English token is patched, red where the
prediction position is patched."""

MIGRATION_Y_LIMITS: tuple[float, float] = (-0.15, 1.2)
"""y-axis range of the migration-curve figures. The ticks run from 0 to 1; the range is wider because single pairs
leave that interval (stored results, layers 0 to 33, the two drawn columns: -0.114 to 1.166)."""

# ---------------------------------------------------------------------------------------------------------------------
# Translation accuracy by construction (Sec 6, App. B.2, Table 5)
# ---------------------------------------------------------------------------------------------------------------------

DEGREES: tuple[int, ...] = (0, 1, 2)
"""Number of relative clauses nested at a matrix noun."""

CONSTRUCTIONS: tuple[tuple[int, int], ...] = tuple((s, o) for s in DEGREES for o in DEGREES)
"""The nine constructions ``(s, o)`` of Table 5: ``s`` relative clauses nested at the matrix subject and ``o`` at the
matrix object, in the row order of the table."""

GAPS: tuple[str, ...] = ("subject_gap", "object_gap")
"""The two kinds of relative clause. ``subject_gap``: ``the N that V the N``; ``object_gap``: ``the N that the N V``."""

N_PER_CONSTRUCTION: int = 50
"""Sentences translated per construction and language (Table 5: "50 examples per construction")."""

TRANSLATION_MAX_NEW_TOKENS: int = 96
"""Length limit of a greedy translation for Table 5: room for the longest construction (six nouns, five verbs).
One of the 900 stored translations (``japanese-22-005``) reached it and is scored as it stands."""

TRANSLATION_FIELDS: tuple[str, ...] = ("id", "language", "subject_degree", "object_degree", "frame", "nouns", "verbs",
                                       "english", "translation", "finished")
"""Columns of ``translations_<language>.csv``. ``finished`` is ``1`` when Gemma ended its turn within the limit."""

JUDGES: tuple[str, ...] = ("a", "b")
"""Names of the two independent judges; each read all 900 translations."""

JUDGE_MODEL: str = "Claude Opus"
"""The judge as it was recorded: the ``opus`` model of Claude Code on 2026-12-01. No version number was recorded;
the paper names "Opus 5.5"."""

KINDS: tuple[str, ...] = ("same", "scrambled", "gap_changed", "passive", "attachment_changed", "not_relative",
                          "missing_or_extra", "other")
"""The kinds of structure a judge can name (``judge_instructions.md``). Only ``same`` counts as Same Syntax."""

BATCH_SIZE: int = 75
"""Translations per judge batch: 900 translations in 12 batches."""

BATCH_FIELDS: tuple[str, ...] = ("id", "target_language", "english", "translation", "expected")
"""Columns of a judge batch. The construction is not among them: the judges do not see it."""

VERDICT_FIELDS: tuple[str, ...] = ("id", "kind", "words_correct", "reason")
"""Columns of a verdict file, checked when one is read."""

JUDGED_BATCH_SHA256: Mapping[str, str] = MappingProxyType({
    "batch_00.csv": "45b72255ac8bec19a0d90bf12fd07351481bc582568b79ea2e00b41bf92b220a",
    "batch_01.csv": "7b642a03a800eda193ebdcb3333b13d5182a61f9142a5c6c05f6464606827887",
    "batch_02.csv": "41880d7206a654d35a40f7d7c865d794332fa70e32924f2e70abc9d09666a6eb",
    "batch_03.csv": "5c3f17b24c3eb19f67a4e210661ed7d75fe99132ceab9f7df9a3bf1ce138ff6f",
    "batch_04.csv": "9ca4af26d291a753e4bf35a60e46762e4e83303faf73965fb6745d94d443b060",
    "batch_05.csv": "1728e161ee68c23b724f7fbc3c5c8f2aa17c542079774ee48b5b55643f851ba3",
    "batch_06.csv": "fb34ebba7bd41da5e5167297622973c1518a6f269d82946f8637498bc7c01f90",
    "batch_07.csv": "fd717b798375e0d89e5892e64a3b986196cf92c6bd1b8dc27fdf4aed205b9cce",
    "batch_08.csv": "9e2bab8ef5aa7ffeb35c083339e1ffaff2b9d77fee7ceab7cea6c125ccb4b2e5",
    "batch_09.csv": "4738ed76c50ad0241961324136bb432da855725a4fe486163446cb828a0f0012",
    "batch_10.csv": "0b060f7a958e679c07d173cd3a55212e7c0cc5e35b91437c2f900b2df9f5fddf",
    "batch_11.csv": "724ba6f47c4049ce0a8785ea0102fdf19738ab9b2a6f4285dd58aeed6190fdce",
})
"""File name of a judge batch -> sha256 of the file the stored verdicts were written for.

A verdict file holds ids, not text, so this is what ties the verdicts under ``JUDGE`` to the translations the judges
read: ``run_table5.py`` stops when a batch file is not the one named here. Obtained with
``sha256sum results/table5/judge/batch_*.csv`` on the batches of 2026-12-01. Whoever stores new verdicts (README,
"Judging") replaces these digests by those of the batches the new verdicts were written for.
"""

SCORES: tuple[str, ...] = ("same_syntax", "correct")
"""The two columns of Table 5 per language, as attributes of ``judging.Verdict``: Same Syntax, Correct Translation."""

# ---------------------------------------------------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------------------------------------------------

FOLDER: Path = Path(__file__).resolve().parent
"""This experiment's folder."""

RESULTS: Path = FOLDER / "results"
"""Tracked results that the figures and the table are made from, and the figures and the table themselves."""

PATCHING: Path = RESULTS / "patching"
"""``<language>/patching_<target>.npz``, written by ``run_patching.py``; a new run also writes
``<language>/patching_<target>_run_info.json`` next to each."""

FIGURES: Path = RESULTS / "figures"
"""Figs 9, 10, 11 and the migration-curve figures as PDF and PNG, written by ``run_figures.py``."""

TABLE5: Path = RESULTS / "table5"
"""``translations_<language>.csv`` (``run_translate.py``), ``table5.tex`` and ``table5.md`` (``run_table5.py``)."""

JUDGE: Path = TABLE5 / "judge"
"""The judge instructions, the judge batches (``run_judge_batches.py``), both judges' verdicts and the adjudicated
verdicts. The verdicts are stored data: no script can regenerate them."""

FONTS: Path = FOLDER / "fonts"
"""Fonts with Japanese and Korean glyphs for the figures' column labels."""

FONT_FILES: tuple[str, ...] = ("NotoSansJP-Regular.ttf", "NotoSansKR-Regular.ttf")
"""Files under ``FONTS``."""

FONT_FAMILIES: tuple[str, ...] = ("DejaVu Sans", "Noto Sans JP", "Noto Sans KR")
"""Font families of the figures in order of preference: matplotlib's default first, the two fonts of ``FONT_FILES``
for the glyphs it lacks."""

UNIDIC_PART_OF_SPEECH: Mapping[str, str] = MappingProxyType({
    "名詞": "noun", "動詞": "verb", "助詞": "particle", "助動詞": "auxiliary", "形容詞": "adjective", "副詞": "adverb",
    "代名詞": "pronoun", "連体詞": "adnominal", "接続詞": "conjunction", "接尾辞": "suffix", "接頭辞": "prefix",
    "形状詞": "adjectival noun", "補助記号": "punctuation", "記号": "symbol", "感動詞": "interjection", "空白": "space"})
"""Top-level part-of-speech tags of the UniDic dictionary in English, for the glosses of ``run_glosses.py``; a tag
that is not listed is printed as it is."""

SMOKE: Path = FOLDER / "artifacts" / "smoke"
"""Where runs with ``--smoke`` write (gitignored), so that a trial run never touches ``RESULTS``."""
