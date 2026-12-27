"""Figs 9, 10, 11 and the migration curves (``figures``, ``run_figures.py``) from the stored results: the numbers the
paper reads off, and the pictures."""

from __future__ import annotations

import hashlib
import re
import zlib

import matplotlib
import numpy as np
import pytest
from PIL import Image

from experiments.exp3migrationheadsgemma import run_figures
from experiments.exp3migrationheadsgemma.config import (
    FIGURE_NAMES, FIGURES, MIGRATION_COLOURS, MIGRATION_FIGURE_NAMES, MIGRATION_Y_LIMITS, PATCHING, SOURCE_WORD, TARGET_TITLES,
)
from experiments.exp3migrationheadsgemma.figures import (
    column_label, draw_figure, draw_migration, figure_title, heatmap_inputs, migration_curves, migration_figure,
    migration_table, migration_title, shown_columns, use_cjk_fonts,
)
from experiments.exp3migrationheadsgemma.patching import result_path
from experiments.exp3migrationheadsgemma.result import PatchingResult, logit_dif

MIGRATION = {
    # (language, target) -> {layer: (mean, std at the source English word, mean, std at the prediction position)}, computed
    # from the stored results; the same values are in the per-layer tables of the research repository's README
    # (e.g. Japanese verb, layer 19: 0.59 and 0.17). Sec 6: verbs migrate "as early as layer 17 and finish ... by layer 23";
    # nouns "move in layers 22 to 25".
    ("japanese", "matrix_verb"): {17: (0.6958, 0.1299, 0.1081, 0.0551), 23: (0.1052, 0.0657, 0.7894, 0.0857)},
    ("korean", "matrix_verb"): {17: (0.6516, 0.1389, 0.0947, 0.0770), 23: (0.0620, 0.0665, 0.8869, 0.0832)},
    ("japanese", "subject_noun"): {22: (0.8234, 0.0783, 0.1573, 0.0692), 25: (0.3372, 0.0754, 0.6072, 0.0802)},
    ("korean", "subject_noun"): {22: (0.8062, 0.1498, 0.1491, 0.1035), 25: (0.1970, 0.1219, 0.7203, 0.1570)},
    ("japanese", "object_noun"): {22: (0.6331, 0.1084, 0.3680, 0.1313), 25: (0.1428, 0.0539, 0.8457, 0.0662)},
    ("korean", "object_noun"): {22: (0.5702, 0.1874, 0.5347, 0.1687), 25: (0.0593, 0.0562, 0.9571, 0.0308)},
}

LABELS = {
    # (language, target) -> (original tokens, counterfactual tokens) under the columns, the last one in the grey column
    ("japanese", "matrix_verb"): (("the", "dog", "chases", "the", "cat", "犬", "が", "猫", "を", "追い"),
                                  ("the", "fox", "watches", "the", "deer", "狐", "は", "鹿", "を", "眺")),
    ("korean", "matrix_verb"): (("the", "dog", "follows", "the", "bird", "개", "는", "새", "를", "따라"),
                                ("the", "cow", "grabs", "the", "crab", "소", "는", "게", "를", "잡")),
    ("japanese", "subject_noun"): (("the", "dog", "chases", "the", "cat", "\\n", "犬"), ("the", "fox", "watches", "the", "deer", "\\n", "狐")),
    ("korean", "subject_noun"): (("the", "dog", "follows", "the", "bird", "\\n", "개"), ("the", "cow", "grabs", "the", "crab", "\\n", "소")),
    ("japanese", "object_noun"): (("the", "dog", "chases", "the", "cat", "犬", "が", "猫"), ("the", "fox", "watches", "the", "deer", "狐", "は", "鹿")),
    ("korean", "object_noun"): (("the", "dog", "follows", "the", "bird", "개", "는", "새"), ("the", "cow", "grabs", "the", "crab", "소", "는", "게")),
}

PAPER_PNG = {
    # (language, target) -> (shape, sha256) of the RGBA pixels of the figure used in the paper:
    # paper_assets/resid_patch/gemma3_4b_it/residual_patching_gemma3_4b_it_english_<language>_predict_<target>_layers.png
    # of the research repository (written 2026-11-30 with matplotlib 3.11.2)
    ("japanese", "matrix_verb"): ((2686, 1525, 4), "4ec8407d02d14f73b76311316a8c9c9c3d2474a57bb22d3e738055b97cd5e9c0"),
    ("japanese", "subject_noun"): ((2686, 1237, 4), "952a62e614f9f639a4b4c7398753de760bcdf1f2c6bd386c6d184b74f6a235c5"),
    ("japanese", "object_noun"): ((2686, 1333, 4), "31c44ff6bf2931a46731af022254d6f9b22e3ed7644d684e8eaebbc43dd355cc"),
    ("korean", "matrix_verb"): ((2685, 1525, 4), "c4b78cd5bb2ee52eeb5d53922a80fe19d10f28036fd3562a5347b5a0d989dc7e"),
    ("korean", "subject_noun"): ((2684, 1237, 4), "65c4f6e3d1fc929e1f2058dfbf4526f9d26074c74dc3f02a02f2840d0ae3d603"),
    ("korean", "object_noun"): ((2685, 1333, 4), "59e9c4e24e89752791267460becbc967a2a7011d000824770504c1afb564ca83"),
}


PAPER_PDF = {
    # (language, target) -> pdf_digest of the PDF next to that PNG, the file the paper includes
    ("japanese", "matrix_verb"): "e1417926d581153a8398064ae429d0dff5037efd987bf78258ace716a5b815a7",
    ("japanese", "subject_noun"): "de84c83a2335a2b4a0b24d538db10b0619e9fc76c4d02bc2da372cf77045d064",
    ("japanese", "object_noun"): "da86a6cec71772e896a9fd33415e5a14bd0598be09dc4867039000e81760612b",
    ("korean", "matrix_verb"): "441666600de20994c22f12a232e84253ded1be7a850cfc9d01ffebca3447b30a",
    ("korean", "subject_noun"): "a69709fae028ff48495013247c41b9f7c1a5200fb7ecba057bb6a965dc28b765",
    ("korean", "object_noun"): "96ff8315e4d88302a5026595883aafbd8ba1208a37562ba4fc359e86691ce877",
}


@pytest.fixture(autouse=True)
def restore_matplotlib_settings():
    """``use_cjk_fonts`` changes the font family for the process; undo it after each test."""
    with matplotlib.rc_context():
        yield


def stored(key: str, target: str) -> PatchingResult:
    return PatchingResult.load(result_path(PATCHING, key, target))


def pixel_digest(path) -> tuple[tuple[int, ...], str]:
    pixels = np.asarray(Image.open(path).convert("RGBA"))
    return pixels.shape, hashlib.sha256(pixels.tobytes()).hexdigest()


def pdf_digest(path) -> str:
    """sha256 over the objects of a matplotlib PDF: streams decompressed, stream lengths and the creation date left out.

    Everything a PDF viewer draws is in these objects (page content, the heat-map image, the embedded fonts); the
    paper's files and a redraw differ only in the creation date.
    """
    digest = hashlib.sha256()
    for number, body in re.findall(rb"(\d+) 0 obj\n(.*?)\nendobj", path.read_bytes(), re.S):
        if body.strip().isdigit():  # the length of a compressed stream
            continue
        stream = re.search(rb"stream\n(.*)\nendstream", body, re.S)
        if stream:
            body = body[:stream.start()] + zlib.decompress(stream.group(1))
        digest.update(number + b"\0" + re.sub(rb"\n/CreationDate \(.*?\)", b"", body) + b"\0")
    return digest.hexdigest()


@pytest.mark.parametrize("key, target", list(MIGRATION))
def test_migration_layers_of_the_paper(key, target):
    """Sec 6 and App. B.3: the layers between which the word leaves its English token and arrives at the prediction position."""
    result = stored(key, target)
    per_pair = logit_dif(result.logits, result.base, result.counterfactual)
    mean, std = per_pair.mean(0), per_pair.std(0)
    source = SOURCE_WORD[target]
    for layer, expected in MIGRATION[key, target].items():
        site = layer + 1  # site 0 is the embedding
        assert (mean[site, source], std[site, source], mean[site, -1], std[site, -1]) == pytest.approx(expected, abs=5e-5)
    early, late = MIGRATION[key, target]
    assert mean[early + 1, source] > 0.5 > mean[late + 1, source] and mean[early + 1, -1] < 0.55 < mean[late + 1, -1]
    assert mean[1 + 14, source] > 0.9 and mean[1 + 14, -1] < 0.05  # layer 14: still at the English token, in all six runs
    assert mean[1 + 30, source] < 0.05 and mean[1 + 30, -1] > 0.95  # layer 30: at the prediction position


def test_verbs_migrate_earlier_than_nouns():
    """At layer 21 the verb is half way; both nouns are still at 0.85 or more on their English token."""
    for key in ("japanese", "korean"):
        at_21 = {target: logit_dif(r.logits, r.base, r.counterfactual).mean(0)[22, SOURCE_WORD[target]]
                 for target in SOURCE_WORD for r in [stored(key, target)]}
        assert at_21["matrix_verb"] < 0.35 and at_21["subject_noun"] > 0.85 and at_21["object_noun"] > 0.85


@pytest.mark.parametrize("key, target", list(LABELS))
def test_heatmap_inputs(key, target):
    result = stored(key, target)
    mean, std, original, counterfactual = heatmap_inputs(result)
    per_pair = logit_dif(result.logits, result.base, result.counterfactual)
    shown = shown_columns(result.kinds)
    assert (original, counterfactual) == LABELS[key, target]
    assert mean.shape == std.shape == (35, len(original) - 1) and shown.sum() == len(original) - 1
    assert np.array_equal(mean, per_pair.mean(0)[:, shown])
    assert np.array_equal(std, np.sqrt(((per_pair - per_pair.mean(0)) ** 2).mean(0))[:, shown]) or \
        np.allclose(std, np.sqrt(((per_pair - per_pair.mean(0)) ** 2).mean(0))[:, shown], atol=1e-7)  # population std, ddof 0
    assert not np.allclose(std, per_pair.std(0, ddof=1)[:, shown]) and not np.allclose(std, per_pair.std(0)[:, shown] / np.sqrt(32))
    assert not np.isnan(mean).any()


def test_shown_columns_keep_the_prediction_position():
    kinds = np.array(["english"] * 5 + ["template"] * 5)
    assert shown_columns(kinds).tolist() == [True] * 5 + [False] * 4 + [True]
    assert shown_columns(np.array(["english"] * 5 + ["template"] * 5 + ["target"] * 2)).tolist() == [True] * 5 + [False] * 5 + [True] * 2
    assert kinds.tolist() == ["english"] * 5 + ["template"] * 5  # the argument is not changed


def test_column_label():
    assert [column_label(token) for token in ("▁dog", "▁새", "を", "\n", "追い", "▁따라")] == ["dog", "새", "を", "\\n", "追い", "따라"]


@pytest.mark.parametrize("key, target, title", [
    ("japanese", "matrix_verb", 'Gemma 3 4B, English → Japanese\nResidual Stream Patching: Predict Head-Final Matrix Verb "眺" vs. "追い"'),
    ("korean", "matrix_verb", 'Gemma 3 4B, English → Korean\nResidual Stream Patching: Predict Head-Final Matrix Verb "잡" vs. "따라"'),
    ("japanese", "subject_noun", 'Gemma 3 4B, English → Japanese\nResidual Stream Patching: Predict Head-Final Subject Noun "狐" vs. "犬"'),
    ("korean", "object_noun", 'Gemma 3 4B, English → Korean\nResidual Stream Patching: Predict Head-Final Object Noun "게" vs. "새"'),
])
def test_figure_title_names_the_counterfactual_token_first(key, target, title):
    assert figure_title(stored(key, target)) == title


def test_original_and_counterfactual_are_the_other_way_round_from_the_captions():
    """Fig 9a's caption says "counterfactual 'chases' vs. original 'watches'"; in the data chases is the original."""
    result = stored("japanese", "matrix_verb")
    assert (str(result.original_english[0]), str(result.counterfactual_english[0])) == ("the dog chases the cat", "the fox watches the deer")
    assert result.base[0, 0] > result.base[0, 1]  # the unpatched original run prefers 追い (chases)
    korean = stored("korean", "matrix_verb")
    assert (str(korean.original_english[0]), str(korean.counterfactual_english[0])) == ("the dog follows the bird", "the cow grabs the crab")


def test_use_cjk_fonts_registers_both_fonts():
    from matplotlib import font_manager
    use_cjk_fonts()
    assert matplotlib.rcParams["font.family"] == ["DejaVu Sans", "Noto Sans JP", "Noto Sans KR"]
    names = {font.name for font in font_manager.fontManager.ttflist}
    assert {"Noto Sans JP", "Noto Sans KR"} <= names


def test_use_cjk_fonts_names_the_missing_file(tmp_path, monkeypatch):
    from experiments.exp3migrationheadsgemma import figures
    monkeypatch.setattr(figures, "FONTS", tmp_path)
    with pytest.raises(FileNotFoundError, match="NotoSansJP-Regular.ttf"):
        use_cjk_fonts()


@pytest.mark.slow
@pytest.mark.skipif(matplotlib.__version__ != "3.11.2", reason="the paper's figures were rendered with matplotlib 3.11.2")
@pytest.mark.parametrize("key, target", list(PAPER_PNG))
def test_drawn_figure_is_pixel_identical_to_the_paper_figure(tmp_path, key, target):
    out = draw_figure(stored(key, target), tmp_path / "figures" / f"{FIGURE_NAMES[key, target]}.png")
    assert pixel_digest(out) == PAPER_PNG[key, target]
    assert out.with_suffix(".pdf").read_bytes().startswith(b"%PDF") and pdf_digest(out.with_suffix(".pdf")) == PAPER_PDF[key, target]
    tracked = FIGURES / out.name  # a redraw leaves the tracked files as they are, byte for byte
    assert out.read_bytes() == tracked.read_bytes() and out.with_suffix(".pdf").read_bytes() == tracked.with_suffix(".pdf").read_bytes()


@pytest.mark.skipif(matplotlib.__version__ != "3.11.2", reason="the paper's figures were rendered with matplotlib 3.11.2")
@pytest.mark.parametrize("key, target", list(PAPER_PNG))
def test_tracked_figure_is_the_paper_figure(key, target):
    """The figures under ``results/figures`` are what ``run_figures.py`` wrote and equal the paper's figures.

    PNG: the same pixels. PDF: the same objects (page content, image, fonts), without the creation date.
    """
    assert pixel_digest(FIGURES / f"{FIGURE_NAMES[key, target]}.png") == PAPER_PNG[key, target]
    assert pdf_digest(FIGURES / f"{FIGURE_NAMES[key, target]}.pdf") == PAPER_PDF[key, target]
    assert b"/CreationDate" not in (FIGURES / f"{FIGURE_NAMES[key, target]}.pdf").read_bytes()


def test_migration_table():
    lines = migration_table(stored("korean", "subject_noun")).splitlines()
    assert lines[:2] == ["| Patch layer | Source token `dog` | Prediction position `\\n` |", "|---|---|---|"]
    assert len(lines) == 2 + 35 and lines[2].startswith("| Embedding | ") and lines[-1].startswith("| Layer 33 | ")
    assert lines[2 + 23] == "| Layer 22 | 0.81 ± 0.15 | 0.15 ± 0.10 |" and lines[2 + 26] == "| Layer 25 | 0.20 ± 0.12 | 0.72 ± 0.16 |"
    assert "-0.00" not in "\n".join(lines)


def language_results(key: str) -> list[PatchingResult]:
    return [stored(key, target) for target in TARGET_TITLES]


@pytest.mark.parametrize("key, target", list(MIGRATION))
def test_migration_curves_are_two_columns_of_the_heat_map_without_the_embedding(key, target):
    result = stored(key, target)
    source, prediction = migration_curves(result)
    per_pair = logit_dif(result.logits, result.base, result.counterfactual)
    assert source.shape == prediction.shape == (32, 34)
    assert np.array_equal(source, per_pair[:, 1:, SOURCE_WORD[target]]) and np.array_equal(prediction, per_pair[:, 1:, -1])
    for layer, (source_mean, _, prediction_mean, _) in MIGRATION[key, target].items():  # column = 0-indexed layer
        assert (source[:, layer].mean(), prediction[:, layer].mean()) == pytest.approx((source_mean, prediction_mean), abs=5e-5)
    low, high = MIGRATION_Y_LIMITS  # no line of the stored results leaves the drawn range
    assert low < min(source.min(), prediction.min()) and max(source.max(), prediction.max()) < high


def test_single_pairs_migrate_gradually():
    """README, "Migration curves": half way, the pairs are near the mean, not split between 0 and 1."""
    source, _ = migration_curves(stored("japanese", "matrix_verb"))
    at_20 = source[:, 20]
    assert f"{at_20.mean():.2f} {at_20.std():.2f}" == "0.50 0.16" and int(((at_20 > 0.2) & (at_20 < 0.8)).sum()) == 31
    assert f"{np.sqrt(at_20.mean() * (1 - at_20.mean())):.2f}" == "0.50"  # the spread of pairs that are all at 0 or at 1


def test_migration_title():
    assert [migration_title(key) for key in MIGRATION_FIGURE_NAMES] == ["Migration in English to Japanese Translation",
                                                                        "Migration in English to Korean Translation"]


@pytest.mark.parametrize("key", list(MIGRATION_FIGURE_NAMES))
def test_migration_figure_axes_title_and_legend(key):
    """LogitDif ticks 0 to 1 in steps of 0.1, one tick per layer 0 to 33, the title on top and the legend under it."""
    from matplotlib import pyplot as plt
    figure = migration_figure(language_results(key))
    try:
        assert [axes.get_title(loc="left") for axes in figure.axes] == ["Subject Noun", "Object Noun", "Matrix Verb"]
        for axes in figure.axes:
            assert axes.get_yticks() == pytest.approx(np.arange(11) / 10) and axes.get_ylim() == MIGRATION_Y_LIMITS
            assert axes.get_xticks().tolist() == list(range(34)) and axes.get_xlim() == (-0.5, 33.5)
            assert (axes.get_ylabel(), axes.get_xlabel()) == ("LogitDif", "Patch Layer")
            labels = axes.get_xticklabels()  # every panel names its layers, not only the bottom one
            assert [label.get_text() for label in labels] == [str(layer) for layer in range(34)]
            assert all(label.get_visible() for label in labels) and axes.xaxis.get_tick_params()["labelbottom"]
        assert figure.get_suptitle() == migration_title(key)
        legend, = figure.legends
        assert [text.get_text() for text in legend.get_texts()] == ["Source Token", "Prediction Position", "Mean of 32 Pairs", "Single Pair"]
        assert [line.get_color() for line in legend.get_lines()[:2]] == ["#257de0", "#ec4647"] == list(MIGRATION_COLOURS.values())
        figure.canvas.draw()  # the legend lies between the title and the top panel
        title_box, legend_box, panel_box = (item.get_window_extent() for item in (figure._suptitle, legend, figure.axes[0].title))
        assert title_box.y0 > legend_box.y1 and legend_box.y0 > panel_box.y1
    finally:
        plt.close(figure)


@pytest.mark.parametrize("key", list(MIGRATION_FIGURE_NAMES))
def test_migration_figure_lines_are_the_pairs_and_their_means(key):
    """Per panel and colour: 32 thin light lines, one per pair, and one thick opaque line through their mean."""
    from matplotlib import pyplot as plt
    results = language_results(key)
    figure = migration_figure(results)
    try:
        for axes, result in zip(figure.axes, results):
            lines = axes.get_lines()
            assert len(lines) == 2 * 32 + 2
            for curves, colour, pairs, mean in zip(migration_curves(result), MIGRATION_COLOURS.values(),
                                                   (lines[:32], lines[32:64]), lines[64:]):
                assert {line.get_color() for line in (*pairs, mean)} == {colour}
                assert np.array_equal(np.stack([line.get_ydata() for line in pairs]), curves)
                assert np.array_equal(mean.get_ydata(), curves.mean(0)) and mean.get_xdata().tolist() == list(range(34))
                assert all(line.get_linewidth() < mean.get_linewidth() and line.get_alpha() < 0.5 for line in pairs)
                assert mean.get_alpha() is None and mean.get_linestyle() == "-" and mean.get_zorder() > pairs[0].get_zorder()
    finally:
        plt.close(figure)


def test_migration_figure_has_a_panel_per_result_and_takes_one_language(make_result):
    from matplotlib import pyplot as plt
    figure = migration_figure([make_result("matrix_verb"), make_result("subject_noun")])  # 3 pairs, embedding and 3 layers
    try:
        assert [axes.get_title(loc="left") for axes in figure.axes] == ["Matrix Verb", "Subject Noun"]
        assert figure.axes[0].get_xticks().tolist() == [0, 1, 2] and len(figure.axes[0].get_lines()) == 2 * 3 + 2
        assert figure.legends[0].get_texts()[2].get_text() == "Mean of 3 Pairs"
    finally:
        plt.close(figure)
    with pytest.raises(AssertionError):
        migration_figure([stored("japanese", "matrix_verb"), stored("korean", "matrix_verb")])
    with pytest.raises(AssertionError):
        migration_figure([])


@pytest.mark.slow
@pytest.mark.skipif(matplotlib.__version__ != "3.11.2", reason="the tracked figures were rendered with matplotlib 3.11.2")
@pytest.mark.parametrize("key", list(MIGRATION_FIGURE_NAMES))
def test_tracked_migration_figure_is_a_redraw(tmp_path, key):
    """A redraw leaves the tracked migration-curve figures as they are, byte for byte."""
    out = draw_migration(language_results(key), tmp_path / "figures" / f"{MIGRATION_FIGURE_NAMES[key]}.png")
    tracked = FIGURES / out.name
    assert out.read_bytes() == tracked.read_bytes() and out.with_suffix(".pdf").read_bytes() == tracked.with_suffix(".pdf").read_bytes()
    assert out.with_suffix(".pdf").read_bytes().startswith(b"%PDF") and b"/CreationDate" not in tracked.with_suffix(".pdf").read_bytes()


@pytest.mark.slow
def test_run_figures_writes_every_figure_and_the_summary(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(run_figures, "FIGURES", tmp_path)
    run_figures.main([])
    names = sorted(path.name for path in tmp_path.iterdir())
    assert names == sorted([f"{name}.{suffix}" for name in (*FIGURE_NAMES.values(), *MIGRATION_FIGURE_NAMES.values())
                            for suffix in ("png", "pdf")] + ["migration_by_layer.md"])
    summary = (tmp_path / "migration_by_layer.md").read_text()
    assert summary == (FIGURES / "migration_by_layer.md").read_text()  # the tracked summary is up to date
    assert summary.count("\n## ") == 6 and "## fig9a_japanese_matrix_verb: Japanese, matrix verb, 32 pairs" in summary
    assert "| Layer 17 | 0.70 ± 0.13 | 0.11 ± 0.06 |" in summary and "| Layer 23 | 0.11 ± 0.07 | 0.79 ± 0.09 |" in summary
    assert capsys.readouterr().out.count(".png") == 8


def test_run_figures_smoke_draws_what_exists(tmp_path, monkeypatch, capsys, make_result):
    """``--smoke`` reads the trial results, skips the figures whose result is missing, and leaves ``results/`` alone."""
    monkeypatch.setattr(run_figures, "SMOKE", tmp_path)
    monkeypatch.setattr(run_figures, "FIGURES", tmp_path / "must_not_be_written")
    make_result("matrix_verb").save(result_path(tmp_path / "patching", "japanese", "matrix_verb"))
    make_result("subject_noun").save(result_path(tmp_path / "patching", "japanese", "subject_noun"))
    run_figures.main(["--smoke"])
    names = sorted(path.name for path in (tmp_path / "figures").iterdir())
    assert names == ["fig10a_japanese_matrix_subject.pdf", "fig10a_japanese_matrix_subject.png", "fig9a_japanese_matrix_verb.pdf",
                     "fig9a_japanese_matrix_verb.png", "migration_by_layer.md", "migration_curves_japanese.pdf",
                     "migration_curves_japanese.png"]
    printed = capsys.readouterr().out
    assert printed.count("skipped fig") == 4 and "skipped fig9b_korean_matrix_verb" in printed
    assert "skipped migration_curves_korean: no result of Korean" in printed and "skipped migration_curves_japanese" not in printed
    summary = (tmp_path / "figures" / "migration_by_layer.md").read_text()
    assert "## fig9a_japanese_matrix_verb: Japanese, matrix verb, 3 pairs" in summary and "| Layer 2 | 0.00 ± 0.00 | 1.00 ± 0.00 |" in summary
    assert not (tmp_path / "must_not_be_written").exists()


def test_run_figures_without_smoke_needs_every_result(tmp_path, monkeypatch):
    monkeypatch.setattr(run_figures, "PATCHING", tmp_path)
    monkeypatch.setattr(run_figures, "FIGURES", tmp_path / "figures")
    with pytest.raises(FileNotFoundError):
        run_figures.main([])
