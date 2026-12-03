"""The two-panel attention figure of Fig 7 (``attentionvis.figure``): constants, the lines and their levels, the picture.

The picture is pinned by sha256 digests of the PNG's RGBA pixels. The reference digests, and the reference lines and
levels, were obtained by calling the research code's functions (``figure``, ``edges`` and ``levels`` of
``paper_l1h0.py`` in the original repository, which the paper's panels were made with) on the same synthetic
pattern, with matplotlib 3.11.2. Text rendering depends on the matplotlib version, so the digest tests are skipped
under any other version.
"""

from __future__ import annotations

import hashlib
from itertools import combinations
from pathlib import Path

import matplotlib
import numpy as np
import pytest
from PIL import Image

from attentionvis import figure
from attentionvis.figure import draw_attention, edges, levels, panel_widths

WORDS = ("<bos>", "the", "dog", "which", "sleeps")
CLASSES = ("", "det", "noun", "rel", "verb")

REFERENCE_DIGESTS = {
    # panel gap -> (PNG height, width, channels), sha256 of the RGBA pixels of the research code's figure of toy_attention();
    # for 0.24 the research code's one-off script of Fig 7a was followed: plt.subplots patched to pass wspace=0.24
    0.12: ((422, 1038, 4), "ce7536003c47802a273db908c2d72ade4d321a9af095396411e1ad9c39d53b53"),
    0.24: ((408, 1038, 4), "144ce115dcdfab445f1f182a21caf5d05f0c85a990f18394ba0ab9095d0c88a3"),
}

REFERENCE_LEVELS = (
    # spans (query, key) -> levels of the research code
    (((1, 0), (2, 0), (3, 0)), [1, 2, 3]),
    (((2, 1), (4, 3), (4, 0)), [1, 1, 2]),
    (((3, 1), (2, 0), (5, 2), (5, 5), (4, 4)), [2, 1, 1, 0, 0]),
    ((), []),
    (((1, 1),), [0]),
    (tuple((query, key) for query in range(1, 7) for key in range(query + 1)),
     [1, 0, 2, 1, 0, 4, 3, 1, 0, 7, 5, 2, 1, 0, 10, 8, 6, 3, 1, 0, 12, 11, 9, 4, 2, 1, 0]),
)

needs_reference_matplotlib = pytest.mark.skipif(matplotlib.__version__ != "3.11.2",
                                                reason="reference pixels were rendered with matplotlib 3.11.2")


@pytest.fixture(autouse=True)
def default_fonts():
    """Draw with matplotlib's default settings, whatever an earlier test set (the Gemma figures register CJK fonts)."""
    with matplotlib.rc_context():
        matplotlib.rcdefaults()
        yield


def toy_attention() -> np.ndarray:
    """A synthetic pattern over five tokens whose values are exact in half precision; one value is below the threshold."""
    attention = np.zeros((5, 5))
    attention[0, 0] = 1.0
    attention[1, :2] = [0.75, 0.25]
    attention[2, :3] = [0.5, 0.015625, 0.484375]
    attention[3, :4] = [0.03125, 0.0, 0.96875, 0.0]
    attention[4, :5] = [0.125, 0.125, 0.25, 0.25, 0.25]
    return attention


def pixels(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGBA"))


def test_constants():
    assert figure.MIN_ATTENTION == 0.02
    assert figure.MAX_LINE_WIDTH == 4.0
    assert figure.BLUE == "#2a78d6"
    assert figure.COLOURS == ("#ffffff", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#2a78d6", "#1c5cab", "#104281", "#0d366b")
    assert (figure.TEXT, figure.SECONDARY, figure.RULE) == ("#0b0b0b", "#52514e", "#d9d8d3")
    assert figure.PANEL_GAP == 0.12
    assert figure.PNG_DPI == 200


def test_matrix_palette_is_the_heat_map_palette_with_white_in_front():
    from residualpatching.heatmap import COLOURS

    assert figure.COLOURS == ("#ffffff", *COLOURS)
    assert figure.BLUE in COLOURS


def test_edges_of_the_toy_pattern_equal_the_research_code():
    assert edges(toy_attention()) == [(1, 0, 0.75), (1, 1, 0.25), (2, 0, 0.5), (2, 2, 0.484375), (3, 0, 0.03125), (3, 2, 0.96875),
                                      (4, 0, 0.125), (4, 1, 0.125), (4, 2, 0.25), (4, 3, 0.25), (4, 4, 0.25)]


def test_edges_threshold_and_scope():
    attention = np.array([[1.0, 0.0, 0.0], [0.98, 0.02, 0.0], [0.0199, 0.5, 0.4801]])
    assert edges(attention) == [(1, 0, 0.98), (1, 1, 0.02), (2, 1, 0.5), (2, 2, 0.4801)]  # 0.02 is drawn, 0.0199 is not
    above_diagonal = np.full((3, 3), 0.5)
    assert all(query >= 1 and key <= query for query, key, _ in edges(above_diagonal))  # <bos> is no query; no later keys
    assert all(isinstance(value, float) for _, _, value in edges(above_diagonal))


@pytest.mark.parametrize("spans, expected", REFERENCE_LEVELS)
def test_levels_equal_the_research_code(spans, expected):
    assert levels(spans) == expected


def test_levels_of_the_toy_pattern_equal_the_research_code():
    assert levels([(query, key) for query, key, _ in edges(toy_attention())]) == [1, 0, 2, 0, 3, 1, 5, 4, 2, 1, 0]


def test_lines_over_a_shared_stretch_never_share_a_level():
    spans = [(query, key) for query in range(1, 9) for key in range(query + 1) if (3 * query + 5 * key) % 4]
    placed = [(span, level) for span, level in zip(spans, levels(spans)) if span[0] != span[1]]
    assert all(level == 0 for span, level in zip(spans, levels(spans)) if span[0] == span[1])
    assert all(level >= 1 for _, level in placed)
    for ((query_a, key_a), level_a), ((query_b, key_b), level_b) in combinations(placed, 2):
        if key_a < query_b and key_b < query_a:  # the two stretches overlap
            assert level_a != level_b


def test_panel_widths():
    assert panel_widths(6) == (1.2 + 0.175 * 6, 0.72 * 6)
    assert panel_widths(11) == pytest.approx((3.125, 7.92))


def test_draw_attention_writes_png_and_pdf(tmp_path):
    out = draw_attention(toy_attention(), WORDS, CLASSES, tmp_path / "toy.png")
    assert out == tmp_path / "toy.png" and out.stat().st_size > 0
    assert out.with_suffix(".pdf").read_bytes().startswith(b"%PDF")
    assert sorted(path.name for path in tmp_path.iterdir()) == ["toy.pdf", "toy.png"]


def test_drawing_twice_gives_the_same_files(tmp_path):
    """The PDF carries no creation date, so a redraw does not change a tracked figure."""
    first, second = (draw_attention(toy_attention(), WORDS, CLASSES, tmp_path / f"{name}.png") for name in ("first", "second"))
    assert first.read_bytes() == second.read_bytes()
    assert first.with_suffix(".pdf").read_bytes() == second.with_suffix(".pdf").read_bytes()
    assert b"/CreationDate" not in first.with_suffix(".pdf").read_bytes()


def test_draw_attention_checks_its_inputs(tmp_path):
    with pytest.raises(AssertionError):
        draw_attention(toy_attention(), WORDS[:-1], CLASSES, tmp_path / "toy.png")
    with pytest.raises(AssertionError):
        draw_attention(toy_attention()[:, :4], WORDS, CLASSES, tmp_path / "toy.png")
    with pytest.raises(FileNotFoundError):
        draw_attention(toy_attention(), WORDS, CLASSES, tmp_path / "missing" / "toy.png")


@needs_reference_matplotlib
@pytest.mark.parametrize("panel_gap", sorted(REFERENCE_DIGESTS))
def test_picture_equals_the_research_code(tmp_path, panel_gap):
    shape, digest = REFERENCE_DIGESTS[panel_gap]
    image = pixels(draw_attention(toy_attention(), WORDS, CLASSES, tmp_path / "toy.png", panel_gap))
    assert image.shape == shape
    assert hashlib.sha256(image.tobytes()).hexdigest() == digest


@needs_reference_matplotlib
def test_default_panel_gap_and_ignored_cells(tmp_path):
    reference = pixels(draw_attention(toy_attention(), WORDS, CLASSES, tmp_path / "reference.png"))
    assert hashlib.sha256(reference.tobytes()).hexdigest() == REFERENCE_DIGESTS[figure.PANEL_GAP][1]
    # the <bos> row and the cells above the diagonal are not drawn
    changed = toy_attention()
    changed[0] = 0.5
    changed[np.triu_indices(5, 1)] = 0.7
    assert np.array_equal(pixels(draw_attention(changed, WORDS, CLASSES, tmp_path / "changed.png")), reference)
