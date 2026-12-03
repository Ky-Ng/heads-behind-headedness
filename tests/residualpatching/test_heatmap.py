"""The shared heat map of Figs 4, 9, 10, 11 (``residualpatching.heatmap``): constants, layout rules, and the picture itself.

The picture is pinned twice: by sha256 digests of the PNG's RGBA pixels, and by sha256 digests of the PDF's objects
(streams decompressed, creation date left out). The reference digests were obtained by calling the research code's
drawing function (``paper_heatmap`` of the original repository, which the paper's figures were made with) on the same
synthetic input, with matplotlib 3.11.2. Text rendering depends on the matplotlib version, so the digest tests are
skipped under any other version.
"""

from __future__ import annotations

import hashlib
import re
import zlib
from pathlib import Path

import matplotlib
import numpy as np
import pytest
from PIL import Image

from residualpatching import heatmap
from residualpatching.heatmap import cell_text, draw_heatmap, figure_size

N_SITES, N_POSITIONS = 5, 12
ROWS = ("Embedding", "Layer 0", "Layer 1", "Layer 2", "Layer 3")
SEQUENCE_ORIGINAL = ("<bos>", *(f"o{q}" for q in range(1, N_POSITIONS)))
SEQUENCE_COUNTERFACTUAL = ("<bos>", *(f"c{q}" for q in range(1, N_POSITIONS)))

REFERENCE_DIGESTS = {
    # (prediction position, title) -> (PNG height, width, channels), sha256 of the RGBA pixels of the original drawing
    # function called as paper_heatmap(grid, std, og[1:], cf[1:], p, path, ROWS, title), grid and std NaN after p
    (8, "Predict Head-Final Verb"): ((704, 1614, 4), "9eace5664fd7f8b65bcc17621c63370136b931f332ee0c7e057d9f4ff422a29b"),
    (11, "Predict Head-Final Verb"): ((704, 1614, 4), "8efb2a77e0fdee0298f25dc0526595e2fb2ed808507b9e9d03ffea4f8f0925d8"),
    (3, None): ((677, 1614, 4), "dd266cd1c0f9038455b1625d9f55051af20fcb33581191fc0e7872300683fd31"),
}

REFERENCE_PDF_DIGESTS = {
    # the same three calls of the original drawing function -> pdf_digest of the PDF it wrote next to the PNG
    (8, "Predict Head-Final Verb"): "f4f2597be9704e27df60dd90b67e0fbce94a5714296463f861f37598c1231732",
    (11, "Predict Head-Final Verb"): "e16bf614c198fce4ad99943c7fb6ab6f63a45e12d6c0461064e26cc8e70791a0",
    (3, None): "8228e1707e04cdcb86c090a8afd59f4c1bfa2ce6d5115719e327343a5a1e3272",
}

needs_reference_matplotlib = pytest.mark.skipif(matplotlib.__version__ != "3.11.2",
                                                reason="reference pixels were rendered with matplotlib 3.11.2")


@pytest.fixture(autouse=True)
def default_fonts():
    """Draw with matplotlib's default settings, whatever an earlier test set (the Gemma figures register CJK fonts)."""
    with matplotlib.rc_context():
        matplotlib.rcdefaults()
        yield


def toy_grid() -> tuple[np.ndarray, np.ndarray]:
    """A synthetic ``[site, position]`` mean and spread over a 12-token sequence with ``<bos>`` at position 0."""
    grid = np.array([[((3 * s + 7 * q) % 11) / 10 - 0.02 for q in range(N_POSITIONS)] for s in range(N_SITES)])
    spread = np.array([[((s + 2 * q) % 5) * 0.004 for q in range(N_POSITIONS)] for s in range(N_SITES)])
    return grid, spread


def pixels(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGBA"))


def pdf_digest(path: Path) -> str:
    """sha256 over the objects of a matplotlib PDF: streams decompressed, stream lengths and the creation date left out."""
    digest = hashlib.sha256()
    for number, body in re.findall(rb"(\d+) 0 obj\n(.*?)\nendobj", path.read_bytes(), re.S):
        if body.strip().isdigit():  # the length of a compressed stream
            continue
        stream = re.search(rb"stream\n(.*)\nendstream", body, re.S)
        if stream:
            body = body[:stream.start()] + zlib.decompress(stream.group(1))
        digest.update(number + b"\0" + re.sub(rb"\n/CreationDate \(.*?\)", b"", body) + b"\0")
    return digest.hexdigest()


def test_constants():
    assert heatmap.COLOURS == ("#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#2a78d6", "#1c5cab", "#104281", "#0d366b")
    assert heatmap.GREY == "#f0efec"
    assert heatmap.SPREAD_SHOWN_FROM == 0.005 and heatmap.WHITE_TEXT_ABOVE == 0.55
    assert heatmap.COLOUR_BAR_LABEL == "LogDif" and heatmap.PNG_DPI == 200


def test_figure_size_rule():
    assert figure_size(5, 11) == pytest.approx((0.62 * 11 + 1.6, 0.42 * 5 + 1.2))
    assert figure_size(35, 10) == pytest.approx((7.8, 15.9))


@pytest.mark.parametrize("value, text", [(0.0, "0.00"), (1.0, "1.00"), (0.825, "0.82"), (0.8251, "0.83"), (-0.0049, "0.00"),
                                         (-0.005, "-0.01"), (-0.02, "-0.02"), (1.004, "1.00")])
def test_cell_text_never_prints_a_negative_zero(value, text):
    assert cell_text(value) == text


@needs_reference_matplotlib
@pytest.mark.parametrize("prediction, title", list(REFERENCE_DIGESTS))
def test_same_picture_as_the_original_function_for_the_toy_call(tmp_path, prediction, title):
    """The call documented for the toy figures: ``<bos>`` left out, values up to the prediction position, all labels."""
    grid, spread = toy_grid()
    out = draw_heatmap(grid[:, 1:prediction + 1], spread[:, 1:prediction + 1], SEQUENCE_ORIGINAL[1:], SEQUENCE_COUNTERFACTUAL[1:],
                       tmp_path / "toy.png", ROWS, title)
    image = pixels(out)
    assert (image.shape, hashlib.sha256(image.tobytes()).hexdigest()) == REFERENCE_DIGESTS[prediction, title]
    assert out.with_suffix(".pdf").read_bytes().startswith(b"%PDF")
    assert pdf_digest(out.with_suffix(".pdf")) == REFERENCE_PDF_DIGESTS[prediction, title]  # the hidden image included


def test_drawing_twice_gives_the_same_files(tmp_path):
    """The PDF carries no creation date, so a redraw does not change a tracked figure."""
    grid, spread = toy_grid()
    first, second = (draw_heatmap(grid[:, 1:9], spread[:, 1:9], SEQUENCE_ORIGINAL[1:], SEQUENCE_COUNTERFACTUAL[1:],
                                  tmp_path / f"{name}.png", ROWS, "Title") for name in ("first", "second"))
    assert first.read_bytes() == second.read_bytes()
    assert first.with_suffix(".pdf").read_bytes() == second.with_suffix(".pdf").read_bytes()
    assert b"/CreationDate" not in first.with_suffix(".pdf").read_bytes()


def test_values_must_be_finite(tmp_path):
    """A NaN among the patched columns is refused instead of being drawn as a blank cell that prints ``nan``."""
    values, spread = np.full((2, 3), 0.5), np.zeros((2, 3))
    for broken in (np.nan, np.inf):
        bad = values.copy()
        bad[1, 2] = broken
        with pytest.raises(AssertionError, match="finite"):
            draw_heatmap(bad, spread, "abcd", "wxyz", tmp_path / "x.png", ROWS[:2])
        with pytest.raises(AssertionError, match="finite"):
            draw_heatmap(values, bad, "abcd", "wxyz", tmp_path / "x.png", ROWS[:2])
    assert not (tmp_path / "x.png").exists()


def grey_band_width(image: np.ndarray) -> int:
    """Number of pixel columns that are mostly the grey of the band."""
    grey = np.array([int(heatmap.GREY[i:i + 2], 16) for i in (1, 3, 5)] + [255], dtype=np.uint8)
    columns = np.flatnonzero((image == grey).all(-1).sum(0) > image.shape[0] // 3)
    assert len(columns) == 0 or np.all(np.diff(columns) == 1), "the band is one block of columns"
    return len(columns)


def test_columns_after_the_prediction_position_are_labels_under_a_grey_band(tmp_path):
    """Only the patched columns are passed as values; every further label is one grey column."""
    grid, spread = toy_grid()
    widths = {}
    for n_patched in (11, 8, 6):  # 0, 3 and 5 grey columns of 11
        out = draw_heatmap(grid[:, 1:n_patched + 1], spread[:, 1:n_patched + 1], SEQUENCE_ORIGINAL[1:], SEQUENCE_COUNTERFACTUAL[1:],
                           tmp_path / f"{n_patched}.png", ROWS)
        widths[n_patched] = grey_band_width(pixels(out))
    assert widths[11] <= 2  # no grey column: at most the band's edge line
    assert widths[8] > 300 and widths[6] / widths[8] == pytest.approx(5 / 3, abs=0.02)


def test_spread_is_printed_only_from_the_threshold(tmp_path):
    """A spread below 0.005 leaves the cell with its mean alone, so two such figures are the same picture."""
    values = np.full((2, 3), 0.25)
    quiet = pixels(draw_heatmap(values, np.zeros((2, 3)), "abc", "xyz", tmp_path / "quiet.png", ROWS[:2]))
    below = pixels(draw_heatmap(values, np.full((2, 3), 0.0049), "abc", "xyz", tmp_path / "below.png", ROWS[:2]))
    above = pixels(draw_heatmap(values, np.full((2, 3), 0.005), "abc", "xyz", tmp_path / "above.png", ROWS[:2]))
    assert np.array_equal(quiet, below) and quiet.shape == above.shape and not np.array_equal(quiet, above)


def test_shapes_are_checked(tmp_path):
    values, spread = np.zeros((2, 3)), np.zeros((2, 3))
    with pytest.raises(AssertionError):
        draw_heatmap(values, spread, "ab", "ab", tmp_path / "x.png", ROWS[:2])  # fewer labels than value columns
    with pytest.raises(AssertionError):
        draw_heatmap(values, spread, "abc", "abcd", tmp_path / "x.png", ROWS[:2])  # label lines of different length
    with pytest.raises(AssertionError):
        draw_heatmap(values, spread, "abc", "abc", tmp_path / "x.png", ROWS[:3])  # one row label too many
    with pytest.raises(AssertionError):
        draw_heatmap(values, np.zeros((2, 2)), "abc", "abc", tmp_path / "x.png", ROWS[:2])  # spread of another shape
