"""Fig 7a-c (``run_fig7_attention.py``): the attention values, the tracked panels, and the pictures.

Reference values come from the research repository. Its three one-off scripts that drew the paper's panels
(``dog_this_cat.py``, ``cat_snake_fox.py``, ``dog_birds_cat.py``, entry F038) were run with its own interpreter on the
seed-42 checkpoint at step 75,000:

- ``REFERENCE`` is the output of its ``english_quadrant`` (layer 1, head 0) for each sentence, printed with five
  significant digits. The research code stored attention in half precision; five digits identify a half-precision
  number, so ``np.float16`` of these values is the stored pattern bit for bit.
- ``PAPER_PNG`` are the shapes and sha256 digests of the RGBA pixels of the panels used in the paper
  (``paper_assets/attention_l1h0/attention_l1h0_s42_{F002_dog_this_cat,F031_cat_snake_fox,F038_dog_birds_cat}.png``,
  written 2026-11-22 and 2026-11-30 with matplotlib 3.11.2). Re-running the one-off scripts reproduced those files
  byte for byte.
"""

from __future__ import annotations

import hashlib
import re
import subprocess
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pytest
import torch
from PIL import Image

from attentionvis.figure import draw_attention
from attentionvis.labels import word_classes
from attentionvis.patterns import collect, head_initial_attention, load_eager
from experiments.exp2anchortokenhead import run_fig7_attention
from experiments.exp2anchortokenhead.config import FIG7_PANELS, HEAD, LAYER, RESULTS
from experiments.exp2anchortokenhead.run_fig7_attention import main
from experiments.exp2anchortokenhead.tables import attention_table
from grammar.frames import frame
from grammar.linearise import realise
from grammar.vocab import sequence

REPOSITORY = Path(run_fig7_attention.__file__).resolve().parents[2]
COMMAND = "uv run python experiments/exp2anchortokenhead/run_fig7_attention.py"

REFERENCE = {
    # panel name -> attention of layer 1 head 0, one row per head-initial word (query), columns <bos> and the head-initial words
    "fig7a_dog_this_cat": (
        (0.92139, 0.078491, 0.0, 0.0, 0.0, 0.0),
        (0.94385, 0.010559, 0.045502, 0.0, 0.0, 0.0),
        (0.0063744, 0.002533, 0.00028467, 0.99072, 0.0, 0.0),
        (0.0026379, 0.0021496, 0.00094366, 0.97217, 0.021866, 0.0),
        (0.00022388, 7.5221e-05, 6.6638e-05, 0.93896, 0.011887, 0.048615),
    ),
    "fig7b_cat_snake_fox": (
        (0.95215, 0.048065, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        (0.037048, 0.0039177, 0.95898, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        (0.015854, 0.00049877, 0.96387, 0.019608, 0.0, 0.0, 0.0, 0.0, 0.0),
        (0.0093613, 0.0015097, 0.97021, 0.015747, 0.0032673, 0.0, 0.0, 0.0, 0.0),
        (0.0010233, 0.00018382, 0.027206, 0.0042191, 0.00024819, 0.96729, 0.0, 0.0, 0.0),
        (0.00048685, 1.8895e-05, 0.024734, 0.00074863, 4.1366e-05, 0.97217, 0.0017796, 0.0, 0.0),
        (0.00023067, 5.9545e-05, 0.024796, 0.00047922, 0.00021791, 0.97119, 0.0012112, 0.0016794, 0.0),
        (1.0729e-05, 2.9206e-06, 0.00029945, 7.987e-06, 1.2577e-05, 0.00092316, 1.1921e-06, 5.0426e-05, 0.99854),
    ),
    "fig7c_dog_birds_cat": (
        (0.92139, 0.078491, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        (0.94385, 0.010559, 0.045502, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        (0.018555, 0.00039268, 0.0018015, 0.979, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        (0.0039368, 0.00012195, 0.0017729, 0.99365, 0.00072718, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        (0.001193, 8.6486e-05, 0.0005002, 0.067261, 0.00079918, 0.93018, 0.0, 0.0, 0.0, 0.0, 0.0),
        (0.00098801, 0.00022101, 0.00052404, 0.10736, 0.00071669, 0.87646, 0.013908, 0.0, 0.0, 0.0, 0.0),
        (0.0086594, 0.0040627, 0.00062609, 0.81201, 5.6922e-05, 0.16052, 0.00014913, 0.014061, 0.0, 0.0, 0.0),
        (0.00048232, 0.00089455, 2.4438e-05, 0.010361, 2.3842e-07, 4.9531e-05, 5.9605e-08, 3.0756e-05, 0.98828, 0.0, 0.0),
        (0.00103, 0.001605, 0.000741, 0.0066986, 6.9976e-05, 0.0019093, 0.00012279, 0.0079041, 0.93604, 0.043915, 0.0),
        (5.5432e-06, 4.8876e-06, 2.6822e-06, 0.0004108, 5.9605e-08, 1.6987e-05, 5.9605e-08, 3.1412e-05, 0.9248, 0.013802, 0.061005),
    ),
}

PAPER_PNG = {
    # panel name -> (PNG height, width, channels), sha256 of the RGBA pixels of the paper's panel
    "fig7a_dog_this_cat": ((403, 1181, 4), "b608fc6e4d3fde98240fe91a891b7836680af3ba9d6c558aba0a276ccead2ecb"),
    "fig7b_cat_snake_fox": ((520, 1622, 4), "d11f9cd0232c21d63f7f7ba662621e865b656de2051c94b9b0922a12df0f1e05"),
    "fig7c_dog_birds_cat": ((547, 1875, 4), "a6791c072f92793110e72ba4df3787215167a6335f112c77cba716657a9cbfaa"),
}

ANCHORS = {
    # panel name -> for each head-initial word, the position of its anchor token (Sec 5, "Setup"): <bos> (0) for the matrix
    # subject, the matrix verb for itself and the matrix object, the relativizer that opens its clause for a word of a
    # relative clause; and the smallest attention any word of the panel pays to its anchor, at two decimals
    "fig7a_dog_this_cat": ((0, 0, 3, 3, 3), 0.92),
    "fig7b_cat_snake_fox": ((0, 2, 2, 2, 5, 5, 5, 8), 0.95),
    "fig7c_dog_birds_cat": ((0, 0, 3, 3, 5, 5, 3, 8, 8, 8), 0.81),
}

MAX_DIFFERENCE = 1e-3
"""Tolerance on attention values computed here against ``REFERENCE``: two units of half precision near 1. On the
machine the reference was taken on the values were equal bit for bit; float32 kernels of other machines differ in the last digits."""


@pytest.fixture(autouse=True)
def default_fonts():
    """Draw with matplotlib's default settings, whatever an earlier test set (the Gemma figures register CJK fonts)."""
    with matplotlib.rc_context():
        matplotlib.rcdefaults()
        yield


@pytest.fixture(scope="module")
def written(checkpoint: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Folder the runner wrote into, from the paper's checkpoint."""
    out = tmp_path_factory.mktemp("fig7")
    main(["--checkpoint", str(checkpoint), "--out", str(out)])
    return out


def reference(name: str) -> np.ndarray:
    """The reference matrix of a panel as the runner passes it on: square, the ``<bos>`` row on top, from half precision."""
    rows = np.array(REFERENCE[name], np.float16).astype(np.float64)
    bos = np.zeros((1, rows.shape[1]))
    bos[0, 0] = 1.0
    return np.concatenate([bos, rows])


def panel_inputs(panel) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Full token sequence, the tokens shown, and their word classes."""
    pair = realise(frame(panel.frame_id).clause, panel.lexicalisation)
    return tuple(sequence(pair.head_initial, pair.head_final)), ("<bos>", *pair.head_initial), word_classes(pair)


def pixels(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGBA"))


def digest(image: np.ndarray) -> tuple[tuple[int, ...], str]:
    return image.shape, hashlib.sha256(image.tobytes()).hexdigest()


def numbers(text: str) -> np.ndarray:
    """Every two-decimal number of a Markdown file."""
    return np.array([float(match) for match in re.findall(r"\d\.\d\d", text)])


def test_the_head_is_layer_1_head_0():
    assert (LAYER, HEAD) == (1, 0)


def test_docstring_opens_with_the_command():
    lines = run_fig7_attention.__doc__.splitlines()
    assert lines[0].startswith("Draw Fig 7a-c (Sec 5)") and "CPU" in lines[0]
    assert lines[2].strip() == COMMAND
    for panel in FIG7_PANELS:
        assert f"results/{panel.name} " in run_fig7_attention.__doc__


def test_script_runs_by_path():
    done = subprocess.run([sys.executable, "experiments/exp2anchortokenhead/run_fig7_attention.py", "--help"], cwd=REPOSITORY,
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert COMMAND in done.stdout and "--checkpoint" in done.stdout and "--out" in done.stdout


def test_attention_table():
    table = attention_table(reference("fig7a_dog_this_cat"), ("<bos>", "the", "dog", "chases", "this", "cat"))
    assert table == [
        "| Query | `<bos>` | `the` | `dog` | `chases` | `this` | `cat` |",
        "|---|---|---|---|---|---|---|",
        "| `the` | 0.92 | 0.08 |  |  |  |  |",
        "| `dog` | 0.94 | 0.01 | 0.05 |  |  |  |",
        "| `chases` | 0.01 | 0.00 | 0.00 | 0.99 |  |  |",
        "| `this` | 0.00 | 0.00 | 0.00 | 0.97 | 0.02 |  |",
        "| `cat` | 0.00 | 0.00 | 0.00 | 0.94 | 0.01 | 0.05 |",
    ]


@pytest.mark.parametrize("panel", FIG7_PANELS, ids=lambda panel: panel.name)
def test_reference_rows_are_distributions_over_earlier_tokens(panel):
    attention = reference(panel.name)
    _, words, classes = panel_inputs(panel)
    assert attention.shape == (len(words), len(words)) == (len(classes), len(classes))
    assert np.allclose(attention.sum(1), 1, atol=2e-3)
    assert np.triu(attention, 1).max() == 0


@pytest.mark.parametrize("panel", FIG7_PANELS, ids=lambda panel: panel.name)
def test_each_token_attends_to_its_anchor_token(panel):
    """Sec 5, "Setup": "Each token attends to its corresponding anchor token"."""
    attention = reference(panel.name)
    anchors, weakest = ANCHORS[panel.name]
    assert tuple(attention[1:].argmax(1)) == anchors
    to_anchor = attention[np.arange(1, len(attention)), anchors]
    assert round(float(to_anchor.min()), 2) == weakest


def test_fig7c_see_attends_to_which_not_to_the_nearest_relativizer():
    """Fig 7c: "the verb 'sees' attends to its relativizer anchor token 'which' and not the nearest relativizer ... 'who'"."""
    _, words, _ = panel_inputs(FIG7_PANELS[2])
    attention = reference("fig7c_dog_birds_cat")
    see, which, who = words.index("see"), words.index("which"), words.index("who")
    assert which < who < see
    assert round(float(attention[see, which]), 2) == 0.81
    assert round(float(attention[see, who]), 2) == 0.16
    # the words of the inner clause "who fly" attend to "who"
    assert round(float(attention[words.index("fly"), who]), 2) == 0.88
    assert round(float(attention[who, who]), 2) == 0.93


@pytest.mark.parametrize("panel", FIG7_PANELS, ids=lambda panel: panel.name)
def test_tracked_panels_are_the_papers(panel):
    png = RESULTS / f"{panel.name}.png"
    assert digest(pixels(png)) == PAPER_PNG[panel.name]
    pdf = png.with_suffix(".pdf").read_bytes()
    assert pdf.startswith(b"%PDF") and b"/CreationDate" not in pdf  # no date: a rerun does not change the tracked file


def test_tracked_table_holds_the_reference_values():
    text = (RESULTS / "fig7_attention.md").read_text()
    assert text.startswith("# Fig 7: attention of the Anchor Token Head (layer 1, head 0)\n")
    for panel in FIG7_PANELS:
        _, words, _ = panel_inputs(panel)
        assert f"## {panel.name}: frame {panel.frame_id}, " in text
        assert f"Head-initial: `{' '.join(words[1:])}`." in text
        assert "\n".join(attention_table(reference(panel.name), words)) in text
    assert "## fig7a_dog_this_cat: frame F002, construction (0,0), in the training mixture" in text
    assert "## fig7b_cat_snake_fox: frame F031, construction intransitive (2), in the training mixture" in text
    assert "## fig7c_dog_birds_cat: frame F038, construction (2,0), held out from training" in text
    assert text.count("The model translates the sentence correctly.") == 3


@pytest.mark.skipif(matplotlib.__version__ != "3.11.2", reason="the paper's panels were rendered with matplotlib 3.11.2")
@pytest.mark.parametrize("panel", FIG7_PANELS, ids=lambda panel: panel.name)
def test_picture_of_the_reference_values_is_the_papers(tmp_path, panel):
    _, words, classes = panel_inputs(panel)
    out = draw_attention(reference(panel.name), words, classes, tmp_path / f"{panel.name}.png", panel.panel_gap)
    assert digest(pixels(out)) == PAPER_PNG[panel.name]


@pytest.mark.checkpoint
@pytest.mark.parametrize("panel", FIG7_PANELS, ids=lambda panel: panel.name)
def test_attention_of_the_checkpoint_equals_the_research_code(checkpoint, panel):
    tokens, words, _ = panel_inputs(panel)
    patterns = collect(load_eager(checkpoint), tokens)
    assert patterns.correct is True
    assert patterns.tokens[:patterns.sep] == words
    attention = head_initial_attention(patterns, LAYER, HEAD)
    assert np.abs(attention - reference(panel.name)).max() < MAX_DIFFERENCE
    anchors, weakest = ANCHORS[panel.name]
    assert tuple(attention[1:].argmax(1)) == anchors
    assert attention[np.arange(1, len(attention)), anchors].min() > weakest - 0.005 - MAX_DIFFERENCE


@pytest.mark.checkpoint
def test_runner_writes_the_panels_and_the_table(written):
    assert sorted(path.name for path in written.iterdir()) == [
        "fig7_attention.md", "fig7a_dog_this_cat.pdf", "fig7a_dog_this_cat.png", "fig7b_cat_snake_fox.pdf", "fig7b_cat_snake_fox.png",
        "fig7c_dog_birds_cat.pdf", "fig7c_dog_birds_cat.png"]
    new, tracked = (written / "fig7_attention.md").read_text(), (RESULTS / "fig7_attention.md").read_text()
    blank = re.compile(r"\d\.\d\d")
    assert blank.sub("#", new) == blank.sub("#", tracked)
    assert np.abs(numbers(new) - numbers(tracked)).max() <= 0.01 + 1e-9  # one unit of the last printed digit


@pytest.mark.checkpoint
@pytest.mark.skipif(matplotlib.__version__ != "3.11.2", reason="the paper's panels were rendered with matplotlib 3.11.2")
@pytest.mark.parametrize("panel", FIG7_PANELS, ids=lambda panel: panel.name)
def test_runner_draws_the_papers_panels(written, panel):
    image = pixels(written / f"{panel.name}.png")
    shape, _ = PAPER_PNG[panel.name]
    assert image.shape == shape
    # equal bit for bit on the machine the tracked panels were drawn on; elsewhere a line may be one half-precision step wider or narrower
    assert np.mean(image != pixels(RESULTS / f"{panel.name}.png")) < 1e-3


def test_runner_refuses_a_model_that_does_not_translate(tmp_path):
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.manual_seed(0)
    config = GPT2Config(vocab_size=271, n_positions=189, n_embd=32, n_layer=2, n_head=2, n_inner=64, bos_token_id=None,
                        eos_token_id=None, tie_word_embeddings=False)
    GPT2LMHeadModel(config).eval().save_pretrained(tmp_path / "random")
    with pytest.raises(RuntimeError, match="does not translate 'the dog chases this cat'"):
        main(["--checkpoint", str(tmp_path / "random"), "--out", str(tmp_path / "out")])
    assert list((tmp_path / "out").iterdir()) == []
