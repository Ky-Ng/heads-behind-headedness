"""Draw Fig 7a-c (Sec 5): the attention of the Anchor Token Head on three hand-written sentences. CPU, about 15 seconds.

    uv run python experiments/exp2anchortokenhead/run_fig7_attention.py

runs each sentence of ``config.FIG7_PANELS`` once through the paper's checkpoint and writes, as PDF and PNG,

    results/fig7a_dog_this_cat     Fig 7a   the dog chases this cat
    results/fig7b_cat_snake_fox    Fig 7b   cat which drags snake who observes fox vanishes
    results/fig7c_dog_birds_cat    Fig 7c   the dog which birds who fly see chases this cat
    results/fig7_attention.md      the attention values behind the three panels

Each panel has the attention matrix of layer 1, head 0 among ``<bos>`` and the head-initial tokens on the left and
the same values as lines between the tokens on the right (``attentionvis.figure``).

``--checkpoint DIR`` reads another model folder (default: ``residualpatching.model.checkpoint_dir``, i.e.
``artifacts/checkpoints/gpt2-4l2h256d-s42/step075000/``, else the Hugging Face Hub). ``--out DIR`` writes
elsewhere than ``results/``.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from attentionvis.figure import draw_attention
from attentionvis.labels import word_classes
from attentionvis.patterns import collect, head_initial_attention, load_eager
from experiments.exp2anchortokenhead.config import FIG7_PANELS, HEAD, LAYER, RESULTS
from experiments.exp2anchortokenhead.tables import fig7_markdown
from grammar.frames import frame
from grammar.linearise import realise
from grammar.vocab import sequence


def main(argv: Sequence[str] | None = None) -> None:
    """Draw the three panels of Fig 7 and write the table of their attention values.

    Parameters
    ----------
    argv : Sequence[str], optional
        Arguments without the program name; default ``sys.argv[1:]``.

    Raises
    ------
    RuntimeError
        When the model does not translate one of the sentences. The figure describes a head of a model that
        solves the task on the sentence shown.

    Examples
    --------
    >>> main([])  # doctest: +SKIP
    <repository>/experiments/exp2anchortokenhead/results/fig7a_dog_this_cat.png
    <repository>/experiments/exp2anchortokenhead/results/fig7b_cat_snake_fox.png
    <repository>/experiments/exp2anchortokenhead/results/fig7c_dog_birds_cat.png
    <repository>/experiments/exp2anchortokenhead/results/fig7_attention.md
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=None, metavar="DIR",
                        help="folder of the checkpoint (default: the paper's, see residualpatching.model.checkpoint_dir)")
    parser.add_argument("--out", type=Path, default=RESULTS, metavar="DIR", help="folder the results are written to (default: results/)")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    model = load_eager(args.checkpoint)
    drawn = []
    for panel in FIG7_PANELS:
        pair = realise(frame(panel.frame_id).clause, panel.lexicalisation)
        patterns = collect(model, sequence(pair.head_initial, pair.head_final))
        if not patterns.correct:
            raise RuntimeError(f"the model does not translate {' '.join(pair.head_initial)!r} ({panel.name})")
        attention = head_initial_attention(patterns, LAYER, HEAD)
        print(draw_attention(attention, patterns.tokens[:patterns.sep], word_classes(pair), args.out / f"{panel.name}.png", panel.panel_gap))
        drawn.append((panel, attention))
    page = args.out / "fig7_attention.md"
    page.write_text(fig7_markdown(drawn))
    print(page)


if __name__ == "__main__":
    main()
