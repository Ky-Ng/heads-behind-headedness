# attentionvis: attention patterns and their figure

This package reads the attention pattern of a head of the toy model on one sentence and draws it. It
implements the figure of Sec 5 ("Exp. 2: Anchor Token Heads"), Fig 7a-c: the attention of the Anchor Token Head
(layer 1, head 0) among the head-initial tokens, as a matrix on the left and as lines between the tokens on the
right. The package knows nothing about a particular head or sentence; the three sentences of Fig 7 and the
runner are in `experiments/exp2anchortokenhead/` (`config.FIG7_PANELS`, `run_fig7_attention.py`). The anchor tokens
of Sec 5 are not part of this package either: the rule that assigns them and the measurement of the attention to
them over the 110 frames are in the same experiment folder (`anchors.py`, `anchor_attention.py`).

## Files

| File | What it holds |
|---|---|
| `patterns.py` | Loading the checkpoint as a Hugging Face model with eager attention (`load_eager`), running one sequence `<bos> HEAD-INITIAL <sep> HEAD-FINAL` and keeping every head's attention probabilities and whether the model translates the sentence (`collect`, `SentencePatterns`), and cutting out one head's attention among `<bos>` and the head-initial words (`head_initial_attention`). |
| `labels.py` | The word class printed under each token of the right panel: `det`, `adj`, `noun`, `rel`, `verb`, `adv` (`WORD_CLASSES`, `word_classes`). |
| `figure.py` | The two-panel figure (`draw_attention`): which attention values become lines (`edges`, `MIN_ATTENTION`), the height of each line (`levels`), the panel sizes (`panel_widths`), colours and line widths. Saves PNG and PDF. |

## Commands

```bash
uv run python experiments/exp2anchortokenhead/run_fig7_attention.py   # Fig 7a-c, about 15 seconds on a CPU
uv run pytest tests/attentionvis src/attentionvis                     # tests and doctests, about 20 seconds
```

The package has no command line of its own. Tests marked `checkpoint` need the trained checkpoint under
`artifacts/checkpoints/gpt2-4l2h256d-s42/step075000/` and are skipped without it. Set `HF_HUB_OFFLINE=1` to make
sure nothing is fetched.

## How Fig 7 uses the package

```python
from attentionvis.figure import draw_attention
from attentionvis.labels import word_classes
from attentionvis.patterns import collect, head_initial_attention, load_eager
from grammar.frames import frame
from grammar.linearise import realise
from grammar.vocab import sequence

model = load_eager()                                            # the paper's checkpoint, eager attention
pair = realise(frame("F002").clause, lexicalisation)            # "the dog chases this cat" and its translation
patterns = collect(model, sequence(pair.head_initial, pair.head_final))
assert patterns.correct                                         # the model translates the sentence
attention = head_initial_attention(patterns, layer=1, head=0)   # [6, 6]: <bos> and the five words
draw_attention(attention, patterns.tokens[:patterns.sep], word_classes(pair), path, panel_gap=0.24)
```

## What is computed

- **The run.** The model reads `<bos> HEAD-INITIAL <sep> HEAD-FINAL` (Sec 3.2) with the correct translation on
  the head-final side, at position offset 0. `load_eager` loads the Hugging Face `GPT2LMHeadModel` with
  `attn_implementation="eager"`; the default attention kernel does not return probabilities. The checkpoint is
  found by `residualpatching.model.checkpoint_dir`.
- **Half precision.** `collect` stores the probabilities as float16, the precision the research code stored
  them in, and the figure is drawn from the stored values. For the three sentences of Fig 7 this moves a value
  by at most 0.00025; no cell changes at two decimals and no line appears or disappears.
- **The translation check.** `SentencePatterns.correct` says whether, from `<sep>` on, the top logit at every
  position is the next head-final word (`residualpatching.headoutput.teacher_forced_correct`). The runner of Fig 7 refuses to draw a sentence the model does not
  translate.
- **What is shown.** `head_initial_attention` keeps the positions before `<sep>`: the head-initial words as
  queries, `<bos>` and the head-initial words as keys. Attention is causal, so these rows are complete: each
  sums to 1 up to the half-precision rounding. `<sep>` and the head-final side are not shown.
- **Left panel.** Rows are queries, columns are keys, colour is the attention from 0 (white) to 1. The cells
  above the diagonal are masked and `<bos>` has no row.
- **Right panel.** Every attention value of at least `MIN_ATTENTION` (0.02) is drawn as a line from the query
  token to the key token with an arrow at the key; its width is `MAX_LINE_WIDTH` (4 pt) times the value.
  Attention of a token to itself is a circle to the right of the token. A line lies above every shorter line
  under it (`levels`). Stronger lines are drawn over weaker ones.

## Equality with the research code

The research code drew the paper's panels with three one-off scripts that called its function `figure`. They
were re-run with the research repository's own interpreter and compared with this package on the same
checkpoint and machine:

- Token ids, the translation check and the attention probabilities of all heads (float16) are equal bit for bit
  for the three sentences.
- The lines and their levels are equal, and the three PNG files written by
  `experiments/exp2anchortokenhead/run_fig7_attention.py` are byte-identical to the panels used in the paper.
  The PDF files differ from the paper's only in the creation date, which they do not carry.
- `draw_attention` on a synthetic pattern gives the same pixels as the research code's `figure`, at both panel
  gaps used (`tests/attentionvis/test_figure.py`).
- The probabilities equal `blocks.L.attn.hook_pattern` of the TransformerLens bridge
  (`residualpatching.model.load_bridge`), which the interventions of Sec 5 hook: the float32 values differ by
  at most 2e-6 on the three sentences (`tests/attentionvis/test_patterns.py` allows 1e-3 because of the
  half-precision storage).
