# residualpatching: activation patching and LogitDif

This package is the method of the paper's causal experiments, Sec 3.3 ("Causal Interventions"): activation
patching from a counterfactual run into an original run, and the normalized logit difference LogitDif. For the
toy model it loads the trained checkpoint (Sec 3.2), samples original / counterfactual pairs with disjoint
lexical items (Sec 4.1), patches the residual stream at every layer and position (Sec 4.1, Fig 4) and single
attention heads at the prediction position (Sec 4.2, Table 2, Fig 6), and computes LogitDif and the summary
quantities the text of Sec 4 is read from. For large models it patches the residual stream of a Hugging Face
decoder through forward hooks (Sec 6, Figs 9-11). The heat map of Figs 4, 9, 10 and 11 is drawn here as well.

The package has no command line. The runners that produce the paper's figures and tables are in
`experiments/exp1migrationheads/` (Fig 4, Table 2, Fig 6), `experiments/exp2anchortokenhead/` (Sec 5) and
`experiments/exp3migrationheadsgemma/` (Figs 9-11).

## Files

| File | What it holds |
|---|---|
| `model.py` | Finding the paper's checkpoint (`checkpoint_dir`: an explicit folder, else `artifacts/checkpoints/gpt2-4l2h256d-s42/step075000/`, else the Hugging Face Hub), loading it as a plain Hugging Face model (`load_hf`) and as a TransformerLens `TransformerBridge` whose activations are the trained model's own (`load_bridge`), the check that the bridge's logits equal the Hugging Face model's (`logit_gap`), and running at a position offset (`position_ids`). |
| `counterfactuals.py` | Original / counterfactual pairs of one frame with disjoint lexical items (`pairs_for_frame`, `lexical_counterfactual`, `swap_words`), their random seeds, and the two modification skeletons `det` and `full` (`SKELETONS`). |
| `sites.py` | Where the toy model is patched and scored: the residual-stream sites of Fig 4 (`residual_sites`; their row labels are `hf_patch.site_names`), and per sentence the prediction positions, their head-initial source positions and the part of speech each predicts. |
| `patch.py` | Residual-stream patching of the toy model: one patched run (`run_patched`), the full grid over sites and positions for the pairs of a frame (`patch_grid`), and what it returns (`PatchResult`, `ResidualPatchResult`): the pairs, the logits of the two unpatched runs and of every patched run. |
| `heads.py` | Single-head patching of the toy model: `z` of head 0, head 1 or both heads of a layer replaced at the prediction position (`HEAD_SETS`, `run_head_patched`, `patch_heads`, `HeadPatchResult`). |
| `metrics.py` | LogitDif (`normalized_logit_difference`, `logit_dif`), which pairs the model translates correctly (`sentence_correct`), mean and standard deviation over pairs (`mean_std_over_pairs`); for the residual grid the flip rate of a patch (`iia`) and the per-position summary of migration site, source release and stored copies (`residual_positions`, `others_intact`); for single heads the per-position rows of Fig 6 (`head_positions`) and their pooling by part of speech for Table 2 (`by_part_of_speech`). |
| `heatmap.py` | The heat map of every residual-stream patching figure (Figs 4, 9, 10, 11): `draw_heatmap` draws mean LogitDif as patch layers by patch positions, with the spread under each mean and a grey band over the positions after the prediction position, and saves PNG and PDF. |
| `hf_patch.py` | Residual-stream patching of a Hugging Face decoder through plain forward hooks, used for Gemma-3-4b-it (Sec 6, App. B.3): finding the embedding module and the layers (`decoder_stack`), caching the stream at every site (`run_with_cache`), the patch grid over sites and positions (`patch_grid`), and the row labels `Embedding`, `Layer 0`, ... (`site_names`). |
| `headoutput.py` | Reading and overwriting the output of one attention head of the toy model, the machinery of the interventions on the Anchor Token Head (Sec 5): the head's attention pattern, value vectors and output `z` on an unpatched run (`read_head`), a run with `z` overwritten at chosen query positions (`run_with_head_output`), greedy decoding without and with that overwrite at every step (`translate`, `translate_with_head_output`), the two exact-match tests (`translated_correctly`, `teacher_forced_correct`), and what an output adds to the residual stream (`written`). Every run takes a position offset. |

## Commands

```bash
uv run pytest tests/residualpatching src/residualpatching   # tests and doctests, about 1 minute on two CPU threads
```

Tests marked `checkpoint` need the trained checkpoint under `artifacts/checkpoints/gpt2-4l2h256d-s42/step075000/`
and are skipped without it. All of them run on a CPU. Set `HF_HUB_OFFLINE=1` to make sure nothing is fetched.

## The model

`load_bridge()` loads the seed-42 checkpoint at step 75,000 (GPT-2 architecture, 4 layers, 2 heads, hidden size
256). `checkpoint_dir` looks for it in this order:

1. the folder passed as `checkpoint`;
2. `artifacts/checkpoints/gpt2-4l2h256d-s42/step075000/` under the repository root (not tracked by git);
3. the Hugging Face Hub: repository `model.HUB_REPO`, folder `model.HUB_SUBFOLDER`, downloaded into the Hugging
   Face cache.

The bridge is TransformerLens 4.3.0's `TransformerBridge` around the Hugging Face `GPT2LMHeadModel`, in
compatibility mode with `no_processing=True`. With that flag no weight is folded or centred, so every hooked
activation is a value of the trained model. `load_bridge` verifies it on every load: the bridge's logits must
equal those of a second, unwrapped copy of the model within `model.MAX_LOGIT_GAP` (0.001) on the sentence of
Fig 3 at the position offsets 0, 50 and 99. The measured difference is 1e-5 to 1e-4, the float32 noise of two
attention implementations. With TransformerLens's default processing it is about 20.

## How the toy experiments use the package

```python
from residualpatching.counterfactuals import pairs_for_frame
from residualpatching.heads import patch_heads
from residualpatching.metrics import (by_part_of_speech, head_positions, logit_dif, mean_std_over_pairs,
                                      residual_positions, sentence_correct)
from residualpatching.model import load_bridge
from residualpatching.patch import patch_grid

bridge = load_bridge()                                # the paper's checkpoint, on the CPU
pairs = pairs_for_frame("F002", "det", 32)            # 32 pairs of the (0,0) frame, determiners only

grid = patch_grid(bridge, pairs)                      # Sec 4.1; about 1.5 s on two CPU threads
assert sentence_correct(grid).all()                   # the model translates all 64 sentences
mean, std = mean_std_over_pairs(logit_dif(grid))      # [site, position, prediction]: a panel of Fig 4 is one prediction
rows = residual_positions(grid)                       # migration site, source release, stored copies per position

heads = patch_heads(bridge, pairs)                    # Sec 4.2
rows = head_positions(heads, layer=3)                 # per prediction position: LogitDif of Head 0, Head 1, both (Fig 6)
table = by_part_of_speech(rows)                       # pooled by part of speech (Table 2 pools 12 frames)
```

**Sequences and positions.** A sequence is `<bos> head-initial <sep> head-final`. With `n` words per side,
`<bos>` is position 0, the head-initial words are positions 1 to `n`, `<sep>` is `n + 1`, the head-final words
are `n + 2` to `2n + 1`. Position `p` predicts the token at `p + 1`. The prediction positions are `n + 1` to
`2n`: every position whose next token is a head-final word. The source position of a prediction position is
the head-initial position of the word it predicts. All patching runs are at position offset 0.

**Pairs.** Pair `i` of a frame is drawn from `random.Random(f"patching:{frame_id}:{i}")`. The original is a
draw of the grammar's lexicaliser under the skeleton's rates, redrawn while a noun, verb, adjective or adverb
repeats. The counterfactual replaces every word by another of its class: nouns, verbs, adjectives and adverbs by
words used in neither sentence, determiners by a determiner of the same number that the original does not use,
relativizers by the one the original does not use. Number is kept. The skeleton `det` (every noun singular with
a determiner, no adjective or adverb) is used for Fig 4 and Fig 6; `full` (determiner and adjective on every
noun, adverb on every verb, plural with probability 0.5) for Table 2.

**Arrays.**

| Array | Axes |
|---|---|
| `ResidualPatchResult.logits` | `[pair, site, position, prediction, vocab]`; NaN where the patched position is after the prediction position |
| `HeadPatchResult.logits` | `[pair, layer, head_set, prediction, vocab]`; head sets `h0`, `h1`, `both` |
| `original_logits`, `counterfactual_logits` | `[pair, seq, vocab]`, the two unpatched runs |
| `logit_dif(result)` | the `logits` axes without `vocab` |

The sites are `blocks.0.hook_resid_pre` (row "Embedding" of Fig 4) and `blocks.L.hook_resid_post` (row
"Layer L"), five for the paper's model. A head is patched at `blocks.L.attn.hook_z`.

**LogitDif.** At a prediction position let `y_og` and `y_cf` be the next tokens of the original and of the
counterfactual, and `d = logit[y_cf] - logit[y_og]` in a run. Per pair,
`LogitDif = (d_patched - d_original) / (d_counterfactual - d_original)`: 0 is the unpatched original, 1 the
unpatched counterfactual.

**Statistics.** Which spread each consumer computes:

| Paper item | Mean | `±` or error bar |
|---|---|---|
| Fig 4, each cell | LogitDif over the 32 pairs | population standard deviation over the 32 pairs (`np.nanstd`, `ddof=0`); `mean_std_over_pairs(values)` |
| Fig 6, each point | LogitDif over the correctly translated pairs (all 32) | population standard deviation over those pairs; `head_positions(...).logit_dif_std` |
| Table 2, each cell | mean over the prediction positions of a part of speech (21 to 33 positions from 12 frames) of each position's mean over pairs | population standard deviation of those per-position means over the positions (`ddof=0`); `by_part_of_speech(...).logit_dif_std` |
| Figs 9-11, each cell | LogitDif over the 32 pairs | population standard deviation over the 32 pairs, computed in `experiments/exp3migrationheadsgemma/` |

None of them is a standard error.

## Equality with the research code

The toy-model modules are rewritten from the research code that produced the paper's numbers. They were compared
with it for seed 42 on the frames of the paper (F002 and F006 for Fig 4, F007 for Fig 6, the twelve frames of
Table 2):

- The token ids of the 32 pairs are equal for all 13 frames under both skeletons (digests in
  `tests/residualpatching/test_counterfactuals.py`).
- The research code itself, run again on the same CPU with the same two threads, gives the logits of this code
  bit for bit: difference 0 in the patched logits and in the logits of the two unpatched runs, for the residual
  grids of F002 and F007 (`det`) and of F006 and F001 (`full`), and for single-head patching of the same four
  and of F053 (`full`).
- Against the grids the research code stored, from which the paper's numbers were computed: for the residual
  grids and the single-head results of F002 and F006 (`det`) the largest absolute difference is 0. The other
  stored results differ from a run here by float32 rounding, although the research code run here does not, so
  they were stored in another environment (other hardware or library builds; the number of CPU threads is not
  the cause: 1, 2, 4 and 8 threads give the same bits here). For the residual grids of F007 (`det`) and of
  F002, F006 and F001 (`full`) the difference is at most 1.5e-4 in the patched logits, 2.8e-4 in the logits of
  the unpatched runs and 2.4e-7 in the mean LogitDif. For single-head patching of F007 (`det`) and the twelve
  frames of Table 2 (`full`) it is at most 3.6e-4 in the patched logits, 5.5e-4 in the logits of the unpatched
  runs, 4.4e-6 in the LogitDif of a pair and 2.7e-7 in the mean LogitDif.
- The metrics of this code applied to the research code's stored logits give its stored numbers exactly
  (difference 0 in every per-position mean, standard deviation and flip rate; the pooled cells of Table 2 equal
  when the frames are pooled in the same order).

What the research code computed in addition and this package leaves out, because no item of the paper uses it:
the residual stream after each layer's attention (`hook_resid_mid`) as four more patch sites, patching runs at
a position offset, attention patterns and plural masks stored with the head results, and splits of the head
results by number or by clause level. Leaving out the four sites changes one thing in `residual_positions`: the
research code's summaries named the first site as "after the attention of layer 2" where this code says
`Layer 2`.
