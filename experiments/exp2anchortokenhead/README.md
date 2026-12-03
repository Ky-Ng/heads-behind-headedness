# Experiment 2: the Anchor Token Head

This folder reproduces Sec 5 of the paper, "Exp. 2: Anchor Token Heads", on the trained toy model (GPT-2 architecture, 4 layers, 2 heads, seed 42, step 75,000): the attention pattern of layer 1 head 0 on three hand-written sentences (Fig 7a-c) and over the 110 frames with at most two nested relative clauses, and the three interventions on what that head hands to the later layers (the last of them is the swap of Fig 8).

What it shows. In the three sentences of Fig 7 every head-initial word attends, through layer 1 head 0, mostly to the token that opens its clause: `<bos>` for the matrix subject, the matrix verb for itself and the matrix object, a relativizer for the words of its relative clause. Over the 110 frames this holds at 35,904 of 38,464 word positions; the exception is the inner relative clause of a centre-embedded stack on the matrix object (30 frames), whose words attend to the outer relativizer. (1) Replacing the head's output at every head-initial word by one mean vector leaves 3,647 of 7,040 sentences translated exactly; it destroys every sentence of the constructions (0,2) and (1,2) and none of five other constructions. (2) Replacing it by six means, one per anchor class and taken from other frames, leaves 7,039 of 7,040 sentences translated exactly, 1,536 of 1,536 on the held-out frames. (3) Making the words after two relativizers read each other's value trades the contents of the two relative clauses in the translation for two of the nine frames tried, and for those two without modifiers almost only when the sentence is run at a position offset of at least 1.

All commands are run from the repository root.

## Paper item, command, output

| Paper item | Command | Output under `experiments/exp2anchortokenhead/` | CPU time |
|---|---|---|---|
| Sec 5, Setup: "We identify a set of anchor tokens -- `<bos>`, matrix verb, and relativers" | none: a rule on the clause tree | `anchors.py`, `config.ANCHOR_CLASSES` (six anchor classes) | |
| Fig 7a, 7b, 7c | `uv run python experiments/exp2anchortokenhead/run_fig7_attention.py` | `results/fig7a_dog_this_cat.{pdf,png}`, `results/fig7b_cat_snake_fox.{pdf,png}`, `results/fig7c_dog_birds_cat.{pdf,png}`, `results/fig7_attention.md` | 15 s |
| Sec 5, Setup: "Each token attends to its corresponding anchor token" | `uv run python experiments/exp2anchortokenhead/run_anchor_attention.py` | `results/anchor_attention.md`, `results/anchor_attention.csv` | 30 s |
| (the donor sentences of the two replacement experiments) | `uv run python experiments/exp2anchortokenhead/run_donor_bank.py` | `artifacts/donor_bank.npz` (gitignored, 20 MB) | 30 s |
| Sec 5, Results: "For all constructions, patching the value vectors of anchor tokens with the mean of all anchor token value vectors results in an ungrammatical downstream output" | `uv run python experiments/exp2anchortokenhead/run_mean_replacement.py` | `results/mean_replacement.md`, `results/mean_replacement.csv` | 2 min |
| Sec 5, Results: "replacing each anchor token's value vector with a mean of that anchor token preserves translation behavior on held-out frames" | `uv run python experiments/exp2anchortokenhead/run_class_mean_replacement.py` | `results/class_mean_replacement.md`, `results/class_mean_replacement.csv` | 2 min |
| Sec 5, Results: "In only 2 of 110 frames, swapping the value vector between two relative clauses is sufficient to reverse the ordering of the relative clauses"; "In other frames, partial swaps (e.g. just the verbs, relativizers, and adverbs) swap but the nouns may not swap positions" | `uv run python experiments/exp2anchortokenhead/run_swap.py` | `results/swap.md`, `results/swap.csv` | 40 min |
| Fig 8 | same command (Fig 8 itself is a schematic, no code draws it) | `results/fig8_example.md`: the sentence of Fig 8 under the swap | |

`run_donor_bank.py` has to run before the two replacement runners; they stop with a message naming it when the bank is missing. The times are wall-clock times on two CPU threads (`OMP_NUM_THREADS=2`) of a shared node, the start of Python and the loading of the model (about 10 seconds) included; when the node was heavily loaded the replacement runners took up to 13 minutes and `run_swap.py` up to 60. No GPU is used. Every runner takes `--checkpoint DIR` (default: the paper's checkpoint as `src/residualpatching/model.py` finds it) and `--out DIR` (default: `results/`, for the donor bank `artifacts/`); the two replacement runners also take `--bank FILE`.

## Requirements

- The environment of the repository (`uv sync`).
- The checkpoint of the paper's model. `residualpatching.model.checkpoint_dir` looks for it under `artifacts/checkpoints/gpt2-4l2h256d-s42/step075000/` at the repository root and otherwise downloads it from the Hugging Face Hub (see `src/residualpatching/README.md`, "The model"). With the local copy nothing is fetched; `HF_HUB_OFFLINE=1` makes sure of it.
- `matplotlib` 3.11.2 draws the three panels of Fig 7 pixel for pixel as in the paper (the tests pin this); another version may place text differently.

## Setup: anchor tokens

Sec 5: "We identify a set of anchor tokens -- `<bos>`, matrix verb, and relativers -- which 'open' a matrix subject, matrix object, and relative clauses respectively. Each token attends to its corresponding anchor token."

`anchors.py` assigns every head-initial word its anchor token by a rule on the clause tree of the frame:

- a word inside a relative clause: the relativizer that opens that clause. A relativizer belongs to the clause it opens and is its own anchor. The noun a relative clause modifies belongs to the clause outside it. A verb that comes after a nested clause keeps its own clause's relativizer: in `the dog which birds who fly see chases this cat` (Fig 7c) the anchor of `see` is `which`, not `who`;
- a word of the matrix subject outside any relative clause: `<bos>`;
- the matrix verb: itself; and it is the anchor of everything of the matrix clause after it (its adverb, the matrix object).

In a frame with at most two nested relative clauses an anchor token is of one of six classes (`config.ANCHOR_CLASSES`), the six of Sec 5: `<bos>`, matrix verb, matrix subject relativizer 1 and 2, matrix object relativizer 1 and 2. The class of a word is the class of its anchor token. It is the same thing as the side of the matrix clause the word is on (subject, or verb and object) together with the number of relative clauses around it (0, 1 or 2).

Positions: a sequence is `<bos> head-initial <sep> head-final`; `<bos>` is position 0 and the head-initial words are positions 1 to `n`.

The rule is not read off the model. The next two sections show the attention of layer 1 head 0 that it describes: on the three sentences of Fig 7, and on all 110 frames.

## Fig 7: attention pattern of the Anchor Token Head

`run_fig7_attention.py` runs each of the three hand-written sentences of `config.FIG7_PANELS` once through the checkpoint, at position offset 0, and draws layer 1 head 0 (0-indexed) among `<bos>` and the head-initial tokens.

| File under `results/` | Paper item | Sentence | Frame |
|---|---|---|---|
| `fig7a_dog_this_cat.{pdf,png}` | Fig 7a | `the dog chases this cat` | F002, construction (0,0), in the training mixture |
| `fig7b_cat_snake_fox.{pdf,png}` | Fig 7b | `cat which drags snake who observes fox vanishes` | F031, intransitive with two relative clauses on the subject, in the training mixture |
| `fig7c_dog_birds_cat.{pdf,png}` | Fig 7c | `the dog which birds who fly see chases this cat` | F038, construction (2,0), held out from training |
| `fig7_attention.md` | | the attention values of the three panels at two decimals | |

Left in each panel: the attention matrix, queries as rows, keys as columns. Right: the same values as lines from each query token to each key token it attends to, with an arrow at the key and a circle for attention to the token itself; a line is drawn for every value of at least 0.02 and its width is proportional to the value. The drawing code is `src/attentionvis/` (see its README). The model translates all three sentences correctly; the runner stops if it does not.

What the panels show (values from `results/fig7_attention.md`):

- **Fig 7a.** The matrix subject attends to `<bos>` (`the` 0.92, `dog` 0.94); the matrix verb attends to itself (`chases` 0.99); the matrix object attends to the matrix verb (`this` 0.97, `cat` 0.94).
- **Fig 7b.** `which drags snake` attends to `which` (0.96, 0.96, 0.97) and `who observes fox` to `who` (0.97, 0.97, 0.97); `cat` attends to `<bos>` (0.95) and `vanishes` to itself (1.00).
- **Fig 7c.** `who fly` is centre-embedded in `which birds see`. `see` attends to `which` (0.81), the relativizer that opens its own clause, and not to the nearest relativizer `who` (0.16). `who` and `fly` attend to `who` (0.93, 0.88).

In the three panels a word gives between 0.81 and 1.00 of its attention to its anchor token. The three PNG files are byte-identical to the panels used in the paper.

## Attention to the anchor token over the 110 frames

`run_anchor_attention.py` measures the statement "Each token attends to its corresponding anchor token" beyond the three sentences of Fig 7. For each of the 110 frames it reads the attention pattern of layer 1 head 0 on 32 sentences without determiners, adjectives and adverbs (the donor sentences of the replacement experiments below) at position offset 0, and compares it with the rule of "Setup" at every head-initial word position (`results/anchor_attention.md`, per frame in `results/anchor_attention.csv`):

| Anchor class of the word | Frames | Positions | Mean attention to its anchor token | Positions whose most-attended token is the anchor token |
|---|---|---|---|---|
| `<bos>` | 110 | 3,520 | 0.946 | 3,520 |
| matrix verb | 110 | 6,720 | 0.979 | 6,720 |
| matrix subject relativizer 1 | 99 | 9,152 | 0.961 | 9,152 |
| matrix subject relativizer 2 | 66 | 5,632 | 0.909 | 5,632 |
| matrix object relativizer 1 | 90 | 8,320 | 0.980 | 8,320 |
| matrix object relativizer 2 | 60 | 5,120 | 0.419 | 2,560 |
| all | 110 | 38,464 | 0.887 | 35,904 |

For five of the six classes the most-attended token is the anchor token at every position of every frame. For the sixth, the inner relative clause of a stack on the matrix object, it is so in 30 of the 60 frames and at no position of the 30 others:

- In the 30 frames where the inner clause is centre-embedded (it modifies the subject of an object-gap clause, `... V N [N [...] V _]`, e.g. F046, F049, F050), the words of the inner clause, its relativizer included, give 0.06 to 0.14 of their attention to their own relativizer and 0.85 to 0.92 to the outer one.
- In the 30 frames where it is right-branching (it modifies the object of a subject-gap clause, `... V N [_ V N [...]]`, e.g. F047), they give 0.70 to 0.78 to their own relativizer and 0.20 to 0.29 to the outer one.

All 60 frames are of the constructions (0,2), (1,2) and (2,2), which are in the training mixture. On the matrix subject a centre-embedded inner clause does attend to its own relativizer (0.83 to 0.88 over the 33 such frames, `N [N [...] V _] ...`), as Fig 7c shows for one sentence.

## The sentences of the interventions

All three interventions use sentences of the 110 frames with at most two nested relative clauses (`stimuli.INTERVENTION_FRAMES`): 86 frames of the constructions the model was trained on and 24 of the held-out constructions (0,1), (1,0), (1,1), (2,0) and intransitive (1). Sentence `i` of a frame and a modification skeleton is drawn by the grammar's lexicaliser from `random.Random("anchor-head-function:<frame>:<skeleton>:0.0:0:<i>")`: all nouns singular, optional slots filled as the skeleton says, `which` or `who` with equal odds. It is redrawn while a noun, verb, adjective or adverb repeats in it or while it equals an earlier sentence up to its relativizers. The skeletons are `bare` (no determiner, adjective or adverb), `det`, `adj`, `adv` (one kind of optional slot filled everywhere) and `full` (all three).

The machinery that does not depend on the grammar is in `src/residualpatching/headoutput.py`: reading a head's attention pattern, value vectors and output, rerunning with the output overwritten at chosen positions, greedy decoding with the overwrite in place, position offsets.

## Intervention 1: one mean for every position (paper: necessity)

`run_mean_replacement.py`.

- **Donors.** For each of the 110 frames, sentences 64 to 95 of the `bare` skeleton that the model translates correctly (all 3,520 are). The donor bank (`run_donor_bank.py`) holds the output `z` of layer 1 head 0 (`blocks.1.attn.hook_z`, before the output projection) at each of their 38,464 head-initial word positions.
- **Recipients.** For each frame, sentences 0 to 63 of the `bare` skeleton that the model translates correctly by greedy decoding without intervention. This is the unpatched control: all 7,040 are translated correctly.
- **Replacement.** In each recipient, the head's output at every head-initial word position (anchor tokens and other words alike) is overwritten by one vector, the mean of the bank over all 38,464 positions. The attention pattern, the value vectors, the head's output at `<bos>`, `<sep>` and the head-final positions, and layer 1 head 1 are untouched. Everything after the head is recomputed.
- **Score.** Whole-sentence exact match of the head-final side with the replacement in place: at `<sep>` and at every head-final position but the last, the model's top prediction given the correct prefix must be the next correct word. This gives the same verdict as greedy decoding with the replacement at every step.

## Intervention 2: six class means (paper: shared across constructions)

`run_class_mean_replacement.py`. Donors, recipients, positions and score are those of Intervention 1. The vector written at a head-initial word position is the mean of the bank over the positions that have the word's anchor class and come from the 109 other frames; the 32 donor sentences of the recipient's own frame are left out. So every recipient frame is treated as unseen, and each position receives one of six vectors. The bank's positions by class are the "Positions" of the table above: `<bos>` 3,520, matrix verb 6,720, matrix subject relativizer 1 and 2 9,152 and 5,632, matrix object relativizer 1 and 2 8,320 and 5,120.

## Intervention 3: swapping the values of two relativizers (Fig 8)

`run_swap.py`.

- **Frames.** Nine (`config.SWAP_FRAMES`): F031, F032, F033, F034 (intransitive matrix clause, two relative clauses stacked on the subject) and F039 (construction (2,0), held out), where the two relativizers of the subject are swapped; F047 and F049 (construction (0,2)), where the two relativizers of the object are swapped; F017 (construction (1,1), held out) and F125 (construction (2,2)), where the first relativizer of the subject and the first of the object are swapped.
- **Sentences.** The first 128 sentences of the frame for each of the five skeletons, with the relativizers set to alternate (`which`, `who`, ... in the even sentences, `who`, `which`, ... in the odd ones), kept if the model translates them correctly by greedy decoding at all five position offsets 0, 1, 10, 37, 80. All 128 are kept for eight frames; for F039, 125 (`bare`), 120 (`det`), 16 (`adj`), 111 (`adv`) and 82 (`full`).
- **The write.** With `A` the head's attention pattern, `v` its value vectors and `z` its output on the unpatched sentence at the offset in question, every *reader* `q` of a swapped relativizer at position `k` gets `z'[q] = z[q] + A[q, k] (v_other - v[k])`, where `v_other` is the value at the other swapped relativizer of the same sentence. The readers of a relativizer are all head-initial words after it except the two swapped relativizers. `z'` is written to `blocks.1.attn.hook_z`; the value vectors are not overwritten, and the two relativizers' own outputs, `<bos>`, `<sep>`, the head-final positions and layer 1 head 1 are untouched. The translation is decoded greedily from `<bos> head-initial <sep>` with the write in place at every step.
- **The traded target.** The original translation with the words whose anchor token is the first relativizer traded against the words whose anchor token is the second, part of speech by part of speech in head-initial order. The relativizers are not among these words and keep their places. A *complete trade* is an output equal to the traded target.
- **Controls.** `same class`: the readers of each relativizer receive the value of the same relativizer from another sentence with the same two relativizer words. `random`: they receive the own value plus a Gaussian direction scaled to the swap's effect on the residual stream (one `torch.Generator` with seed 11 per frame).
- **Position offsets.** The sequence is run at positions `offset .. offset + length - 1`. The model was trained with random offsets (Sec 3.2).

## Results of the interventions

Numbers are those of the files under `results/`, written by the runners above on the paper's checkpoint.

**Intervention 1** (`results/mean_replacement.md`). Exact match under the one mean: 2,206 / 5,504 (0.401) on the 86 trained frames, 1,441 / 1,536 (0.938) on the 24 held-out frames, 3,647 / 7,040 in all. Per construction: (0,0) 64 / 64, (0,1) 192 / 192, (1,0) 192 / 192, intransitive (0) 64 / 64, intransitive (1) 192 / 192, (1,1) 551 / 576, intransitive (2) 322 / 384, (2,1) 949 / 1,152, (2,0) 314 / 384, (2,2) 807 / 2,304, (0,2) 0 / 384, (1,2) 0 / 1,152.

**Intervention 2** (`results/class_mean_replacement.md`). Exact match under the six class means: 1,536 / 1,536 on the 24 held-out frames, 5,503 / 5,504 on the 86 trained frames (the one lost sentence is in F130, construction (2,2)).

**Intervention 3** (`results/swap.md`, `results/swap.csv`). Complete trades under the swap on the `bare` skeleton, at position offsets 0 / 1 / 10 / 37 / 80:

| Frame | Construction | Split | Sentences | Complete trades |
|---|---|---|---|---|
| F031 | intransitive (2) | trained | 128 | 1 / 108 / 120 / 95 / 124 |
| F039 | (2,0) | held out | 125 | 3 / 101 / 120 / 106 / 120 |
| F032 | intransitive (2) | trained | 128 | 0 / 9 / 8 / 0 / 5 |
| F033, F034, F047, F049, F017, F125 | | | 128 each | 0 at every offset |

F031 and F039 have the same structure on the matrix subject: a subject-gap relative clause whose object carries a second subject-gap relative clause (`N which V N who V N ...`). The other skeletons of the two frames, same offsets:

| Skeleton | F031, of 128 | F039 | F039 sentences |
|---|---|---|---|
| `det` | 0 / 8 / 17 / 7 / 25 | 0 / 10 / 26 / 11 / 22 | 120 |
| `adj` | 5 / 84 / 122 / 111 / 123 | 0 / 10 / 10 / 14 / 15 | 16 |
| `adv` | 35 / 100 / 119 / 117 / 125 | 18 / 69 / 110 / 109 / 110 | 111 |
| `full` | 14 / 11 / 28 / 31 / 7 | 3 / 4 / 17 / 17 / 9 | 82 |

Controls over all 225 combinations of frame, skeleton and offset: under `same class` 27,870 of 27,870 outputs are the original translation; under `random` 3 outputs are complete trades. `results/swap.md` lists every frame and skeleton, the controls per frame, and for each part of speech how many head-final slots hold the traded word: on the `bare` skeleton of F032, 1,160 of 1,280 verb slots and 662 of 1,280 noun slots.

**Fig 8** (`results/fig8_example.md`). The sentence of Fig 8, `cat which drags snake who observes fox vanishes`, is sentence 0 of F031 and the sentence of Fig 7b. Its translation is `fox observes who snake drags which cat vanishes` and its traded target `snake drags who fox observes which cat vanishes`. Under the swap the model outputs `snake drags who snake observes which cat vanishes` at position offset 0 and the traded target at offsets 1, 10, 37 and 80.

## Files

| File | What it holds |
|---|---|
| `config.py` | Every constant: the head, the six anchor classes, the three sentences of Fig 7 (`FIG7_PANELS`), the skeletons and the seed of the sentences of the interventions, recipient and donor counts, the nine swap frames with their skeletons, position offsets and conditions, the sentence of Fig 8, paths. Data only. |
| `anchors.py` | The anchor token of every head-initial word of a frame (`anchor_token`, `anchor_class`), the per-position record of a sequence (`annotate`, `Position`) and the position of each anchor token (`anchor_positions`). |
| `anchor_attention.py` | The attention of layer 1 head 0 to the anchor tokens on the donor sentences of every frame, by the anchor class of the word (`measure_frames`, `attention_by_class`, `ClassAttention`). |
| `stimuli.py` | The sentences of the three interventions: the 110 frames (`INTERVENTION_FRAMES`), the seeded sampler (`draw`, `sample`), the variant with alternating relativizers for the swap (`sample_alternating`), and `Sentences` (tokens, ids, annotation). |
| `bank.py` | The donor bank: the head's output at every head-initial word of the donor sentences (`donors`, `build_bank`, `DonorBank`), its overall mean (`mean_output`) and its six class means without one frame (`class_means`). |
| `replacement.py` | Interventions 1 and 2: the vectors written (`one_mean`, `class_mean`), the recipients, the exact-match score under the replacement (`exact_match`), the loop over frames (`replace_in_frames`, `FrameCount`). |
| `swap.py` | Intervention 3: the write `z'[q] = z[q] + A[q, k] (v_new - v[k])` (`Write`, `written_output`), the readers of a relativizer, the traded target, the two controls, the score (`score`, `Score`, `Moved`), the loop over skeletons and position offsets (`swap_frame`, `SwapOutput`). |
| `tables.py` | The result files: the titles and opening paragraphs of the pages, the page of Fig 7's values, CSV rows and Markdown pages of the attention to the anchor tokens and of the three interventions, the example of Fig 8. |
| `run_fig7_attention.py` | Writes Fig 7a-c and `results/fig7_attention.md`. |
| `run_anchor_attention.py` | Writes `results/anchor_attention.{md,csv}`. |
| `run_donor_bank.py` | Writes `artifacts/donor_bank.npz`. |
| `run_mean_replacement.py` | Intervention 1: writes `results/mean_replacement.{md,csv}`. |
| `run_class_mean_replacement.py` | Intervention 2: writes `results/class_mean_replacement.{md,csv}`. |
| `run_swap.py` | Intervention 3: writes `results/swap.{md,csv}` and `results/fig8_example.md`. |
| `results/` | The outputs of the runners, tracked (next section). |

A runner `run_<what>.py` writes `results/<what>.md` and, where there are counts per frame, `results/<what>.csv`; files that belong to a figure of the paper carry its number (`fig7...`, `fig8_example.md`). The drawing of Fig 7 is in `src/attentionvis/`, the reading and overwriting of a head in `src/residualpatching/headoutput.py`, the frames and the lexicon in `src/grammar/`.

Four functions take a subset that no runner passes: `bank.build_bank(frame_ids=)`, `replacement.replace_in_frames(frame_ids=)`, `anchor_attention.measure_frames(frame_ids=)` and `swap.swap_frame(skeletons=, offsets=)`. They exist so that the tests and the docstring examples can run a few frames in seconds; the runners always use all frames, skeletons and offsets.

Tests are under `tests/experiments/exp2anchortokenhead/`, `tests/attentionvis/` and `tests/residualpatching/test_headoutput.py`:

```bash
uv run pytest experiments/exp2anchortokenhead tests/experiments/exp2anchortokenhead tests/attentionvis src/attentionvis tests/residualpatching/test_headoutput.py -m "not slow"   # about 1 minute
uv run pytest experiments/exp2anchortokenhead tests/experiments/exp2anchortokenhead tests/attentionvis src/attentionvis tests/residualpatching/test_headoutput.py                  # reruns the two replacement runners, about 6 minutes
```

Tests marked `checkpoint` recompute the paper's numbers with the trained model and are skipped when it is not on disk. Naming `experiments/exp2anchortokenhead` on the command line collects the docstring examples of this folder. The full swap is not rerun by the tests (40 minutes); one slow test reruns F031 on the `bare` skeleton and compares it with the tracked rows.

## What is stored

Everything under `results/` was written by the runners of this folder on a CPU; nothing is copied from the research repository. No file carries a time stamp (the PDF files are written without a creation date): on the machine they were written on, a rerun writes the same bytes.

| File | Content | Size |
|---|---|---|
| `fig7a_dog_this_cat`, `fig7b_cat_snake_fox`, `fig7c_dog_birds_cat` (`.pdf`, `.png`) | The three panels of Fig 7. | 0.3 MB |
| `fig7_attention.md` | The attention matrix of each panel at two decimals, with frame, construction, split and both sides of the sentence. | 3 KB |
| `anchor_attention.md` | By anchor class: mean attention to the anchor token and the positions where it is the most-attended token; the frames and classes where it is not. | 7 KB |
| `anchor_attention.csv` | Per frame and anchor class: positions, positions whose most-attended token is the anchor token, mean attention to the anchor token of each class (535 rows). | 61 KB |
| `mean_replacement.md`, `class_mean_replacement.md` | Exact match by split and by construction. | 2 KB each |
| `mean_replacement.csv`, `class_mean_replacement.csv` | Per frame: sentences drawn, recipients, exact matches (110 rows). | 3 KB each |
| `swap.md` | Complete trades per frame, skeleton and position offset; words traded by part of speech; the two controls. | 11 KB |
| `swap.csv` | Per frame, skeleton, position offset and condition: sentences, complete trades, unchanged outputs, and per part of speech the slots traded, kept and compared (675 rows). | 104 KB |
| `fig8_example.md` | The sentence of Fig 8: translation, traded target, output under the swap at each position offset. | 1 KB |

`artifacts/donor_bank.npz` (20 MB, gitignored) is rebuilt by `run_donor_bank.py` in half a minute. The decoded sentences of the swap are not stored.

## Equality with the research code

The modules are rewritten from the research code that produced the paper's numbers for seed 42. Checked when they were written:

- **Fig 7.** The research code drew the paper's panels with three one-off scripts. Rerun with the research repository's own interpreter on the same machine, they give the same token ids and, bit for bit, the same attention values as `run_fig7_attention.py`; the three PNG files are byte-identical to the panels used in the paper and the PDF files differ from the paper's only in the creation date, which they do not carry.
- **Annotation.** The anchor annotation equals the research code's for all 110 frames under all five skeletons (18,516 positions; digest in `tests/experiments/exp2anchortokenhead/test_anchors.py`).
- **Attention over the 110 frames.** The research code stored, with its donor bank, the most-attended token of layer 1 head 0 at each of the 38,464 positions. `anchor_attention.py` finds the same token at every one of them, and so the same counts per anchor class. The research code's documentation states the exception for the matrix object; the paper does not.
- **Sentences.** The token ids of the 96 `bare` sentences (recipients and donors) equal the research code's for all 110 frames, and those of the 128 swap sentences for all 45 combinations of swap frame and skeleton (digests of some in `test_stimuli.py`). The swapped positions, readers, same-class donors and traded targets equal the research code's for the same 45 combinations.
- **Donor bank.** It has the research code's 38,464 rows in the same order with the same frames and classes; the outputs differ by at most 5.2e-6 (float32; the stored file was written on other hardware).
- **Interventions 1 and 2.** The per-frame exact-match counts equal the research code's stored runs for all 110 frames.
- **Intervention 3.** The counts (sentences kept, complete trades, unchanged outputs, words traded and kept per part of speech) equal the research code's stored results in 674 of the 675 rows (nine frames, five skeletons, five offsets, three conditions): in all 225 rows of the swap, all 225 of the `same class` control and 224 of the `random` control. In the one other row (F031, `adv`, offset 0, `random`) 93 outputs are unchanged where the research code's stored file has 94; the number of complete trades of that row is the same. The research code itself, rerun on the machine of these checks, also gives 93 for that row and the stored numbers for the 59 other rows of F031 that were rerun, so the difference lies between the stored file and a rerun, not between the research code and this code.
- **Fig 8.** For the sentence of Fig 8 the research repository stored the output of a variant of the swap only, with the two values taken from another sentence (`quail which chases owl who follows newt meditates`); that variant gives the traded target at offsets 1, 10 and 80 and not at offsets 0 and 37. `results/fig8_example.md` is the swap between the sentence's own two relativizers, the one Sec 5 describes and `run_swap.py` runs for every count above; the research code's functions, run on the machine of these checks, give the same five outputs for it.

What the research code computed in addition and this folder leaves out, because no sentence of the paper uses it: mean attention patterns over sampled sentences and their web pages, replacements by a single donor's output under many other groupings of the positions, replacements at head-final positions and in other heads, donors of other skeletons and offsets, a classification of the wrong outputs, class means of value vectors, the swap with values from other sentences, and for the swap the counts after removing determiners and the most frequent output patterns.