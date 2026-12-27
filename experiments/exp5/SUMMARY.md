# Experiment 5: where things stand

Written on 2026-12-23. This page is the short version: one section per experiment, with its pictures and the takeaway. The full specification and the detailed results of the first experiment are in [README.md](README.md). Nothing here is in the paper.

## The question

When the model translates a sentence, how does it decide which clause a verb closes, and where is that decision stored?

## Status at a glance

| # | Experiment | Seeds | State | Checked by a second implementation | Takeaway in one line |
|---|---|---|---|---|---|
| 1 | Residual-stream patching at head-initial positions | 42 to 46 | Done, written up in the README | Yes, 15 grids | Patching the shared verb alone can flip the translation, but the layer and the contrasts differ by seed |
| 2 | Attention from head-final `dog` | 42 to 46 | Done, not yet in the README | Yes | Every seed has heads that attend to the verb written next; which heads differs by seed |
| 3 | Residual-stream patching at head-final `dog` | 42 to 46 | Done, not yet in the README | Yes | The decision arrives at `dog` in layer 2 (seeds 42 and 43), in layer 3 (seed 44), or partly in each (seeds 45 and 46) |
| 4 | Path patching (single edges and joint patches) | 42 to 46 | Done, not yet in the README | Yes | The shared verb acts through its key, not its value |
| 5 | Tracing what writes the key (your Q1 rule) | 42 to 46 | Done on 2026-12-23, not yet in the README | Yes, 10 grids | The largest path from the swapped word into the key enters through a layer 0 head at the shared verb |
| 6 | Is that layer 0 route enough to change the translation? | 42 to 46 | Done on 2026-12-23, not yet in the README | Yes, all 480 grids | In C1 it does all that a patch at the shared verb can do, which flips the translation on some seeds and not on seed 42. In C2 it does nothing |

All tests of the folder pass (961 passed, 13 skipped).

**The result in short,** for the grids where the shared verb matters (not every seed and contrast):

- The shared verb `touches` acts through its key, which helps decide whether head-final `dog` attends to `touches` or to `kicks`; the key of `kicks` competes with it.
- In the simplest sentences (C1), the layer 0 heads at `touches` reading the swapped word (`kicks` or `zany`) account for all of the shared verb's effect. When another relative clause stands between the two words (C2), layer 0 alone does nothing: the effect appears only after layer 1 (seeds 42 and 43) or layer 2 (seed 44). Section 6 has the picture.

## The pair and the names

One word is swapped (an adjective for a transitive verb). The later verb `touches` is the same word at the same position, but it closes a different clause.

| Position | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| Verb sentence | `<bos>` | iguana | who | **kicks** | dog | **touches** | tiger | `<sep>` | dog | *kicks* |
| Adjective sentence | `<bos>` | iguana | who | **zany** | dog | **touches** | waits | `<sep>` | zany | dog |

- **Swapped word:** position 3. **Shared verb:** position 5.
- **M2** (the main measurement): `logit(kicks) − logit(touches)`, read right after head-final `dog` (position 8 in the verb sentence, 9 in the adjective sentence). It is scaled so that 0 is the original run and 1 is the counterfactual run. A mean of 0.5 or more "carries"; 0.2 or more is "partial".
- **M1:** whether the model expects a verb or a noun phrase after the shared verb, read at position 5.
- **Direction `adj_into_verb`:** the adjective sentence is copied into the verb sentence. This is the main direction, because both verbs are in the original. `verb_into_adj` is the reverse. (Until today these were called `verb_to_adj` and `adj_to_verb`.)
- **Eight contrasts:** C1 to C5 place the swap in different clauses; C1-trained to C3-trained are C1 to C3 inside constructions every seed has seen in training.
- **Numbers:** every number is a mean over the sentence pairs a seed translates correctly (at most 64). "n/r" means fewer than 16 pairs were translated, so the grid is not reported.

All tables below are for the bare variant, offset 0, direction `adj_into_verb`.

## 1. Residual-stream patching at head-initial positions

**What was done.** The residual stream of the counterfactual run was copied into the original run at one position and one layer, for every position up to the shared verb.

**The patch, and every cell of one grid** (seed 43, C3-trained). Blue is the counterfactual prompt, grey the original. One cell is copied from the blue run into the grey one, and the number in a cell is M2 after copying that cell alone:

![The residual patch, seed 43, C3-trained](results/summary/residual_patch_picture.png)

Patching the shared verb `touches` (position 8) after layer 1 gives 1.01: on this seed that one cell holds the whole decision.

**The same contrast in all five seeds.** Rows are layers, columns are the patched positions, from the swapped word (6) to the shared verb (8); every position before 6 gives 0. The top row is M2, the bottom row M1:

![Residual patching across seeds, C3-trained](results/summary/residual_across_seeds.png)

**M2 with the shared verb patched after layer 0 / layer 1 / layer 2:**

| Seed | C1 | C2 | C3 | C4 | C5 | C1-trained | C2-trained | C3-trained |
|---|---|---|---|---|---|---|---|---|
| 42 | .39 / .22 / .03 | .01 / .49 / .04 | .38 / .52 / .01 | .10 / .13 / .02 | .30 / .57 / .04 | .20 / .19 / .01 | .00 / .43 / .03 | .38 / .59 / .01 |
| 43 | .76 / .23 / .00 | n/r | .93 / 1.01 / .00 | .15 / .77 / .00 | .19 / .39 / .00 | .93 / .84 / .00 | .04 / .54 / .00 | .93 / 1.01 / .00 |
| 44 | .97 / .98 / .85 | .00 / .00 / .85 | .00 / .00 / .02 | .00 / .00 / .00 | .01 / .16 / .09 | .94 / .99 / .98 | .00 / .00 / .85 | .00 / .00 / .02 |
| 45 | n/r | .01 / .07 / .14 | .23 / .31 / .16 | .17 / .31 / .27 | .21 / .31 / .19 | .64 / .35 / .14 | .00 / .07 / .12 | .24 / .30 / .16 |
| 46 | .72 / .56 / .08 | .01 / .05 / .07 | .63 / .74 / .75 | .14 / .13 / .56 | .05 / .12 / .78 | .39 / .19 / .09 | .01 / .04 / .06 | .41 / .62 / .77 |

**Takeaways.**

- The shared verb's position alone can flip the translation (seed 43, C3: 1.01).
- No contrast carries in every seed, and the layer differs: seeds 42 and 43 use layers 0 and 1 and show nothing after layer 2; seed 44 shows all three layers in C1, only layer 2 in C2, and little or nothing in C3 to C5; seed 46 is often strongest after layer 2.
- Seed 45 is weak at offset 0 and carries in more grids at offsets 50 and 99.
- The positions between the swapped word and the shared verb carry almost nothing: at most 0.06 in size, except −0.17 at `dog` on seed 46, C1. That value is negative, so it moves away from the counterfactual, and it rests on 23 pairs.
- For M1, the shared verb after layer 0 holds the whole answer on seeds 42 and 43 (0.97 to 1.00), but not on every seed.
- In the reverse direction, `verb_into_adj`, a patch at the shared verb tops out near 0.55.

Details: README, section "Results".

## 2. Attention from head-final `dog`

**What was done.** For every head, the attention weights from head-final `dog` to every earlier position were recorded in the original run, the counterfactual run, and six patched runs.

**Before and after the patch** (seed 43, C3-trained). Each arc is the attention from head-final `tiger` to the swapped word (outer arc) or to `touches` (inner arc). A thicker arc is a larger weight; grey is under 0.05:

![Attention arcs, seed 43, C3-trained](results/summary/attention_arcs.png)

Left: in the original both layer 2 heads put 1.00 on `kicks`. Middle: with only `touches` patched after layer 1 they put 0.99 on `touches`. Right: that is what they do in the counterfactual.

**Heads that put at least half their attention on the verb written next, in both sentences:**

| Seed | Heads |
|---|---|
| 42 | L2H0, L2H1, L3H1 |
| 43 | L2H0, L2H1 |
| 44 | L3H0 |
| 45 | L2H1, L3H0 |
| 46 | L2H1, L3H1 |

**Takeaways.**

- Every seed has such heads, in layer 2, layer 3 or both. The table's rule holds in every reported grid but two: L2H1 on seed 43, C1 (0.15 in the counterfactual) and L3H1 on seed 46, C1 (0.12 in the original).
- When patching the shared verb moves M2, these heads' attention usually moves from `kicks` to `touches` with it. The two are not always in step: on seed 42, C2, L2H0 puts 0.93 on `touches` while M2 is 0.49.
- Not checked: whether these are the heads Experiment 1 calls migration heads.

Per-seed pages: `results/seed<N>/attention.md`.

## 3. Residual-stream patching at head-final `dog`

**What was done.** The same kind of patch as experiment 1, but at `<sep>` and at head-final `dog` itself, with the two sentences aligned by the noun.

**All five seeds, C1-trained.** Column 12 is `<sep>`, column 13 is head-final `dog`; rows are layers:

![Head-final patch across seeds, C1-trained](results/summary/headfinal_across_seeds.png)

**M2 with head-final `dog` patched after layer 2:**

| Seed | C1 | C2 | C3 | C4 | C5 | C1-trained | C2-trained | C3-trained |
|---|---|---|---|---|---|---|---|---|
| 42 | .79 | .81 | .81 | .78 | .70 | .80 | .83 | .80 |
| 43 | .99 | n/r | 1.01 | 1.02 | .96 | 1.00 | 1.00 | 1.01 |
| 44 | .00 | .00 | .00 | .00 | −.01 | .00 | .00 | .00 |
| 45 | n/r | .20 | .29 | .34 | .25 | .36 | .25 | .33 |
| 46 | .27 | .19 | .28 | .26 | .11 | .35 | .18 | .25 |

**Takeaways.**

- Before layer 2, almost nothing about the decision is at `dog` (2 of 114 cells reach 0.05 in size, −0.12 and −0.18, both on seed 46, C1). Patching `<sep>` gives at most 0.07 at any layer before the last.
- The table follows from experiment 2. A patch after layer 2 carries only what layers 0 to 2 wrote. Seed 43's heads are both in layer 2 (about 1.00); seed 44's only head is in layer 3 (0.00); seeds 45 and 46 have one head in each layer (0.11 to 0.36).
- After layer 3 the value is 1 by construction.

Per-seed pages: `results/seed<N>/headfinal.md`.

## 4. Path patching

**What was done.** For one head at a time, one input was replaced by the counterfactual's: the query at `dog`, or the key or the value of one earlier token. Written as an edge: `<kicks(3).k, dog(8).z>` is replaced by `<zany(3).k, dog(9).z>`. In the bare C1 sentence that makes 88 single edges, 11 for each of the eight heads; longer sentences have more. Four more patches replace what each layer's MLP reads at `dog`, and joint patches replace several edges in one run.

**One head, every edge** (seed 43, C3-trained, layer 2 head 0), in the style of Figure 3 of arXiv 2502.04577. Each line is one edge replaced alone, labelled with M2 after that patch; `k8` is the key at position 8. Purple is a value, blue a key, pink the query. Black words are the original's, blue words the counterfactual's:

![Every edge into L2H0, seed 43](results/summary/path_picture_seed43.png)

The key at `touches` gives 0.58; the value at `touches` gives 0.00.

**The same edges as a table** (largest effect first; all 88 are on the interactive page):

| Edge in the counterfactual prompt | Edge in the original prompt | Head | `logit(kicks) − logit(touches)` before → after | M2 |
|---|---|---|---|---|
| `<touches(8).k, tiger(15).z>` | `<touches(8).k, tiger(13).z>` | L2H0 | +15.9 → −2.6 | 0.58 |
| `<touches(8).k, tiger(15).z>` | `<touches(8).k, tiger(13).z>` | L2H1 | +15.9 → −0.8 | 0.52 |
| `<zany(6).v, tiger(15).z>` | `<kicks(6).v, tiger(13).z>` | L2H0 | +15.9 → +9.7 | 0.19 |
| `<zany(6).v, tiger(15).z>` | `<kicks(6).v, tiger(13).z>` | L2H1 | +15.9 → +10.7 | 0.16 |
| `<zany(6).k, tiger(15).z>` | `<kicks(6).k, tiger(13).z>` | L2H1 | +15.9 → +12.0 | 0.12 |
| `<zany(6).k, tiger(15).z>` | `<kicks(6).k, tiger(13).z>` | L2H0 | +15.9 → +13.1 | 0.09 |

In the first two rows both sides name the same token. The key still differs, because `touches` has already taken in the earlier word (`zany` or `kicks`).

**A seed that uses layer 3 instead** (seed 44, C1, layer 3 head 0). Here either key alone is enough: `kicks` 1.00, `touches` 0.82:

![Every edge into L3H0, seed 44](results/summary/path_picture_seed44.png)

**Key against value at the shared verb,** both heads of a layer in one run (C3-trained, every seed). Rows are the layer of the two heads; the number is M2:

![Key against value, C3-trained](results/summary/key_against_value.png)

**Every key and value edge of one grid** (seed 43, C3-trained):

![Path patching, seed 43, C3-trained](results/summary/path_grid.png)

Left block: keys. Right block: values. The keys of the two layer 2 heads at `touches` give 0.58 and 0.52. Their values give 0.00.

**How to read this last figure.**

- **The prompt.** The figure is for seed 43, contrast C3-trained. The labels under the columns show sentence pair 0; the numbers are means over all 64 pairs, which have the same structure and other words.

  | | Prompt given to the model | Next word it predicts |
  |---|---|---|
  | Original (verb sentence) | `<bos> iguana who lifts dog which kicks tiger touches jaguar who waits <sep> tiger` | `kicks` |
  | Counterfactual (adjective sentence) | `<bos> iguana who lifts dog which zany tiger touches watches jaguar who waits <sep> zany tiger` | `touches` |

  The model's prediction is read at the last word, head-final `tiger`: position 13 of the original, position 15 of the counterfactual.
- **A cell is one patched run of the original prompt.** The row is the head. The column is the token whose key (left block) or value (right block) that head reads from head-final `tiger`. In that run this one input is taken from the counterfactual prompt. Nothing else is replaced, and everything after it is computed again. Under each column are the original's token, its position and the counterfactual's token.
- **The number and the colour are the same thing:** M2 after that patch, which is `logit(kicks) − logit(touches)` at head-final `tiger`, scaled so that 0 is the original (+15.9 here) and 1 is the counterfactual (−16.0 here). Pale means the model still prefers `kicks`; dark means it now prefers `touches`.
- **Example.** Row "L2H0", key column "touches 8": the edge `<touches(8).k, tiger(13).z>` of L2H0 is replaced by the counterfactual's. M2 is 0.58: the logit difference falls from +15.9 to −2.6, so the model now slightly prefers `touches`.
- **Not drawn:** replacing a head's query at `tiger` gives 0.00 for every head. Replacing what one layer's MLP reads at `tiger` gives 0.16 in layer 2 and 0.98 in layer 3. The layer 3 MLP gives 0.98 because its input already contains everything the heads wrote there, so it is not a separate route. The full heat map with standard deviations is [here](results/seed43/paths_C3-trained_bare_adj_into_verb_offset0_m2.png).

**Keys at the shared verb, both heads of the seed's main layer together / keys and values of all eight heads at the shared verb:**

| Seed (layer) | C1 | C2 | C3 | C4 | C5 | C1-trained | C2-trained | C3-trained |
|---|---|---|---|---|---|---|---|---|
| 42 (2) | .12 / .23 | .31 / .44 | .41 / .48 | .10 / .12 | .33 / .55 | .15 / .22 | .28 / .39 | .49 / .55 |
| 43 (2) | .22 / .36 | n/r | 1.00 / 1.01 | .76 / .77 | .38 / .42 | .84 / .91 | .52 / .53 | .99 / 1.01 |
| 44 (3) | .82 / .85 | .71 / .87 | .02 / .03 | .00 / .00 | .09 / .17 | .98 / .98 | .68 / .87 | .02 / .03 |
| 45 (3) | n/r | .14 / .20 | .15 / .30 | .28 / .44 | .19 / .40 | .14 / .45 | .12 / .19 | .15 / .29 |
| 46 (3; C1: 2) | .43 / .54 | .05 / .15 | .62 / .89 | .60 / .72 | .80 / .87 | .07 / .22 | .04 / .13 | .65 / .89 |

The values at the shared verb, both heads together, give 0.00 to 0.02 in every cell.

**Takeaways.**

- **Key, not value.** By your Q2 rule (the two keys of a layer together reach 0.2 and the two values together do not), 94 layers are "key" and none is "value", over the 150 reported grids of both variants and directions at offset 0.
- **A caveat on the value.** In this direction the heads of section 2 barely attend to `touches` in the original (at most 0.05), so patching their value there can do almost nothing by construction. The reverse direction tests it, and gives at most 0.07 except on seed 44, C2 and C2-trained (0.16 to 0.19).
- **Not everywhere.** On seed 44, C3 and C4, patching the shared verb does nothing (0.00 to 0.03) while patching the swapped word gives about 0.5. There `dog` seems to read the swapped word directly.
- **For M1,** in this direction, the layer 0 values at the swapped word, read from the shared verb, give 0.78 to 1.00 in 11 of the 13 bare grids of C1 to C3 (not on seed 44, C1, nor on seed 45, C3). In `verb_into_adj` they do so in only 4 of 13.

Per-seed pages: `results/seed<N>/paths.md`.

## 5. What writes the key

**What was done.** This is the rule you confirmed as Q1. For a key at the shared verb that matters, each component below it was swapped alone, and scored by how much of the change in attention score it produces. Components with 20% or more were followed, and then their own inputs, down to the swapped word. The traced head is the one with the larger M2 in each "key" layer.

**The prompts of the left picture** (seed 43, C3-trained, pair 0):

| Position | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Original (patched) | `<bos>` | iguana | who | lifts | dog | which | **kicks** | tiger | **touches** | jaguar | who | waits | `<sep>` | *tiger* | | |
| Counterfactual (source) | `<bos>` | iguana | who | lifts | dog | which | **zany** | tiger | **touches** | watches | jaguar | who | waits | `<sep>` | zany | *tiger* |

**The prompts of the right picture** (seed 44, C1, pair 0):

| Position | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| Original (patched) | `<bos>` | iguana | who | **kicks** | dog | **touches** | tiger | `<sep>` | *dog* | |
| Counterfactual (source) | `<bos>` | iguana | who | **zany** | dog | **touches** | waits | `<sep>` | zany | *dog* |

![The route into the key, seeds 43 and 44](results/keytrace/route.png)

Read it from the bottom left. The grey column is everything that happens at `touches`. An arrow is a component the tracing rule followed. Its number is the sender's share of what the receiver contributes, and K or V names the input of the receiving head; two lines mean that both inputs were followed. Shares into one receiver need not add to 100%, because of the layer norms and the softmax. Pale boxes were not followed (under 20%).

**Which components write the key, every bare `adj_into_verb` grid with a "key" layer.** A number is the percentage of the key's change that the component writes; bold is 20% or more, and blank means the component comes after the key:

![Share of the key written by each component](results/keytrace/first_level.png)

**Takeaways.**

- **The swapped word enters in layer 0.** In 93 of the 94 traced keys, the largest path that reaches back to the swapped word starts with a layer 0 head reading the *value* of the swapped word, and goes on through the layer 0 MLP. In 91 of 94 that path never passes through the word in between. (Every key must lead back to the swapped word, because it is the only word that differs; what the trace adds is where and through which component. In 10 of the 46 `verb_into_adj` keys, a larger path stops earlier, before the trace reaches the swapped word.)
- **After layer 0 the work is mostly local.** On the largest paths, the later heads read `touches` itself, not `kicks`, in nearly every case.
- **Which component finishes the key differs by seed.** Bare grids, `adj_into_verb`: L1H0 and MLP1 on seed 42; L1H1 and MLP1 on seed 43; L2H0 with L1H1 (C1) or MLP1 (C2) on seed 44; L2H0 on seed 45 (one grid); L1H1 on seed 46. Exceptions: the layer 0 MLP leads in C5 on seeds 42 and 43 and in C4 on seed 43, and MLP2 leads in C5 on seed 46.
- **No single path is the whole story.** The largest path from the swapped word makes 27% of the key's change at the median in `adj_into_verb`, and only 12% in `verb_into_adj`, where the trace often stops because the change is spread over many small inputs.

**What it does not show.** The trace is scored by attention score, not by the translation: swapping one of these components alone almost never moves M2. Section 6 tests the layer 0 route on the translation, and it is not enough in every contrast.

All paths: [results/keytrace/keytrace.md](results/keytrace/keytrace.md).

## 6. Is the layer 0 route enough to change the translation?

**What was done.** In one run, both layer 0 heads at `touches` were given the counterfactual's value of the swapped word. Nothing else was replaced, everything after it was computed again, and M2 was read at head-final `dog`:

| Edge in the counterfactual prompt | Edge in the original prompt | Heads |
|---|---|---|
| `<zany(3).v, touches(5).z>` | `<kicks(3).v, touches(5).z>` | L0H0 and L0H1, together |

| Position | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| Original (patched) | `<bos>` | iguana | who | **kicks** | dog | **touches** | tiger | `<sep>` | *dog* | |
| Counterfactual (source) | `<bos>` | iguana | who | **zany** | dog | **touches** | waits | `<sep>` | zany | *dog* |

![The layer 0 route against the full patch](results/summary/layer0_route.png)

**How to read it.** The number is M2. The column "route", left of the black line, is this test. L0, L1 and L2 are the patches of experiment 1, which replace everything at `touches` after that layer. If "route" is as dark as the darkest column to its right, layer 0 alone does the job.

**A check on the code:** replacing the keys as well as the values must give the same result as the L0 column, and the two agree to 0.00001.

**Takeaways** (`adj_into_verb`, offset 0, both variants, the 61 of 75 grids where some patch at the shared verb reaches 0.2):

| Contrast | What stands between the swapped word and the shared verb | Layer 0 values as a share of the best patch at the shared verb, median (range) |
|---|---|---|
| C1, C1-trained | one noun | 1.02 (0.81 to 1.06), 1.01 (0.60 to 1.08) |
| C3, C3-trained | one noun | 0.75 (0.60 to 0.93), 0.67 (0.13 to 0.94) |
| C4 | one noun | 0.43 (0.20 to 0.54) |
| C5 | one noun | 0.51 (0.00 to 0.71) |
| C2, C2-trained | a noun and a relative clause | 0.01 (0.00 to 0.04), 0.02 (0.00 to 0.09) |

- **In C1, layer 0 does all that the shared verb can do.** At the median, the layer 0 heads at `touches` reading `kicks` recover all of the best patch at `touches`.
- **Whether that flips the translation depends on the seed.** M2 of the layer 0 values, and how often the model's top word becomes `touches`:

  | Seed | C1 bare | C1 det | C1-trained bare | C1-trained det |
  |---|---|---|---|---|
  | 42 | 0.41, 20% | 0.31, 3% | 0.21, 0% | 0.28, 5% |
  | 43 | 0.81, 97% | 0.87, 100% | 0.94, 100% | 0.96, 100% |
  | 44 | 0.96, 98% | 0.81, 89% | 0.93, 95% | 0.64, 69% |
  | 45 | n/r | n/r | 0.66, 88% | 0.49, 53% |
  | 46 | 0.74, 96% | 0.70, 94% | 0.42, 34% | 0.38, 23% |

- **In C2, layer 0 does nothing.** M2 stays at 0.00 to 0.06 and the model always keeps predicting `kicks`. This says something on seeds 42, 43 and 44, where the full patch works after layer 1 (seeds 42 and 43) or only after layer 2 (seed 44), so a later layer at `touches` must bring in something more. On seeds 45 and 46 the full patch itself does little in C2, so there is little to recover.
- **The value is what matters in this direction.** Adding the keys changes M2 by at most 0.05.
- **In `verb_into_adj` the value alone is usually not enough,** but values and keys together often are.
- **A possible reading, not tested:** layer 0 can use a nearby word, but skipping over a finished relative clause takes another layer.

All numbers, also for offsets 50 and 99: [results/layer0route/layer0route.md](results/layer0route/layer0route.md).

## Your three hypotheses

| Hypothesis | Verdict so far | Evidence |
|---|---|---|
| 1. Heads move the verb to head-final `dog` | Supported on all five seeds, with different heads | Experiments 2 and 3 |
| 2. The swapped word informs the shared verb, and the translation uses it there | Supported in 61 of 75 grids. The other 14 (no patch at the shared verb reaches 0.2) are mostly seed 44 in C3 to C5 and seeds 45 and 46 in C2. In C1 the layer 0 heads account for the effect; in C2 they do not, and what layer 1 or 2 adds is not named | Experiments 1, 4, 5 and 6 |
| 3. The shared verb changes its key, so that it is chosen or not | Supported as "key, not value"; the size differs by seed (on seed 42 the two layer 2 keys reach at most 0.49 in bare sentences and 0.61 with determiners) | Experiment 4, and the attention shift in experiment 2 |

## Cautions

- **Determiners change some results.** On seed 44, C5, the patch at the shared verb after layer 1 goes from 0.16 (bare) to 0.84 (det). On seed 46, C3-trained, it goes from 0.62 to 0.13.
- **Many means are close to a cut-off.** A value such as 0.52 could fall on either side of 0.5 with a different draw of sentence pairs.
- **Seeds 43, 45 and 46 mistranslate some held-out sentences**, so a few grids rest on few pairs (seed 43 C1: 32; seed 46 C1: 23) or are not reported.

## Waiting on you

Nothing blocks reading the results. One follow-up is proposed:

- **What layers 1 and 2 add in C2.** The same test with the heads of layers 1 and 2 at `touches`: replace what they read from the swapped word and from the words in between, one position at a time and together, with layer 0 left as in the original. It would say whether they read `kicks` itself or go through the word in between.

Settled on 2026-12-23: Q1, Q2, and the README's wording of the 0.55 ceiling in `verb_into_adj` as an observation.

## Where everything is

| What | Where |
|---|---|
| Specification, and the full results of experiment 1 | [README.md](README.md) |
| Interactive page for experiments 1 to 4 | [results/visualization/index.html](results/visualization/index.html) (open from disk): the pictures above for every seed, contrast and head, and the table of every edge |
| Experiment 1, per seed | `results/seed<N>/summary.md`, and one heat map per grid named `<contrast>_<variant>_<direction>_offset<o>.png` |
| Experiments 2 to 4, per seed | `results/seed<N>/attention.md`, `headfinal.md`, `paths.md`, with figures of the same name prefix |
| Experiment 5 | `results/keytrace/`: `keytrace.md`, one `.json` per seed, the two figures |
| Experiment 6 | `results/layer0route/`: `layer0route.md`, one `.json` per seed, the figure |
| Pictures of this page | `results/summary/` (drawn from the saved results by `summary_figures.py`), `results/keytrace/` |
| Design figures | `design/` |
