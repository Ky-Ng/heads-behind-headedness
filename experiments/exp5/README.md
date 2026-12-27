# Experiment 5: which clause does a verb close?

**Status: design confirmed on 2026-12-22, and M2 redefined the same day (section "Measurements"); stages 1 to 3 are done with the redefined M2 (the code, and every grid on seeds 42 to 46); the page of stage 4 was rebuilt on 2026-12-23 for the redefined M2 and the five seeds, and the researcher has not reviewed it yet; stages 5 to 9 (attention, path patching, the head-final patch, the trace of what writes the key, and the layer 0 route test) ran on seeds 42 to 46 on 2026-12-23. Their results are written up in [SUMMARY.md](SUMMARY.md) and in the result folders, and on this page only in short in the section "Summary" (section "Stages").** This experiment is not in the paper. The section "Results" has the full results of the residual-stream grids (stages 2 and 3).

**The first design of M2** was run on seed 42 and replaced, because the head-final words already written decided most of it (section "Results", "The first design"). It stays in the saved files as the relativizer measurement. The page `results/visualization/index.html` shows the redefined M2 for every seed; its section "Why M2 was redefined" and its table view show the relativizer measurement.

## Summary

**Question.** When the toy model translates a head-initial sentence into head-final order, how does it decide which clause a verb closes, and at which position and layer is that decision stored?

**Design.** Two sentences differ in one word, the *swapped word*: an adjective in one, a transitive verb in the other. A later verb, the *shared verb*, is the same word at the same position in both, but it closes a different clause: `dog which angry cat chases vanishes` against `dog which hugs cat chases owl`. Activations of one run (the counterfactual) are copied into the other (the original), and the rest is recomputed.

- **Measurement.** M2 is `logit(swapped verb) − logit(shared verb)`, read where the relative clause's noun has just been written and its verb comes next. It is scaled so that 0 is the original's value and 1 the counterfactual's. A mean of at least 0.5 *carries*. M1 is the same kind of scale for the next head-initial word after the shared verb: a verb, or a noun phrase.
- **Runs.** Eight contrasts (C1 to C5, and trained versions of C1 to C3), with and without determiners (det, bare), 64 sentence pairs each, seeds 42 to 46 at step 75,000. In the direction `adj_into_verb` the adjective sentence is copied into the verb sentence. It is the cleaner direction, because both verbs are in the original.

**Findings** (`adj_into_verb`, position offset 0, over the pairs a seed translates correctly):

1. **Patching the shared verb alone can change which verb the translation writes, but no contrast carries in every seed.** M2 carries after layer 0, 1 or 2 in 5 of 16 reported grids on seed 42, 12 of 15 on seed 43, 9 of 16 on seed 44, 1 of 14 on seed 45 and 9 of 14 on seed 46. The highest mean is 1.01 (seed 43, C3 bare, after layer 1).
2. **The layer differs by seed.** Seeds 42, 43 and 45 never carry after layer 2; seeds 44 and 46 do.
3. **The head-initial prediction changes too.** A patch at the shared verb after layer 2 gives an M1 of at least 0.96 (rounded) on seeds 42, 43, 44 and 46, but 0.18 to 0.65 on seed 45.
4. **The decision reaches the head-final noun in layer 2 or 3.** Every seed has heads in these layers that attend from that noun to the verb written next. Patching the noun after layer 2 gives an M2 of 0.70 to 0.83 on seed 42, 0.96 to 1.02 on seed 43, about 0 on seed 44, and 0.11 to 0.36 on seeds 45 and 46 (bare).
5. **The shared verb acts through its key, not its value.** The key is what a head matches against when it chooses where to attend; the value is what it copies. Over the 150 reported grids of offset 0 (both directions), 94 layers, on all five seeds, are "key" (the two heads' keys at the shared verb move M2 by at least 0.2 and their values do not) and none is "value". In `adj_into_verb` the value test is weak, because those heads barely attend to the shared verb in the original.
6. **The swapped word mostly enters that key through layer 0.** In 93 of the 94 traced keys (both directions) the largest path back to the swapped word starts with a layer 0 head reading its value. The trace scores attention, not the translation.
7. **Whether that layer 0 route is enough depends on the contrast.** With the layer 0 values alone replaced, C1 recovers all of the best patch at the shared verb at the median: M2 is 0.81 to 0.96 on seeds 43 and 44, 0.70 to 0.74 on seed 46, and 0.31 to 0.41 on seed 42 (C1 is not reported on seed 45). In C2, where a relative clause stands between the two words, it gives 0.00 to 0.06.

**Limits.**

- One checkpoint per seed. Why the seeds differ is not examined.
- Seeds 43, 45 and 46 mistranslate some held-out sentences, so 28 of the 480 grids (fewer than 16 kept pairs) are not reported, and a few others rest on few pairs. Several means lie close to a cut-off.
- In the reverse direction, `verb_into_adj`, M2 at the shared verb is at most 0.55, and the swapped verb becomes the top prediction in at most 0.11 of the pairs of a grid.
- Not tested: what layers 1 and 2 add in C2, whether the heads of finding 4 are Experiment 1's Migration Heads, and whether the head-initial and head-final sides use one shared structure.

**Where to look.**

- [SUMMARY.md](SUMMARY.md): the short version with pictures, one section per experiment.
- [results/visualization/index.html](results/visualization/index.html): the interactive page for the grids, attention, the head-final patch and path patching. Download it and open it from disk.
- `results/seed42/` to `results/seed46/`: `summary.md` (grids), `attention.md`, `headfinal.md`, `paths.md`, and their data.
- [results/keytrace/keytrace.md](results/keytrace/keytrace.md) (finding 6), [results/layer0route/layer0route.md](results/layer0route/layer0route.md) (finding 7) and `results/summary/` (the pictures of SUMMARY.md).
- The section "Commands and files" below: how to run everything, and what each file holds.

## Question

Experiment 4 swapped a determiner for an adjective on one noun. That swap changes the category of one word and leaves the clause tree alone, so nothing after the swapped word has to represent a bracket; `<sep>` could read position 1 directly, and it did.

This experiment swaps one word so that the tree changes and the words after it do not. The **adjective sentence** has an adjective where the **verb sentence** has a transitive verb (the *swapped word*). Every later word up to a **shared verb** is the same word at the same position in both sentences, but the shared verb closes a different clause:

- Adjective sentence: `dog which angry cat chases vanishes`. `cat chases` is the relative clause; `chases` closes it.
- Verb sentence: `dog which hugs cat chases owl`. `hugs cat` is the relative clause; `chases` is the matrix verb, and `cat chases` straddles a clause boundary.

**What the experiment claims.** At which position and layer the model decides which clause the shared verb closes, and (after path patching) which components write that decision. It does not look for a subspace or direction: the patch replaces the whole residual stream at one position and site, and only one word, the shared verb, changes clause between the two sentences. A subspace is a follow-up experiment.

The sense of "constituent" tested is **closure**: when a verb arrives, the model has to decide which open clause it closes. In this grammar that is the one place where a word's clause is not given by a local cue (a relativizer opens a clause; a verb after an embedded clause has to find the clause it belongs to). Two other senses are not tested: a per-word clause label (Experiment 2's six anchor classes already show one for seed 42) and a single position that holds a whole span (Experiment 1 found no backup positions).

Because the shared verb and the words between the swap and it are identical in the two sentences, their residual streams are identical at the embedding. Any difference at a later layer is something the model wrote about the structure.

## The pair

The first contrast, C1, with one column per position (`<bos>` is position 0 and is left out; the head-initial words are positions 1 to n; `<sep>` is n + 1; head-final word `k`, counted from 0, is at position n + 2 + k and is predicted at position n + 1 + k):

| Position | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Adjective sentence | dog | which | **angry** | cat | **chases** | vanishes | `<sep>` | angry | cat | chases | which | dog | vanishes |
| Verb sentence | dog | which | **hugs** | cat | **chases** | owl | `<sep>` | cat | hugs | which | dog | owl | chases |
| Read / patch |  |  | swapped word |  | shared verb; M1 |  | M0 | M2 (verb sentence) | M2 (adjective sentence) |  |  |  |  |

The adjective sentence is F005 `N [N V _] V` with an adjective on the relative clause's subject. The verb sentence is F007 `N [_ V N] V N`.

M2 is read in each sentence where `cat`, the relative clause's noun, has just been written and the clause's verb comes next: position 9 of the adjective sentence (it predicts `chases`) and position 8 of the verb sentence (it predicts `hugs`). M0 is a control, read at position 7 of both. Section "Measurements" defines them.

## Directions

A direction is named counterfactual first: `X_into_Y` copies X's sentence into Y's, which is the original. `adj_into_verb` copies the adjective sentence into the verb sentence; `verb_into_adj` copies the verb sentence into the adjective sentence.

| Direction | Counterfactual (the run patched from) | Original (the run patched into) |
|---|---|---|
| `adj_into_verb` | adjective sentence | verb sentence |
| `verb_into_adj` | verb sentence | adjective sentence |

The two directions were renamed on 2026-12-23: `verb_to_adj` became `adj_into_verb` and `adj_to_verb` became `verb_into_adj`. Experiment 4's `det_to_adj` and `adj_to_det` are named original first and were not renamed.

## What is patched

As in Experiments 1 and 4, the residual stream of the counterfactual run is written into the original run at one position and one site, and the rest of the original run is recomputed. The five sites are the embedding output and the output of each of layers 0 to 3. The patched positions are every head-initial position from 1 to the shared verb, at the same position index in both runs.

The figure shows one cell of the grid for C1, direction `verb_into_adj`: the shared verb, position 5, after layer 1.

![C1, verb_into_adj](design/C1_verb_into_adj.png)

How to read the figure:

- Blue is the original run, pink the counterfactual run. Bold words in panel a are the swapped word.
- The black arrow is the patch.
- In panel a, the solid outline in each run is the relative clause's noun, the last word of the input where M2 is read in that run. The dashed outline after it is the word that run has next: `chases` in the adjective sentence, `hugs` in the verb sentence. The two outlines are one column apart, although the two sentences of C1 have one length.
- A grey line from the top of a column to the next token says that this column predicts that token, and that token is dashed. Panel b has the line of M2 at the counterfactual's own position (8 here): the value 1 of the normalized M2 is read there. Panel c has the line of M2 at the original's position (9 here) and the line of M1 at the shared verb. The figures of C4 and C5, where M1 is not reported, have only M2's lines and dashed tokens.
- The purple arrow and the two `?` cells are the hypothesis under test, not a result: if the Migration Heads at position 9 find `chases` through something written at position 5, the patch changes what position 9 predicts.

| Positions | What a patch there means |
|---|---|
| Before the swapped word (1, 2 in C1) | Both runs are identical here, so every cell is 0 by construction. A check on the code. |
| The swapped word (3) | Carries the whole difference, including the identity of the verb sentence's verb. |
| Between the swap and the shared verb (4) | Same word in both runs: only structure can differ. |
| The shared verb (5) | Same word in both runs: only structure can differ. This is the column the experiment is about. |

Positions after the shared verb hold different words in the two sentences, and the head-final sides have different prefixes, so they are not patched.

## Measurements

Each measurement is a metric computed from the logits at one named position of the patched run. Every measurement is normalized as `(value patched − value original) / (value counterfactual − value original)`: 0 = the original's value, 1 = the counterfactual's. The patched run and the original are read at the original's position; the counterfactual's value is read in the counterfactual's own unpatched run, at the counterfactual's own position.

Let `j` be the index (counted from 0) of the shared verb in the adjective sentence's head-final string. In every pair of every contrast and variant, the head-final words of the two sentences are the same before index `j − 2`, and then (`contrasts.layout` asserts it for every pair):

| Head-final word | `j − 2` | `j − 1` | `j` |
|---|---|---|---|
| Adjective sentence | angry | cat | **chases** |
| Verb sentence | cat | **hugs** | which |

In C1 `j` is 2, so these are the first three head-final words. After the relative clause's noun (`cat`) each sentence writes the clause's verb: the shared verb in the adjective sentence, the swapped verb in the verb sentence.

### M2, the primary measurement: which verb follows the relative clause's noun

**Redefined on 2026-12-22.** The first design read M2 where head-final word `j` is predicted in both sentences, and there the two sentences have already been given different head-final words and are one word out of step, so the words already written decide most of it, and no head-initial cell of the saved grids brings it near 1 (section "Results", "The first design"). M2 now aligns the two sentences by the relative clause's noun instead of by word count.

- **Read at** the position where the relative clause's noun has just been written and its verb comes next. In the adjective sentence that is n + 1 + `j`, which predicts head-final word `j`, the shared verb. In the verb sentence it is n + `j`, which predicts head-final word `j − 1`, the swapped verb. n is the sentence's number of head-initial words, and the last word of the input is the same noun at both positions. In C1 that is position 9 of the adjective sentence and position 8 of the verb sentence.
- **Metric.** `LD = logit(swapped verb) − logit(shared verb)` at that position, normalized as above. It is negative where the model prefers the shared verb, as the adjective sentence asks, and positive where it prefers the swapped verb, as the verb sentence asks.
- **Verdict.** A cell *carries* when its mean over the kept pairs is at least 0.5 and is *partial* when it is at least 0.2, Experiment 4's cut-offs. A cell that carries means that patching this one cell is enough to move the prediction to the other sentence's side: the information that separates the two sentences is at that position and site, and the model uses it.
- **Reported beside it:** the raw difference in the original's favour (`logit(original's gold word) − logit(counterfactual's gold word)`, positive when unpatched) before and after the patch; and which word is the top prediction after the patch (the original's gold word, the counterfactual's gold word, or another word), as rates over the kept pairs. The gold word is the shared verb for the adjective sentence and the swapped verb for the verb sentence. The rate of the counterfactual's gold word is the *flip rate*.
- **Which other word.** The `.npz` of a grid holds the top prediction of every pair and cell. Each record names, for every cell where another word is the top prediction of at least 5% of the kept pairs, the most frequent such words (at most three) with their shares of the kept pairs, and the kind of word each is: a relativizer of the original's sentence, the noun, the adjective, another verb of the original's sentence, a word absent from the original, or another word of the original (a determiner, another noun, `<sep>`; this sixth kind is an addition to the five of the redefinition). A named word has the kind it is in most of the pairs that predict it, so it can be of another kind in some of them. The record also has the share of the kept pairs per kind of word, counted pair by pair with what the word is in that pair (also an addition), because every pair has its own words and one word's share is small.
- **Known limit.** In `verb_into_adj` the swapped verb does not occur in the adjective sentence, so a patch has to bring the identity of that verb as well as the clause decision. A cell at the shared verb that does not carry in that direction therefore does not show that the translation leaves the shared verb's position unused. `adj_into_verb`, where both verbs are in the original, is the cleaner direction for the shared verb's column. The swapped word's own column mixes the clause decision with the identity of the swapped word. In the five seeds the mean of M2 at the shared verb in `verb_into_adj` is at most 0.55, and with the patch at the shared verb the top prediction becomes the swapped verb in at most 0.11 of the kept pairs of a grid (section "Results"). That 0.5 is an observation, not a bound: a patch at the shared verb alone does move the swapped verb's logit, up or down depending on the grid.

The two positions of M2 are n + 1 + `j` of the adjective sentence and n + `j` of the verb sentence, so how far apart they are depends on the two lengths. In the bare variant the two sentences of C1 to C3 have the same length, and the adjective sentence's position is one higher; in the other contrasts the adjective sentence is one word longer and its position is two higher. In the det variant C4, C5 and the trained versions are as in the bare variant, and in C1 to C3 the verb sentence is the longer one (its matrix object takes a determiner; the adjective sentence has no such noun), so there the two positions are the same number. Each sentence is always read at its own position.

What a cell that carries looks like, in C1:

| | `verb_into_adj` | `adj_into_verb` |
|---|---|---|
| Original | `dog which angry cat chases vanishes` | `dog which hugs cat chases owl` |
| Head-final words already given | `angry cat` | `cat` |
| Read at | position 9 (head-final `cat`) | position 8 (head-final `cat`) |
| Original's next word | `chases` | `hugs` |
| Next word if the cell carries | `hugs` | `chases` |
| The counterfactual's value is read at | position 8 of the verb sentence | position 9 of the adjective sentence |

In `adj_into_verb` a cell that carries makes the model write `chases` as the relative clause's verb in place of `hugs`; both words are in the verb sentence. In `verb_into_adj` it would make the model write `hugs`, which the adjective sentence does not contain: that is the limit above. In `adj_into_verb` M2's `LD` is the first design's "second number" (the same two logits at the same position), now normalized; there is no separate second number any more.

### M0, a control that the patch works

- **Read at** the position that predicts head-final word `j − 2`: n + `j` − 1 in each sentence (position 7, `<sep>`, in both sentences of C1). Word `j − 2` is the first head-final word on which the two translations differ: the adjective in the adjective sentence, the noun in the verb sentence. All head-final words before it are identical in the two sentences.
- **Metric.** `LD = logit(noun) − logit(adjective)` at that position, normalized as above.
- **Expected** near 1 at the swapped word at the embedding and after layer 0, and near 0 at the shared verb at every site. At the swapped word it falls in the upper layers and is 0 after layer 3 by construction. Section "Results" has its values by site: it is 0.98 to 1.06 after layer 0 in every reported grid, and lower at the embedding in some grids of seeds 44 and 45. It shows that the patch at the swapped word moves the translation. It has no verdict and no part in the reading of the shared verb.

### M1, also reported: head-initial prediction after the shared verb

- **Read at** the shared verb's own position: position 5 in C1.
- **Metric.** `D = log P(any verb) − log P(any determiner, adjective or noun)` of the next-token distribution, summing probability over all tokens of the class (both numbers). In the adjective sentence a verb must follow (`vanishes`); in the verb sentence the object follows (`owl`). Adverbs can follow in both and are left out. Normalized as `(D patched − D original) / (D counterfactual − D original)`: 0 = the original's value, 1 = the counterfactual's. It is a class-level version of LogitDif, because the next head-initial word is not unique.
- **Verdict.** The same cut-offs, 0.5 and 0.2.
- **Where.** C1, C2, C3 and their trained versions. Not C4 (a verb follows the shared verb in both sentences) and not C5 (the verb sentence ends at the shared verb, and `<sep>` is not in the training loss).

### The relativizer measurement: the first design's M2, for the record

- **Read at** the position that predicts head-final word `j` in both sentences: n + 1 + `j` of each (position 9 in both sentences of C1). In the adjective sentence that is M2's position; in the verb sentence it is one after M2's.
- **Metric.** `LD = logit(relativizer) − logit(shared verb)` at that position, normalized as above. The relativizer is the one that follows the shared verb in the adjective sentence's translation; it is the verb sentence's head-final word `j`.
- It stays in the saved files under the name `mrel`: mean and standard deviation per cell, and its unpatched values. `summary.md` has it in one table per grid. It gets no verdict in any summary.

### Checks

- Before the swapped word the two runs are identical, so every cell there is 0 by construction, for M2, M0, M1 and the relativizer measurement.
- M1 at the shared verb after layer 3 is 1 by construction (the logits at that position are then the counterfactual's).
- After layer 3, M2, M0 and the relativizer measurement are 0 at every patched position by construction: the last layer's output at a head-initial position reaches only that position's own logits. The tests check it; the summaries do not list it.
- Seed 42 only: the attention of layer 1 head 0 from the shared verb, on the relativizer in the adjective sentence and on the verb itself in the verb sentence (Experiment 2's anchor rule). Not a result of this experiment, since other seeds need not have that head.

## How a cell is read

The cells that matter are the shared verb after layer 1 and after layer 2. Experiment 1 found verbs to move mostly through the two layer 2 heads (0.79), which read the residual stream after layer 1, and the rest through layer 3 head 1, which reads it after layer 2.

| M1 at the shared verb | M2 at the shared verb | Reading |
|---|---|---|
| at least 0.5 | carries | One structure serves head-initial prediction and translation, as Fig 2 of the paper claims. |
| at least 0.5 | does not carry | The bracket is at the shared verb, and the translation does not use it. |
| below 0.2 | carries | The translation uses the shared verb's position; head-initial prediction settles later, in layers 2 and 3. |
| below 0.2 | does not carry | The bracket is not at the shared verb within the depth budget. The head-final side reads the swapped word directly, as `<sep>` did in Experiment 4. |

For M2, `adj_into_verb`, where both verbs are in the original, is the cleaner direction for the shared verb's column. In `verb_into_adj` the swapped verb does not occur in the original, so "does not carry" at the shared verb in that direction does not show that the translation leaves the shared verb's position unused (section "Measurements", known limit). The swapped word's column mixes the clause decision with the identity of the swapped word, in both directions. M0 is a control and has no part in this reading.

## The eight contrasts

The swap exists wherever the swapped clause sits inside a subject whose verb is still to come: the matrix subject, or the subject of an object-gap clause. On a clause that modifies an object with nothing pending above it, as in (0,1), the verb sentence ends at the clause's object and there is no shared verb.

| | The shared verb closes, in the adjective / verb sentence | Adjective sentence | Verb sentence | In the training mixture |
|---|---|---|---|---|
| C1 | relative clause 1 / matrix clause | F005 + adj | F007 | neither |
| C2 | relative clause 1 / matrix clause, after an inner clause | F030 + adj | F037 | adjective sentence only |
| C3 | relative clause 2 / matrix clause | F032 + adj | F039 | adjective sentence only |
| C4 | relative clause 2 / relative clause 1, on the subject | F034 + adj | F033 | both |
| C5 | relative clause 2 / relative clause 1, on the object | F050 + adj | F049 | both |
| C1-trained | as C1, inside (1,2) | F081 + adj | F079 | both |
| C2-trained | as C2, inside (2,1) | F062 + adj | F061 | both |
| C3-trained | as C3, inside (2,1) | F068 + adj | F067 | both |

The trained versions add a matrix object with relative clauses after the shared verb, so that both sentences are constructions of the training mixture. Up to the shared verb they are the same words at the same positions as C1 to C3, so the cells patched from, and M1, are those of C1 to C3; only the head-final measurements (M2, M0 and the relativizer measurement) can differ. They exist because seeds 43, 45 and 46 mistranslate some held-out sentences of C1 to C3 (section "Unpatched check"), and all five seeds translate the trained versions. In C4, C5 and the trained versions the adjective sentence is one word longer than the verb sentence, in both variants. In C1 to C3 the two sentences have the same length in the bare variant, and the verb sentence is one word longer in the det variant.

Example sentences use one word assignment (`contrasts.EXAMPLE`) in the bare variant; the tables and figures below are written by `design_figures.py` from the grammar. Each figure shows the patch at the shared verb after layer 1, direction `verb_into_adj`.

<!-- contrasts:start -->
### C2: `chases` closes relative clause 1 in the adjective sentence, the matrix clause in the verb sentence; after an inner clause

The adjective sentence is F030 `N [N [_ V] V _] V` with an adjective (in the training mixture); the verb sentence is F037 `N [_ V N [_ V]] V N` (held out).

| Position | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Adjective sentence | dog | which | **angry** | cat | who | naps | **chases** | vanishes | `<sep>` | naps | who | angry | cat | chases | which | dog | vanishes |
| Verb sentence | dog | which | **hugs** | cat | who | naps | **chases** | owl | `<sep>` | naps | who | cat | hugs | which | dog | owl | chases |
| Read / patch |  |  | swapped word |  |  |  | shared verb; M1 |  |  |  | M0 | M2 (verb sentence) | M2 (adjective sentence) |  |  |  |  |

M2: `logit(hugs) − logit(chases)` where `cat` has just been written, position 13 of the adjective sentence (head-final word 4, `chases`, is predicted) and position 12 of the verb sentence (head-final word 3, `hugs`, is predicted). M0, the control: `logit(cat) − logit(angry)` where head-final word 2 is predicted, position 11 of both sentences. M1: `log P(verb) − log P(Det, Adj, N)` of the next word at position 7 of both sentences. For the record, the relativizer measurement: `logit(which) − logit(chases)` where head-final word 4 is predicted, position 13 of both sentences.

![C2, verb_into_adj](design/C2_verb_into_adj.png)

### C3: `chases` closes relative clause 2 in the adjective sentence, the matrix clause in the verb sentence

The adjective sentence is F032 `N [_ V N [N V _]] V` with an adjective (in the training mixture); the verb sentence is F039 `N [_ V N [_ V N]] V N` (held out).

| Position | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Adjective sentence | dog | which | sees | cat | who | **angry** | owl | **chases** | vanishes | `<sep>` | angry | owl | chases | who | cat | sees | which | dog | vanishes |
| Verb sentence | dog | which | sees | cat | who | **hugs** | owl | **chases** | bird | `<sep>` | owl | hugs | who | cat | sees | which | dog | bird | chases |
| Read / patch |  |  |  |  |  | swapped word |  | shared verb; M1 |  | M0 | M2 (verb sentence) | M2 (adjective sentence) |  |  |  |  |  |  |  |

M2: `logit(hugs) − logit(chases)` where `owl` has just been written, position 12 of the adjective sentence (head-final word 2, `chases`, is predicted) and position 11 of the verb sentence (head-final word 1, `hugs`, is predicted). M0, the control: `logit(owl) − logit(angry)` where head-final word 0 is predicted, position 10 of both sentences. M1: `log P(verb) − log P(Det, Adj, N)` of the next word at position 8 of both sentences. For the record, the relativizer measurement: `logit(who) − logit(chases)` where head-final word 2 is predicted, position 12 of both sentences.

![C3, verb_into_adj](design/C3_verb_into_adj.png)

### C4: `chases` closes relative clause 2 in the adjective sentence, relative clause 1 in the verb sentence; on the subject

The adjective sentence is F034 `N [N [N V _] V _] V` with an adjective (in the training mixture); the verb sentence is F033 `N [N [_ V N] V _] V` (in the training mixture).

| Position | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Adjective sentence | dog | which | cat | who | **angry** | owl | **chases** | follows | vanishes | `<sep>` | angry | owl | chases | who | cat | follows | which | dog | vanishes |
| Verb sentence | dog | which | cat | who | **hugs** | owl | **chases** | vanishes | `<sep>` | owl | hugs | who | cat | chases | which | dog | vanishes | | |
| Read / patch |  |  |  |  | swapped word |  | shared verb |  | M0 (verb sentence) | M2 (verb sentence); M0 (adjective sentence) |  | M2 (adjective sentence) |  |  |  |  |  |  |  |

M2: `logit(hugs) − logit(chases)` where `owl` has just been written, position 12 of the adjective sentence (head-final word 2, `chases`, is predicted) and position 10 of the verb sentence (head-final word 1, `hugs`, is predicted). M0, the control: `logit(owl) − logit(angry)` where head-final word 0 is predicted, position 10 of the adjective sentence and position 9 of the verb sentence. M1 is not reported: a verb follows the shared verb in both sentences. For the record, the relativizer measurement: `logit(who) − logit(chases)` where head-final word 2 is predicted, position 12 of the adjective sentence and position 11 of the verb sentence.

![C4, verb_into_adj](design/C4_verb_into_adj.png)

### C5: `chases` closes relative clause 2 in the adjective sentence, relative clause 1 in the verb sentence; on the object

The adjective sentence is F050 `N V N [N [N V _] V _]` with an adjective (in the training mixture); the verb sentence is F049 `N V N [N [_ V N] V _]` (in the training mixture).

| Position | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 | 20 | 21 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Adjective sentence | dog | sees | cat | which | owl | who | **angry** | bird | **chases** | follows | `<sep>` | dog | angry | bird | chases | who | owl | follows | which | cat | sees |
| Verb sentence | dog | sees | cat | which | owl | who | **hugs** | bird | **chases** | `<sep>` | dog | bird | hugs | who | owl | chases | which | cat | sees | | |
| Read / patch |  |  |  |  |  |  | swapped word |  | shared verb |  | M0 (verb sentence) | M2 (verb sentence); M0 (adjective sentence) |  | M2 (adjective sentence) |  |  |  |  |  |  |  |

M2: `logit(hugs) − logit(chases)` where `bird` has just been written, position 14 of the adjective sentence (head-final word 3, `chases`, is predicted) and position 12 of the verb sentence (head-final word 2, `hugs`, is predicted). M0, the control: `logit(bird) − logit(angry)` where head-final word 1 is predicted, position 12 of the adjective sentence and position 11 of the verb sentence. M1 is not reported: the verb sentence ends at the shared verb, and `<sep>` is not in the training loss. For the record, the relativizer measurement: `logit(who) − logit(chases)` where head-final word 3 is predicted, position 14 of the adjective sentence and position 13 of the verb sentence.

![C5, verb_into_adj](design/C5_verb_into_adj.png)

### C1-trained: `chases` closes relative clause 1 in the adjective sentence, the matrix clause in the verb sentence; as C1, inside (1,2)

The adjective sentence is F081 `N [N V _] V N [_ V N [_ V]]` with an adjective (in the training mixture); the verb sentence is F079 `N [_ V N] V N [_ V N [_ V]]` (in the training mixture).

| Position | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 | 20 | 21 | 22 | 23 | 24 | 25 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Adjective sentence | dog | which | **angry** | cat | **chases** | admires | owl | who | watches | bird | which | vanishes | `<sep>` | angry | cat | chases | which | dog | vanishes | which | bird | watches | who | owl | admires |
| Verb sentence | dog | which | **hugs** | cat | **chases** | owl | who | watches | bird | which | vanishes | `<sep>` | cat | hugs | which | dog | vanishes | which | bird | watches | who | owl | chases | | |
| Read / patch |  |  | swapped word |  | shared verb; M1 |  |  |  |  |  |  | M0 (verb sentence) | M2 (verb sentence); M0 (adjective sentence) |  | M2 (adjective sentence) |  |  |  |  |  |  |  |  |  |  |

M2: `logit(hugs) − logit(chases)` where `cat` has just been written, position 15 of the adjective sentence (head-final word 2, `chases`, is predicted) and position 13 of the verb sentence (head-final word 1, `hugs`, is predicted). M0, the control: `logit(cat) − logit(angry)` where head-final word 0 is predicted, position 13 of the adjective sentence and position 12 of the verb sentence. M1: `log P(verb) − log P(Det, Adj, N)` of the next word at position 5 of both sentences. For the record, the relativizer measurement: `logit(which) − logit(chases)` where head-final word 2 is predicted, position 15 of the adjective sentence and position 14 of the verb sentence.

![C1-trained, verb_into_adj](design/C1-trained_verb_into_adj.png)

### C2-trained: `chases` closes relative clause 1 in the adjective sentence, the matrix clause in the verb sentence; as C2, inside (2,1)

The adjective sentence is F062 `N [N [_ V] V _] V N [_ V]` with an adjective (in the training mixture); the verb sentence is F061 `N [_ V N [_ V]] V N [_ V]` (in the training mixture).

| Position | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 | 20 | 21 | 22 | 23 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Adjective sentence | dog | which | **angry** | cat | who | naps | **chases** | admires | owl | which | vanishes | `<sep>` | naps | who | angry | cat | chases | which | dog | vanishes | which | owl | admires |
| Verb sentence | dog | which | **hugs** | cat | who | naps | **chases** | owl | which | vanishes | `<sep>` | naps | who | cat | hugs | which | dog | vanishes | which | owl | chases | | |
| Read / patch |  |  | swapped word |  |  |  | shared verb; M1 |  |  |  |  |  | M0 (verb sentence) | M2 (verb sentence); M0 (adjective sentence) |  | M2 (adjective sentence) |  |  |  |  |  |  |  |

M2: `logit(hugs) − logit(chases)` where `cat` has just been written, position 16 of the adjective sentence (head-final word 4, `chases`, is predicted) and position 14 of the verb sentence (head-final word 3, `hugs`, is predicted). M0, the control: `logit(cat) − logit(angry)` where head-final word 2 is predicted, position 14 of the adjective sentence and position 13 of the verb sentence. M1: `log P(verb) − log P(Det, Adj, N)` of the next word at position 7 of both sentences. For the record, the relativizer measurement: `logit(which) − logit(chases)` where head-final word 4 is predicted, position 16 of the adjective sentence and position 15 of the verb sentence.

![C2-trained, verb_into_adj](design/C2-trained_verb_into_adj.png)

### C3-trained: `chases` closes relative clause 2 in the adjective sentence, the matrix clause in the verb sentence; as C3, inside (2,1)

The adjective sentence is F068 `N [_ V N [N V _]] V N [_ V]` with an adjective (in the training mixture); the verb sentence is F067 `N [_ V N [_ V N]] V N [_ V]` (in the training mixture).

| Position | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 | 20 | 21 | 22 | 23 | 24 | 25 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Adjective sentence | dog | which | sees | cat | who | **angry** | owl | **chases** | admires | bird | which | vanishes | `<sep>` | angry | owl | chases | who | cat | sees | which | dog | vanishes | which | bird | admires |
| Verb sentence | dog | which | sees | cat | who | **hugs** | owl | **chases** | bird | which | vanishes | `<sep>` | owl | hugs | who | cat | sees | which | dog | vanishes | which | bird | chases | | |
| Read / patch |  |  |  |  |  | swapped word |  | shared verb; M1 |  |  |  | M0 (verb sentence) | M2 (verb sentence); M0 (adjective sentence) |  | M2 (adjective sentence) |  |  |  |  |  |  |  |  |  |  |

M2: `logit(hugs) − logit(chases)` where `owl` has just been written, position 15 of the adjective sentence (head-final word 2, `chases`, is predicted) and position 13 of the verb sentence (head-final word 1, `hugs`, is predicted). M0, the control: `logit(owl) − logit(angry)` where head-final word 0 is predicted, position 13 of the adjective sentence and position 12 of the verb sentence. M1: `log P(verb) − log P(Det, Adj, N)` of the next word at position 8 of both sentences. For the record, the relativizer measurement: `logit(who) − logit(chases)` where head-final word 2 is predicted, position 15 of the adjective sentence and position 14 of the verb sentence.

![C3-trained, verb_into_adj](design/C3-trained_verb_into_adj.png)
<!-- contrasts:end -->

## Prompts

| Item | Decision |
|---|---|
| Variants | **bare**: no determiners. **det**: a determiner on every noun outside the swapped clause, the same determiner for the same noun in both sentences, e.g. `the dog which angry cat chases vanishes` against `the dog which hugs cat chases every owl`. |
| Fixed | All nouns singular; no adverbs; the swap is always adjective for transitive verb; no open-class word occurs twice in a sentence. |
| Pairs | 64 per contrast and variant. Pair `i` uses the same words in every contrast and variant (one seeded stream), so C1 and C1-trained share their subject side word for word. |
| Offsets | 0, 50 and 99. Offset 0 gives the verdict and the figures; 50 and 99 check that the result does not depend on absolute position. |
| Seeds | 42 to 46, step 75,000. |
| Mistranslated pairs | A pair is dropped when either of its sentences is mistranslated at the offset of the run (top prediction at `<sep>` and at every head-final position but the last, given the correct prefix). A grid with fewer than 16 kept pairs is not reported: its heat map and its cells on the page are blank, with the kept count stated. |

## Unpatched check

`run_unpatched_check.py` runs the 64 pairs of every contrast in both variants (the sampler's pairs, the ones the grids use) through each seed at position offset 0, without any intervention. It writes `design/unpatched_check.md`, which has every number per seed, contrast and variant, and from that page the block below, between the two `unpatched` markers. A pair is kept when both of its sentences are translated exactly; the count is the same for both directions of a grid.

<!-- unpatched:start -->
Pairs with both sentences translated exactly, of 64, variant `bare`:

| Seed | C1 | C2 | C3 | C4 | C5 | C1-trained | C2-trained | C3-trained |
|---|---|---|---|---|---|---|---|---|
| 42 | 64 | 64 | 64 | 64 | 64 | 64 | 64 | 64 |
| 43 | 32 | 8 | 42 | 64 | 64 | 64 | 64 | 64 |
| 44 | 64 | 64 | 64 | 64 | 64 | 64 | 64 | 64 |
| 45 | 5 | 64 | 64 | 64 | 64 | 64 | 64 | 64 |
| 46 | 23 | 64 | 64 | 64 | 64 | 64 | 64 | 64 |

Pairs with both sentences translated exactly, of 64, variant `det`:

| Seed | C1 | C2 | C3 | C4 | C5 | C1-trained | C2-trained | C3-trained |
|---|---|---|---|---|---|---|---|---|
| 42 | 64 | 64 | 64 | 64 | 64 | 64 | 64 | 64 |
| 43 | 64 | 64 | 64 | 64 | 64 | 64 | 64 | 64 |
| 44 | 64 | 64 | 64 | 64 | 64 | 64 | 64 | 64 |
| 45 | 9 | 64 | 64 | 64 | 64 | 64 | 64 | 64 |
| 46 | 64 | 0 | 10 | 64 | 64 | 64 | 64 | 64 |

- **Blank grids at offset 0** (fewer than 16 kept pairs; the kept count is in parentheses): bare seed 43 C2 (8); bare seed 45 C1 (5); det seed 45 C1 (9); det seed 46 C2 (0); det seed 46 C3 (10).
- **Reported with fewer than 64 pairs:** bare seed 43 C1 (32); bare seed 43 C3 (42); bare seed 46 C1 (23).
- **Which sentence is mistranslated** (translated, of 64): bare seed 43 C1: verb sentence 32; bare seed 43 C2: verb sentence 8; bare seed 43 C3: verb sentence 42; bare seed 45 C1: adjective sentence 6, verb sentence 35; det seed 45 C1: adjective sentence 63, verb sentence 9; bare seed 46 C1: verb sentence 23; det seed 46 C2: verb sentence 0; det seed 46 C3: verb sentence 10. Every one of these sentences is of a held-out frame.
- **Translated in full**, both variants: every contrast by seeds 42 and 44; by every seed, C4, C5, C1-trained, C2-trained and C3-trained.
- The ranges below are over the seeds, contrasts and variants with at least 16 kept pairs; each mean is over the kept pairs of one seed, contrast and variant.
- **M1's `D` separates the two sentences** on C1 to C3 and their trained versions: its mean is +8.3 to +10.3 in the adjective sentence and −9.1 to −8.4 in the verb sentence. It is positive in the adjective sentence and negative in the verb sentence for every kept pair of every seed, so each seed has the closure decision at the shared verb's own position by the last layer.
- On C4, where M1 is not reported (a verb follows the shared verb in both sentences), the mean of `D` is +9.4 to +10.3 in the adjective sentence and +8.3 to +8.8 in the verb sentence.
- On C5, where M1 is not reported (the verb sentence ends at the shared verb, and `<sep>` is not in the training loss), the mean of `D` is +9.4 to +10.2 in the adjective sentence and +0.1 to +0.9 in the verb sentence.
- **M2's `LD = logit(swapped verb) − logit(shared verb)`**, read where the relative clause's noun has just been written, every contrast: its mean is −17.1 to −13.2 in the adjective sentence and +12.4 to +17.0 in the verb sentence; negative in the adjective sentence and positive in the verb sentence for every kept pair.
- **M0's `LD = logit(noun) − logit(adjective)`**, the control, read where the first head-final word on which the two translations differ is predicted, every contrast: its mean is −25.6 to −19.7 in the adjective sentence and +21.6 to +25.8 in the verb sentence; negative in the adjective sentence and positive in the verb sentence for every kept pair.
- The relativizer measurement's `LD = logit(relativizer) − logit(shared verb)` (the first design's M2, for the record), read where head-final word `j` is predicted, every contrast: its mean is −21.7 to −16.8 in the adjective sentence and +20.6 to +26.9 in the verb sentence; negative in the adjective sentence and positive in the verb sentence for every kept pair.
- **The example pair** of the tables above (`contrasts.EXAMPLE`) is translated in both sentences by every seed in every contrast and variant, except: bare seed 43 C1 (adjective sentence only); bare seed 43 C2 (adjective sentence only); bare seed 43 C3 (adjective sentence only); bare seed 45 C1 (verb sentence only); bare seed 46 C1 (adjective sentence only); det seed 46 C2 (adjective sentence only); det seed 46 C3 (adjective sentence only).
<!-- unpatched:end -->

The counts are those of offset 0. A grid at offset 50 or 99 states its own kept count.

## Results

Stages 2 and 3, run on 2026-12-22 and 2026-12-23 with the redefined M2: 96 grids per seed (8 contrasts, 2 variants, 2 directions, 3 offsets) on seeds 42 to 46, 480 grids in all, 64 pairs each, one checkpoint per seed (step 75,000). Every number of this section is computed from the saved files of the five seeds (`results/seed<seed>/grids.json`, the `.npz` of a grid and `prefix_check.json`) and from `results/limit_split.json`, except where another source is named. The tables were written by a script from those files. The numbers in the sentences were computed by scripts from the same files and typed in by hand; those scripts are not in the repository, and no test checks the sentences. The full numbers of a seed are in its `summary.md`: [42](results/seed42/summary.md), [43](results/seed43/summary.md), [44](results/seed44/summary.md), [45](results/seed45/summary.md), [46](results/seed46/summary.md).

In the tables a cell with three numbers is the mean over the kept pairs with the patch at the shared verb after layer 0 / layer 1 / layer 2. A mean in **bold** carries (at least 0.5) and one in *italics* is partial (at least 0.2). The tables are offset 0 unless their caption or their columns name other offsets. A statement under a table is about that table's offsets unless it names others: "at every offset" was checked at offsets 0, 50 and 99, and "at offset 0" is about offset 0 alone.

![C3, bare, adj_into_verb, offset 0, seed 42](results/seed42/C3_bare_adj_into_verb_offset0.png)

The figure is one grid with every cell: seed 42, C3 bare, `adj_into_verb`, offset 0. Its cell at the shared verb after layer 1 carries with a mean of 0.52, which is within two standard errors of the cut-off ("How firm a verdict is", below).

### What ran and how it was checked

- **Reported grids:** 452 of the 480. A grid with fewer than 16 kept pairs is not reported.
- **Construction checks:** in every reported grid of every seed, every cell before the swapped word is exactly 0 for M2, M0, M1 and the relativizer measurement, and M1 at the shared verb after layer 3 is 1.000000. No reported grid has a missing number.
- **Saved files against each other:** in every record, the means and standard deviations of M2, M0, M1 and the relativizer measurement equal those computed again from the grid's `.npz`, to within 0.0000006; those of the raw difference and of the unpatched logit differences agree to within 0.0000008.
- **Recomputed from the model:** an independent check recomputed 15 grids from the model, three per seed on all five seeds (three of them grids that are not reported), with a second implementation that uses its own forward hooks on the plain Hugging Face model and derives every position from the sentences. Compared with the saved `.npz` and `grids.json`, every measurement agrees to within 0.00002 per kept pair and cell (the largest difference is M2's, 0.000015), and the kept pairs, the reading positions, every top prediction with its role and kind, every verdict and the named words are identical. The second implementation shares the pair sampler, the lexicon and the checkpoint loader (`residualpatching.model.hub_checkpoint`) with the experiment, so it would not catch a wrong mapping from a seed to its checkpoint folder. Its script and its outputs are not in the repository.
- **Heat maps:** six were looked at across the five seeds, one of them a grid that is not reported (seed 45, C1 bare, `verb_into_adj`, offset 0: grey, with its kept count). The independent check looked at eight more (one not reported: seed 43, C3 det, `adj_into_verb`, offset 50) and compared their titles, positions and means with `grids.json`.
- **The split of M2 in `verb_into_adj`** (`run_limit_split.py`, section "M2 at the shared verb") is a separate run of the models: its means of M2 equal the saved means of the same 225 cells to within 0.000001.

Which grids are not reported, with the kept pairs of 64 (each line counts both directions):

| Seed | Reported | Not reported |
|---|---|---|
| 42 | 96 | none |
| 43 | 88 | C2 bare at offset 0 (8); C3 bare at offset 50 (0) and at offset 99 (15); C3 det at offset 50 (15) |
| 44 | 96 | none |
| 45 | 92 | C1 bare at offset 0 (5); C1 det at offset 0 (9) |
| 46 | 80 | C1 bare at offset 50 (1) and at offset 99 (3); C2 det at offsets 0, 50 and 99 (0, 0, 1); C3 det at offsets 0, 50 and 99 (10, 12, 1) |

Every one of them is C1, C2 or C3, whose verb sentence is of a held-out frame. The kept count changes with the offset: seed 45 reports C1 at offsets 50 and 99 (45 to 56 kept) and not at offset 0, and seed 46 reports C1 bare at offset 0 (23 kept) and not at the other two. C4, C5 and the trained versions keep 64 of 64 in every seed at every offset.

### M1: the shared verb's own position after layer 2, in four of five seeds

Ranges over every reported grid where M1 is reported (both variants, both directions, all three offsets):

| Seed | Grids | Shared verb, Layer 0 | Layer 1 | Layer 2 | Swapped word, Embedding | Swapped word, Layers 0 to 2 | Between, any site |
|---|---|---|---|---|---|---|---|
| 42 | 72 | 0.97 to 1.00 | 0.99 to 1.00 | 0.99 to 1.00 | 1.00 to 1.00 | -0.00 to 0.02 | -0.01 to 0.02 |
| 43 | 64 | 0.79 to 1.01 | 0.95 to 1.00 | 0.96 to 1.00 | 1.00 to 1.00 | -0.03 to 0.03 | -0.00 to 0.04 |
| 44 | 72 | 0.07 to 0.98 | 0.41 to 1.01 | 0.96 to 1.01 | 1.00 to 1.00 | -0.01 to 0.78 | -0.00 to 0.03 |
| 45 | 68 | 0.37 to 1.00 | 0.14 to 1.00 | 0.18 to 1.00 | 1.00 to 1.00 | -0.00 to 0.01 | -0.01 to 0.47 |
| 46 | 56 | 0.44 to 1.00 | 0.49 to 1.00 | 0.99 to 1.00 | 1.00 to 1.00 | -0.00 to 0.02 | -0.00 to 0.04 |

The trained versions keep all 64 pairs in every seed, so they show every seed. Up to the shared verb they are the same cells as C1 to C3; where C1 to C3 also keep 64 pairs their M1 is the same number, and with fewer kept pairs it differs by at most 0.05 (at every offset). The two tables are offset 0. `adj_into_verb`:

| Contrast | Variant | Seed 42 | Seed 43 | Seed 44 | Seed 45 | Seed 46 |
|---|---|---|---|---|---|---|
| C1-trained | bare | **0.99** / **1.00** / **1.00** | **0.97** / **1.00** / **1.00** | 0.20 / *0.48* / **1.00** | **0.91** / **0.80** / **0.65** | **0.92** / **0.93** / **1.00** |
| C1-trained | det | **0.98** / **1.00** / **1.00** | **0.98** / **1.00** / **1.00** | 0.12 / *0.41* / **1.00** | **0.86** / **0.73** / *0.47* | **0.90** / **0.90** / **1.00** |
| C2-trained | bare | **0.99** / **0.99** / **0.99** | **0.98** / **0.95** / **0.96** | **0.89** / **0.98** / **0.96** | **0.99** / 0.14 / 0.18 | **0.95** / **0.95** / **0.99** |
| C2-trained | det | **0.98** / **0.99** / **0.99** | **0.99** / **0.97** / **0.98** | **0.90** / **0.98** / **0.99** | **1.00** / 0.16 / *0.21* | **0.94** / **0.95** / **1.00** |
| C3-trained | bare | **1.00** / **1.00** / **1.00** | **0.98** / **1.00** / **1.00** | **0.82** / **0.97** / **1.00** | *0.46* / *0.42* / *0.43* | **0.97** / **0.96** / **1.00** |
| C3-trained | det | **1.00** / **1.00** / **1.00** | **0.99** / **1.00** / **1.00** | *0.49* / **0.96** / **1.00** | *0.41* / *0.39* / *0.39* | **0.95** / **0.95** / **1.00** |

`verb_into_adj`:

| Contrast | Variant | Seed 42 | Seed 43 | Seed 44 | Seed 45 | Seed 46 |
|---|---|---|---|---|---|---|
| C1-trained | bare | **1.00** / **1.00** / **1.00** | **0.98** / **1.00** / **1.00** | *0.30* / **1.01** / **1.01** | **1.00** / **1.00** / **1.00** | **1.00** / **1.00** / **1.00** |
| C1-trained | det | **1.00** / **1.00** / **1.00** | **1.00** / **1.00** / **1.00** | **0.84** / **1.01** / **1.01** | **1.00** / **1.00** / **1.00** | **1.00** / **1.00** / **1.00** |
| C2-trained | bare | **1.00** / **1.00** / **1.00** | **0.99** / **1.00** / **1.00** | 0.14 / **1.00** / **1.00** | **0.98** / **0.99** / **1.00** | **0.78** / **0.75** / **1.00** |
| C2-trained | det | **1.00** / **1.00** / **1.00** | **0.91** / **0.99** / **0.99** | 0.14 / **1.00** / **1.01** | **0.89** / **0.91** / **0.97** | **0.85** / **0.84** / **1.00** |
| C3-trained | bare | **1.00** / **1.00** / **1.00** | **0.85** / **1.00** / **1.00** | **0.93** / **1.00** / **1.00** | **1.00** / **1.00** / **1.00** | **1.00** / **1.00** / **1.00** |
| C3-trained | det | **1.00** / **1.00** / **1.00** | **0.88** / **1.00** / **1.00** | **0.96** / **1.00** / **1.00** | **1.00** / **1.00** / **1.00** | **1.00** / **1.00** / **1.00** |

- **After layer 2**, M1 at the shared verb is 0.96 or more, to two decimals, in every reported grid of seeds 42, 43, 44 and 46 at every offset (the lowest is 0.9599: seed 44, C2 bare and C2-trained bare in `adj_into_verb` at offset 0). Seed 45 is the exception, in 40 of its 68 grids. In `adj_into_verb` every one of its 34 grids is below 0.96, at every offset: 0.18 to 0.26 in C2, 0.39 to 0.58 in C3 and 0.42 to 0.65 in C1 and C1-trained (C2-trained and C3-trained have the numbers of C2 and C3). In `verb_into_adj` it is 0.97 or more at offset 0, and at offsets 50 and 99 six grids of C2 and C2-trained are at 0.73 to 0.93.
- **After layer 0**, seed 42 is already at 0.97 to 1.00 in every grid at every offset, and seed 43 is at least 0.79. Seed 46 is at least 0.78 at offset 0 and 0.66 at offset 50, and at offset 99 its C2 bare in `verb_into_adj` is at 0.44. Seed 45 is below 0.5 in four grids at each offset (0.37 to 0.46). Seed 44 is below 0.5 in 12, 12 and 8 of its 24 grids at offsets 0, 50 and 99. At offset 0 these are C1 at 0.12 to 0.30 in three of its four grids, C2 in `verb_into_adj` at 0.14 and C3 det in `adj_into_verb` at 0.49, with their trained versions; all of them are at 0.96 or more after layer 2.
- **At the swapped word**, at every offset, M1 is 1.00 at the embedding in every grid of every seed, as it must be: the patched run is then the counterfactual's up to the shared verb. After layer 0 or later it is at most 0.03 in seeds 42, 43, 45 and 46. In seed 44 it is up to 0.78 after layer 0 (C1 in `verb_into_adj`, 0.66 to 0.78 over the three offsets) and at most 0.04 after layer 1.
- **Between the two**, M1 is at most 0.04 in seeds 42, 43, 44 and 46, at every site and offset. In seed 45 it reaches 0.47 (C2 bare in `verb_into_adj` at offset 0, the noun after the swapped word, after layer 2).

So in seeds 42, 43, 44 and 46 a patch of one cell, the shared verb's own position after layer 2, is enough to move the prediction of the next head-initial word to the counterfactual's (0.96 or more at every offset), and in seed 42 the same position after layer 0 is enough. In seed 45 it is not enough in `adj_into_verb`: the patch after layer 2 leaves M1 at 0.18 to 0.65 in every contrast, at every offset. With that cell patched, the run differs from the counterfactual run at the shared verb only in what layer 3 takes from the positions before it, so in seed 45 the rest of M1 comes from there. That follows from how the patch is built; no grid measures which position or which component it is.

### M2 at the shared verb: the main result

**`adj_into_verb`**, the cleaner direction: both verbs are in the original, and a cell that carries means that, on average over the kept pairs, the model now prefers the shared verb as the relative clause's verb (the flip rate below says in how many pairs it becomes the top prediction). Variant bare:

| Contrast | Seed 42 | Seed 43 | Seed 44 | Seed 45 | Seed 46 |
|---|---|---|---|---|---|
| C1 | *0.39* / *0.22* / 0.03 | **0.76** / *0.23* / 0.00 | **0.97** / **0.98** / **0.85** | not reported (5) | **0.72** / **0.56** / 0.08 |
| C2 | 0.01 / *0.49* / 0.04 | not reported (8) | 0.00 / 0.00 / **0.85** | 0.01 / 0.07 / 0.14 | 0.01 / 0.05 / 0.07 |
| C3 | *0.38* / **0.52** / 0.01 | **0.93** / **1.01** / -0.00 | -0.00 / 0.00 / 0.02 | *0.23* / *0.31* / 0.16 | **0.63** / **0.74** / **0.75** |
| C4 | 0.10 / 0.13 / 0.02 | 0.15 / **0.77** / -0.00 | 0.00 / 0.00 / 0.00 | 0.17 / *0.31* / *0.27* | 0.14 / 0.13 / **0.56** |
| C5 | *0.30* / **0.57** / 0.04 | 0.19 / *0.39* / 0.00 | 0.01 / 0.16 / 0.09 | *0.21* / *0.31* / 0.19 | 0.05 / 0.12 / **0.78** |
| C1-trained | 0.20 / 0.19 / 0.01 | **0.93** / **0.84** / 0.00 | **0.94** / **0.99** / **0.98** | **0.64** / *0.35* / 0.14 | *0.39* / 0.19 / 0.09 |
| C2-trained | 0.00 / *0.43* / 0.03 | 0.04 / **0.54** / 0.00 | 0.00 / 0.00 / **0.85** | 0.00 / 0.07 / 0.12 | 0.01 / 0.04 / 0.06 |
| C3-trained | *0.38* / **0.59** / 0.01 | **0.93** / **1.01** / -0.00 | -0.00 / 0.00 / 0.02 | *0.24* / *0.30* / 0.16 | *0.41* / **0.62** / **0.77** |

Variant det:

| Contrast | Seed 42 | Seed 43 | Seed 44 | Seed 45 | Seed 46 |
|---|---|---|---|---|---|
| C1 | *0.30* / *0.38* / 0.03 | **0.84** / **0.61** / 0.00 | **0.80** / **0.99** / **0.91** | not reported (9) | **0.69** / **0.53** / 0.19 |
| C2 | 0.02 / *0.47* / 0.02 | 0.00 / *0.42* / 0.00 | 0.00 / 0.00 / **0.56** | 0.00 / 0.10 / *0.22* | not reported (0) |
| C3 | *0.38* / **0.62** / 0.01 | **0.91** / **1.00** / -0.00 | -0.00 / 0.00 / 0.00 | 0.18 / *0.30* / 0.16 | not reported (10) |
| C4 | 0.15 / *0.25* / 0.02 | **0.51** / **0.92** / -0.00 | -0.00 / 0.02 / 0.04 | 0.18 / *0.42* / *0.36* | 0.15 / 0.20 / **0.65** |
| C5 | 0.18 / *0.44* / 0.02 | 0.20 / *0.33* / 0.00 | 0.00 / **0.84** / *0.35* | *0.22* / *0.32* / 0.18 | 0.09 / *0.28* / **0.79** |
| C1-trained | *0.28* / *0.47* / 0.03 | **0.95** / **0.94** / 0.00 | **0.63** / **1.00** / **0.98** | *0.48* / *0.25* / 0.10 | *0.37* / *0.22* / 0.10 |
| C2-trained | 0.02 / *0.41* / 0.02 | 0.05 / **0.62** / 0.00 | 0.00 / 0.00 / **0.59** | 0.00 / 0.10 / *0.20* | 0.01 / 0.04 / 0.08 |
| C3-trained | *0.45* / **0.71** / 0.01 | **0.84** / **1.00** / -0.00 | -0.00 / 0.00 / 0.00 | *0.21* / *0.32* / 0.18 | 0.06 / 0.13 / **0.52** |

The flip rate, the share of the kept pairs whose top prediction becomes the counterfactual's word (here the shared verb), in the same layout. Variant bare:

| Contrast | Seed 42 | Seed 43 | Seed 44 | Seed 45 | Seed 46 |
|---|---|---|---|---|---|
| C1 | 0.12 / 0.00 / 0.00 | 0.94 / 0.03 / 0.00 | 0.98 / 1.00 / 0.95 | not reported (5) | 0.96 / 0.61 / 0.00 |
| C2 | 0.00 / 0.45 / 0.00 | not reported (8) | 0.00 / 0.00 / 0.88 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| C3 | 0.17 / 0.55 / 0.00 | 1.00 / 1.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.02 / 0.06 / 0.00 | 0.84 / 0.92 / 1.00 |
| C4 | 0.00 / 0.00 / 0.00 | 0.02 / 0.98 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.03 / 0.02 | 0.00 / 0.00 / 0.80 |
| C5 | 0.08 / 0.69 / 0.00 | 0.02 / 0.17 / 0.00 | 0.00 / 0.09 / 0.03 | 0.05 / 0.12 / 0.03 | 0.00 / 0.00 / 0.97 |
| C1-trained | 0.00 / 0.00 / 0.00 | 1.00 / 1.00 / 0.00 | 0.97 / 1.00 / 1.00 | 0.86 / 0.09 / 0.00 | 0.27 / 0.02 / 0.00 |
| C2-trained | 0.00 / 0.20 / 0.00 | 0.00 / 0.66 / 0.00 | 0.00 / 0.00 / 0.89 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| C3-trained | 0.22 / 0.66 / 0.00 | 1.00 / 1.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.03 / 0.06 / 0.00 | 0.33 / 0.77 / 0.98 |

Variant det:

| Contrast | Seed 42 | Seed 43 | Seed 44 | Seed 45 | Seed 46 |
|---|---|---|---|---|---|
| C1 | 0.02 / 0.09 / 0.00 | 0.98 / 0.77 / 0.00 | 0.89 / 1.00 / 0.98 | not reported (9) | 0.94 / 0.67 / 0.00 |
| C2 | 0.00 / 0.36 / 0.00 | 0.00 / 0.30 / 0.00 | 0.00 / 0.00 / 0.59 | 0.00 / 0.00 / 0.02 | not reported (0) |
| C3 | 0.20 / 0.77 / 0.00 | 1.00 / 1.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.06 / 0.00 | not reported (10) |
| C4 | 0.00 / 0.02 / 0.00 | 0.45 / 1.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.02 / 0.30 / 0.06 | 0.00 / 0.00 / 0.98 |
| C5 | 0.02 / 0.30 / 0.00 | 0.03 / 0.11 / 0.00 | 0.00 / 0.86 / 0.30 | 0.03 / 0.17 / 0.00 | 0.00 / 0.09 / 0.95 |
| C1-trained | 0.05 / 0.31 / 0.00 | 1.00 / 1.00 / 0.00 | 0.66 / 1.00 / 1.00 | 0.50 / 0.00 / 0.00 | 0.22 / 0.02 / 0.00 |
| C2-trained | 0.00 / 0.19 / 0.00 | 0.00 / 0.92 / 0.00 | 0.00 / 0.00 / 0.64 | 0.00 / 0.00 / 0.02 | 0.00 / 0.00 / 0.00 |
| C3-trained | 0.38 / 0.94 / 0.00 | 0.98 / 1.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.02 / 0.09 / 0.00 | 0.00 / 0.02 / 0.55 |

How many of the reported grids of offset 0 (both variants) carry, are partial, or neither at the shared verb:

| Seed | Grids | Layer 0: carries / partial / neither | Layer 1 | Layer 2 | Grids that carry at some layer | Flip rate, range |
|---|---|---|---|---|---|---|
| 42 | 16 | 0 / 8 / 8 | 5 / 9 / 2 | 0 / 0 / 16 | 5 | 0.00 to 0.94 |
| 43 | 15 | 9 / 0 / 6 | 11 / 4 / 0 | 0 / 0 / 15 | 12 | 0.00 to 1.00 |
| 44 | 16 | 4 / 0 / 12 | 5 / 0 / 11 | 8 / 1 / 7 | 9 | 0.00 to 1.00 |
| 45 | 14 | 1 / 6 / 7 | 0 / 10 / 4 | 0 / 4 / 10 | 1 | 0.00 to 0.86 |
| 46 | 14 | 3 / 3 / 8 | 4 / 2 / 8 | 7 / 0 / 7 | 9 | 0.00 to 1.00 |

The same count at the three offsets, for both directions: how many of the reported grids (both variants) carry at the shared verb after layer 0, 1 or 2, and in brackets how many carry after layer 0 / layer 1 / layer 2:

| Seed | `adj_into_verb`, offset 0 | offset 50 | offset 99 | `verb_into_adj`, offset 0 | offset 50 | offset 99 |
|---|---|---|---|---|---|---|
| 42 | 5 of 16 (0 / 5 / 0) | 4 of 16 (2 / 4 / 0) | 5 of 16 (4 / 5 / 0) | 0 of 16 (0 / 0 / 0) | 2 of 16 (2 / 1 / 0) | 1 of 16 (1 / 1 / 0) |
| 43 | 12 of 15 (9 / 11 / 0) | 11 of 14 (6 / 9 / 0) | 11 of 15 (7 / 9 / 0) | 1 of 15 (0 / 1 / 0) | 3 of 14 (1 / 3 / 0) | 2 of 15 (0 / 2 / 0) |
| 44 | 9 of 16 (4 / 5 / 8) | 9 of 16 (4 / 5 / 9) | 9 of 16 (4 / 5 / 8) | 12 of 16 (2 / 8 / 11) | 11 of 16 (3 / 8 / 8) | 11 of 16 (3 / 8 / 10) |
| 45 | 1 of 14 (1 / 0 / 0) | 5 of 16 (4 / 3 / 0) | 6 of 16 (4 / 4 / 0) | 1 of 14 (1 / 1 / 0) | 1 of 16 (1 / 1 / 0) | 2 of 16 (1 / 2 / 0) |
| 46 | 9 of 14 (3 / 4 / 7) | 8 of 13 (1 / 2 / 7) | 7 of 13 (1 / 0 / 6) | 6 of 14 (5 / 6 / 0) | 5 of 13 (4 / 5 / 0) | 4 of 13 (3 / 4 / 0) |

The bullets below are about `adj_into_verb`; the `verb_into_adj` columns are read further down, with that direction's limit.

- **A single cell at the shared verb can carry, in every seed.** Seeds 43, 44 and 46 carry at the shared verb after layer 0, 1 or 2 in 7 to 12 of their 13 to 16 grids at every offset, and seed 42 in 4 or 5 of 16.
- **Seed 45 depends on the offset.** It carries in 1 of 14 grids at offset 0, and in 5 and 6 of 16 at offsets 50 and 99. Most of the difference is C1, which seed 45 does not report at offset 0 (5 and 9 kept pairs) and reports at offsets 50 and 99 (45 to 56 kept): there C1 carries after layers 0 and 1 in both variants (0.57 to 0.83, with flip rates of 0.80 to 1.00). C1-trained carries after layer 0 in the bare variant at offset 0 (0.64) and in both variants at offsets 50 and 99 (0.56 to 0.77). C4 carries after layer 1 in the det variant at offset 50 and in both variants at offset 99 (0.52 to 0.67), and not at offset 0.
- **The flip rate follows the mean.** In the cells that carry it is 0.45 to 1.00 at offset 0, 0.47 to 1.00 at offset 50 and 0.55 to 1.00 at offset 99; in the others it is at most 0.50, 0.55 and 0.52. With the patch at the shared verb, the largest share of the kept pairs of a grid with another word as the top prediction, at any site and offset, is 0.17 (seed 46, C1 bare at offset 0, after layer 1), and it is 0 in seeds 42 to 44; so with a patch there the top prediction in this direction is nearly always one of the two verbs. That is not so for a patch at the swapped word (section "What the top prediction becomes").
- **How firm a verdict is.** A verdict is a cut-off on a mean, and some means sit on the cut-off. Of the 57 cells at the shared verb that carry at offset 0, 7 have a mean within two standard errors of 0.5 (the standard error is the saved standard deviation over the kept pairs divided by the square root of their number), and 3 of the 168 cells that do not carry are within two standard errors below it. Four grids carry through such a cell alone: seed 42, C3 bare (0.52 after layer 1, standard error 0.02, flip rate 0.55; it is one of seed 42's five grids and the grid of the figure above); seed 44, C2 det and C2-trained det (0.56 and 0.59 after layer 2, standard error 0.05); and seed 46, C3-trained det (0.52 after layer 2, standard error 0.02). Between offsets, 10 of the 145 comparisons of a grid with the same grid at offset 0 gain or lose "carries at some layer" (section "Offsets"). Over every reported grid, 93 of the 17,670 cells of M2 have a mean within 0.005 of a cut-off, 51 of them at the shared verb and 38 of those in `verb_into_adj`; the tables print 0.50 both in bold and in italics.
- **The seeds differ in the layer.** No grid of seeds 42, 43 and 45 carries after layer 2 at any offset. Seeds 44 and 46 carry after layer 2 in 6 to 9 grids at every offset.
  - Seed 42: after layer 2 the mean is at most 0.06 at every offset. At offset 0 it carries after layer 1 only (5 grids); at offsets 50 and 99 it also carries after layer 0, in 2 and 4 grids.
  - Seed 43 carries after layers 0 and 1 at every offset. After layer 2 its mean is 0.00 in every grid at every offset.
  - Seed 44 carries after layer 2 as well, and the same contrasts carry at the three offsets (4 / 5 / 8 or 9 cells). At offset 0, C1 and C1-trained carry at all three layers (0.63 to 1.00), C2 and C2-trained after layer 2 alone (0.56 to 0.85, and 0.00 before), C5 det after layer 1 (0.84), and C3 and C4 nowhere (at most 0.04).
  - Seed 46, at offset 0, carries C1 (not C1-trained) after layers 0 and 1 (0.53 to 0.72) and C3, C4, C5 and C3-trained after layer 2 (0.52 to 0.79). C3 bare also carries after layers 0 and 1 (0.63 and 0.74), and C3-trained bare after layer 1 (0.62). At offsets 50 and 99 fewer of its cells carry after layers 0 and 1 (1 and 2 at offset 50, 1 and 0 at offset 99, against 3 and 4 at offset 0), and 7 and 6 carry after layer 2.
  - Seed 45 carries after layer 0 or layer 1 only: in one cell at offset 0 (C1-trained bare after layer 0, 0.64), in 7 cells at offset 50 and in 8 at offset 99, all of them in C1, C1-trained and C4. After layer 2 its largest mean is 0.36, 0.49 and 0.39 at the three offsets. At offset 0 most of its cells after layer 1 are partial (10 of 14).
- **The seeds differ in the contrast.** No contrast carries in every seed that reports it, at any of the three offsets.
  - C3 and C3-trained carry in seeds 42, 43 and 46 and not in 44 and 45, at every offset where they are reported.
  - C1 carries in seeds 43, 44 and 46 at every offset where it is reported, in seed 45 at offsets 50 and 99 (it is not reported at offset 0), and at no offset in seed 42. C1-trained carries in seeds 43, 44 and 45 at every offset and at no offset in seeds 42 and 46.
  - C2 and C2-trained carry in seed 44 at every offset. C2-trained also carries in seed 43 at every offset, and C2 det in seed 43 at offset 50 only (0.54 after layer 1, with 41 kept pairs). In seeds 45 and 46 they are at most 0.10 after layers 0 and 1 at offset 0, and at most 0.18 at the other two offsets.
  - C4 carries in seeds 43 and 46 at every offset, and in seed 45 at offsets 50 and 99.
  - C5 carries in seed 46 at every offset, in seed 44 in the det variant at every offset, and in seed 42 in one variant per offset (bare at offsets 0 and 99, det at offset 50).
- **A contrast and its trained version**, at offset 0, by the largest difference of a mean at the shared verb after layers 0 to 2. C3 and C3-trained differ by at most 0.09, except in seed 46 (0.22). C2 and C2-trained differ by at most 0.06, except in seed 43 det (0.20). C1 and C1-trained differ more. Where both keep all 64 pairs: 0.33 in seed 43 det (0.61 against 0.94 after layer 1), 0.32 in seed 46 det, 0.20 in seed 42 bare, 0.17 and 0.14 in seed 44 (det and bare) and 0.09 in seed 42 det. Where C1 keeps fewer pairs: 0.61 in seed 43 bare (32 kept) and 0.37 in seed 46 bare (23 kept). At offsets 50 and 99 the largest differences are up to 0.49 for C1 and up to 0.18 for C3. The patched cells are the same in the two; the rest of the sentence after the shared verb is not.

**`verb_into_adj`.** Variant bare:

| Contrast | Seed 42 | Seed 43 | Seed 44 | Seed 45 | Seed 46 |
|---|---|---|---|---|---|
| C1 | *0.39* / *0.31* / 0.01 | *0.46* / *0.48* / 0.00 | 0.00 / 0.01 / 0.01 | not reported (5) | *0.49* / **0.51** / 0.16 |
| C2 | *0.33* / *0.37* / 0.01 | not reported (8) | 0.01 / **0.51** / **0.51** | 0.10 / 0.09 / 0.07 | *0.27* / *0.23* / 0.19 |
| C3 | *0.49* / *0.48* / 0.01 | 0.13 / *0.34* / 0.00 | *0.36* / **0.54** / **0.54** | *0.22* / *0.26* / 0.13 | **0.54** / **0.54** / *0.30* |
| C4 | *0.38* / *0.38* / 0.03 | 0.16 / *0.32* / 0.00 | 0.01 / *0.20* / **0.51** | 0.11 / *0.22* / 0.17 | **0.50** / **0.50** / *0.29* |
| C5 | *0.29* / *0.32* / 0.04 | *0.25* / *0.42* / 0.00 | 0.02 / *0.42* / **0.50** | *0.23* / *0.24* / 0.06 | *0.22* / *0.42* / *0.40* |
| C1-trained | *0.49* / *0.49* / 0.02 | *0.49* / *0.50* / 0.00 | 0.00 / 0.09 / 0.06 | **0.51** / **0.51** / 0.18 | *0.48* / *0.48* / 0.09 |
| C2-trained | *0.47* / *0.48* / 0.02 | *0.46* / *0.47* / 0.00 | 0.04 / **0.52** / **0.52** | *0.27* / *0.30* / *0.21* | *0.37* / *0.31* / *0.21* |
| C3-trained | *0.48* / *0.47* / 0.01 | 0.14 / *0.41* / 0.00 | *0.49* / **0.54** / **0.54** | *0.29* / *0.36* / 0.10 | **0.55** / **0.55** / *0.27* |

Variant det:

| Contrast | Seed 42 | Seed 43 | Seed 44 | Seed 45 | Seed 46 |
|---|---|---|---|---|---|
| C1 | *0.47* / *0.43* / 0.01 | *0.49* / **0.51** / 0.00 | 0.03 / 0.06 / 0.05 | not reported (9) | *0.46* / *0.49* / 0.16 |
| C2 | *0.35* / *0.39* / 0.01 | *0.25* / *0.37* / 0.00 | 0.02 / **0.51** / *0.50* | 0.06 / 0.05 / 0.03 | not reported (0) |
| C3 | *0.49* / *0.48* / 0.02 | 0.10 / 0.15 / 0.00 | **0.52** / **0.52** / **0.52** | 0.07 / 0.09 / 0.05 | not reported (10) |
| C4 | *0.29* / *0.32* / 0.02 | 0.09 / *0.24* / 0.00 | 0.01 / 0.11 / **0.52** | 0.11 / 0.19 / 0.09 | **0.51** / **0.51** / *0.33* |
| C5 | *0.23* / *0.32* / 0.07 | *0.27* / *0.41* / 0.00 | 0.02 / *0.50* / **0.51** | 0.16 / 0.09 / 0.02 | 0.04 / 0.04 / *0.37* |
| C1-trained | *0.49* / *0.49* / 0.01 | *0.43* / *0.48* / 0.00 | 0.03 / *0.43* / *0.48* | *0.42* / *0.40* / 0.14 | *0.50* / *0.50* / 0.09 |
| C2-trained | *0.45* / *0.47* / 0.02 | *0.27* / *0.33* / 0.00 | 0.04 / **0.51** / **0.51** | *0.21* / *0.20* / 0.14 | *0.37* / *0.33* / 0.12 |
| C3-trained | *0.48* / *0.48* / 0.02 | 0.10 / 0.17 / 0.00 | **0.52** / **0.52** / **0.52** | 0.17 / *0.23* / 0.07 | **0.54** / **0.54** / *0.31* |

| Seed | Grids | Layer 0: carries / partial / neither | Layer 1 | Layer 2 | Grids that carry at some layer | Flip rate, range |
|---|---|---|---|---|---|---|
| 42 | 16 | 0 / 16 / 0 | 0 / 16 / 0 | 0 / 0 / 16 | 0 | 0.00 to 0.11 |
| 43 | 15 | 0 / 9 / 6 | 1 / 12 / 2 | 0 / 0 / 15 | 1 | 0.00 to 0.06 |
| 44 | 16 | 2 / 2 / 12 | 8 / 4 / 4 | 11 / 2 / 3 | 12 | 0.00 to 0.02 |
| 45 | 14 | 1 / 6 / 7 | 1 / 8 / 5 | 0 / 1 / 13 | 1 | 0.00 to 0.05 |
| 46 | 14 | 5 / 8 / 1 | 6 / 7 / 1 | 0 / 8 / 6 | 6 | 0.00 to 0.08 |

- **The limit of this direction.** The swapped verb does not occur in the adjective sentence, so the patch has to bring its identity as well as the clause decision (section "Measurements"). The means stop near 0.5: the largest over every reported grid of every seed and offset is 0.55.
- **The top prediction almost never becomes the counterfactual's word.** The flip rate at the shared verb is at most 0.11 in every reported grid of every seed and offset. At a mean of 0.5 the two verbs are about level, and another word is the top prediction: in the cells that carry by the cut-off, in 0.87 to 1.00 of the kept pairs, at every offset (section "What the top prediction becomes").
- **"Carries" by the cut-off means less here.** At offset 0, 21 cells of seed 44 and 11 of seed 46 at the shared verb have a mean of 0.50 to 0.55 and so carry by the cut-off, with flip rates of at most 0.08 (seeds 43 and 45 have 1 and 2 such cells, seed 42 none). Of these 35 cells, 25 are within two standard errors of 0.5, and so are 33 of the 190 cells that do not carry. At offsets 50 and 99 there are 37 and 35 such cells, again all at 0.50 to 0.55 with flip rates of at most 0.08. They are bold in the tables and counted in the table of the three offsets above; they should be read as "the shared verb is no longer preferred", not as "the swapped verb is written".
- **What does move.** `run_limit_split.py`, an extra check that is not part of the confirmed design, runs the 75 reported `verb_into_adj` grids of offset 0 again with the patch at the shared verb and splits M2 into its two logits ([results/limit_split.md](results/limit_split.md), and unrounded per grid in `results/limit_split.json`). After layer 0 the shared verb's logit changes by −24.7 to +1.3 on average per grid, which gives −0.04 to +0.79 of M2. The swapped verb's logit changes by −7.6 to +8.9, which gives −0.26 to +0.25; it rises in 45 of the 75 grids. The shared verb's part is the larger of the two in absolute value in 64 of the 75 grids. After layers 1 and 2 the swapped verb's part is −0.24 to +0.29. So a patch at the shared verb does move the swapped verb's logit, in either direction, and in most grids more of M2 comes from the shared verb's logit falling than from the swapped verb's logit rising.
- **Layers.** Seeds 42 and 43 are at most 0.07 after layer 2 at every offset, and partial after layers 0 and 1 in most grids (9 to 16 of their 14 to 16 grids per layer and offset). At offset 0, seed 44 is at 0.50 to 0.54 after layer 2 in C2 to C5, C2-trained and C3-trained, and at most 0.09 at every layer in C1 and in C1-trained bare; C1 is the contrast of seed 44 that carries at every layer in `adj_into_verb`. At offsets 50 and 99, seed 44's C2 and C2-trained are at 0.35 to 0.52 after layer 2, and its C1-trained bare is at up to 0.23.
- **The two positions together** (offset 0; the check has no other offset). In the extra check of `run_prefix_check.py`, the swapped word and the shared verb patched together after layer 0 or layer 1 give an M2 of 0.99 to 1.18 in `verb_into_adj`, in every one of the 75 checks of the five seeds. In `adj_into_verb` they give 0.52 to 1.04, below 0.9 in 10 of 150 cells (the lowest are C2 of seed 45 after layer 0).

### M2 at the swapped word and between

The swapped word's column mixes the clause decision with the identity of the swapped word, in both directions, so it is not a result about the clause decision. Ranges over the reported grids of offset 0, both variants. `adj_into_verb`:

| Seed | Grids | Embedding | Layer 0 | Layer 1 | Layer 2 |
|---|---|---|---|---|---|
| 42 | 16 | 0.96 to 1.00 | 0.49 to 0.91 | 0.50 to 0.83 | 0.04 to 0.11 |
| 43 | 15 | 0.98 to 1.00 | 0.49 to 1.00 | 0.50 to 0.95 | -0.00 to -0.00 |
| 44 | 16 | 0.47 to 1.00 | 0.47 to 1.00 | 0.47 to 0.99 | 0.46 to 1.00 |
| 45 | 14 | 0.55 to 1.00 | 0.48 to 0.99 | 0.48 to 0.95 | 0.23 to 0.58 |
| 46 | 14 | 0.73 to 1.00 | 0.44 to 1.00 | 0.45 to 1.00 | 0.06 to 0.44 |

`verb_into_adj`:

| Seed | Grids | Embedding | Layer 0 | Layer 1 | Layer 2 |
|---|---|---|---|---|---|
| 42 | 16 | 0.80 to 1.00 | 0.52 to 0.84 | 0.30 to 0.87 | 0.09 to 0.16 |
| 43 | 15 | 0.97 to 1.00 | 0.06 to 0.96 | -0.01 to 0.88 | -0.01 to 0.03 |
| 44 | 16 | 0.99 to 1.00 | 0.03 to 1.00 | 0.00 to 1.00 | 0.00 to 1.00 |
| 45 | 14 | 0.99 to 1.00 | 0.61 to 0.88 | 0.55 to 0.84 | 0.16 to 0.57 |
| 46 | 14 | 0.98 to 1.16 | 0.20 to 0.92 | 0.14 to 0.83 | 0.03 to 0.57 |

- **At the embedding** M2 is 0.9 to 1.1 in all but 8 of the reported grids of offset 0: C1 bare in `verb_into_adj` of seed 42 (0.80); C1-trained in `adj_into_verb` of seed 44 (0.47 in both variants) and of seed 45 (0.55 and 0.65); and three grids of C1 of seed 46 (0.73, 0.87 and 1.16).
- **After layers 0 and 1**, at offset 0, it spans almost the whole range in every seed, and it differs between contrasts of one seed.
- **After layer 2**, at offset 0, seeds 42 and 43 are at most 0.16. Seed 44 is still at up to 1.00 in both directions, seed 45 at up to 0.58 and seed 46 at up to 0.57.
- **Between the swapped word and the shared verb**, where both runs hold the same word, M2 is at most 0.06 in absolute value in seeds 42 and 44, at every site and offset. Of the 3,380 such cells of the five seeds, 11 are at 0.1 or more in absolute value:
  - seed 43, C2 and C2-trained in `verb_into_adj`, the position two before the shared verb, after layer 0 (6 cells, up to 0.42 at offset 50);
  - seed 46, C1 bare in `adj_into_verb` at offset 0, the noun after the swapped word (3 cells, −0.12 to −0.17);
  - seed 45, C1 bare at offset 50, the same noun after layer 1 (0.12 and −0.10).

### The control M0

Ranges over every reported grid (both directions, all three offsets):

| Seed | Grids | Swapped word, Embedding | Layer 0 | Layer 1 | Layer 2 | Shared verb, largest absolute mean | Between, largest absolute mean |
|---|---|---|---|---|---|---|---|
| 42 | 96 | 0.98 to 1.02 | 0.99 to 1.06 | 0.55 to 1.05 | 0.02 to 0.43 | 0.005 | 0.39 |
| 43 | 88 | 0.99 to 1.01 | 0.98 to 1.03 | 0.29 to 1.03 | 0.00 to 0.11 | 0.107 | 0.64 |
| 44 | 96 | 0.66 to 1.01 | 0.98 to 1.04 | 0.98 to 1.04 | 0.10 to 1.03 | 0.009 | 0.89 |
| 45 | 92 | 0.53 to 1.01 | 0.98 to 1.03 | 0.74 to 1.03 | 0.25 to 0.73 | 0.016 | 0.26 |
| 46 | 80 | 0.96 to 1.01 | 0.99 to 1.04 | 0.99 to 1.04 | 0.75 to 0.98 | 0.007 | 0.04 |

- **After layer 0 at the swapped word**, M0 is 0.98 to 1.06 in every reported grid of every seed at every offset: the patch moves the first head-final word on which the two translations differ.
- **At the embedding** it is 0.96 to 1.02 in seeds 42, 43 and 46. It is below 0.95 in 10 grids of seed 44 (lowest 0.66) and in 8 grids of seed 45 (lowest 0.53); 6 of the 10 and 6 of the 8 are C1-trained in `adj_into_verb`. Why is not examined. A patch at the embedding gives the model an input that neither sentence has (the counterfactual's swapped word, then the original's later words), and no run here separates that from other causes. After layer 0 the same position gives 0.98 to 1.06 in those grids too.
- **In the upper layers** it falls, at a different rate per seed: after layer 2 it is at most 0.11 in seed 43 and still 0.75 to 0.98 in seed 46.
- **At the shared verb** it is at most 0.02 in absolute value at every site, except two cells of seed 43 (C3 det and C3-trained det in `adj_into_verb` after layer 0: 0.11 and 0.08).
- **Between the two** the design states no expectation. It is at most 0.04 in seed 46 and reaches 0.89 in seed 44 (C4 bare in `verb_into_adj`, the noun, after layer 2).

The control behaves as expected after layer 0. A patch at the shared verb alone does not move M0: at most 0.02 in absolute value at every site and offset, except the two cells of seed 43. That does not show that the shared verb's position has no part in the choice between the adjective and the noun: a cell that does not carry does not show that a position is unused.

### What the top prediction becomes

When the top prediction after a patch at the shared verb is neither gold word:

- **In `adj_into_verb`** this is rare: at most 0.17 of the kept pairs of a grid, at any offset.
- **In `verb_into_adj`** it is the usual case after layers 0 and 1. The table has the mean over the reported grids of offset 0 (the range in brackets) of the share of the kept pairs with another word on top, and then the mean share per kind of word.

| Seed | Site | Another word | relativizer of the original | the noun | the adjective | another verb of the original | absent from the original | another word of the original |
|---|---|---|---|---|---|---|---|---|
| 42 | Layer 0 | 0.76 (0.28 to 1.00) | 0.00 | 0.00 | 0.00 | 0.31 | 0.45 | 0.00 |
| 42 | Layer 1 | 0.78 (0.42 to 1.00) | 0.00 | 0.00 | 0.00 | 0.33 | 0.45 | 0.00 |
| 42 | Layer 2 | 0.00 (0.00 to 0.00) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 43 | Layer 0 | 0.41 (0.00 to 1.00) | 0.00 | 0.00 | 0.24 | 0.03 | 0.13 | 0.00 |
| 43 | Layer 1 | 0.70 (0.05 to 1.00) | 0.00 | 0.01 | 0.27 | 0.16 | 0.27 | 0.00 |
| 43 | Layer 2 | 0.00 (0.00 to 0.00) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 44 | Layer 0 | 0.24 (0.00 to 1.00) | 0.00 | 0.00 | 0.00 | 0.01 | 0.23 | 0.00 |
| 44 | Layer 1 | 0.69 (0.00 to 1.00) | 0.09 | 0.01 | 0.00 | 0.02 | 0.58 | 0.00 |
| 44 | Layer 2 | 0.80 (0.00 to 1.00) | 0.07 | 0.00 | 0.00 | 0.01 | 0.72 | 0.00 |
| 45 | Layer 0 | 0.37 (0.00 to 0.94) | 0.00 | 0.00 | 0.00 | 0.25 | 0.12 | 0.00 |
| 45 | Layer 1 | 0.35 (0.00 to 0.94) | 0.00 | 0.00 | 0.00 | 0.20 | 0.16 | 0.00 |
| 45 | Layer 2 | 0.07 (0.00 to 0.56) | 0.00 | 0.00 | 0.00 | 0.06 | 0.01 | 0.00 |
| 46 | Layer 0 | 0.73 (0.05 to 0.95) | 0.00 | 0.00 | 0.00 | 0.20 | 0.52 | 0.00 |
| 46 | Layer 1 | 0.75 (0.03 to 0.95) | 0.00 | 0.00 | 0.00 | 0.21 | 0.53 | 0.00 |
| 46 | Layer 2 | 0.16 (0.00 to 0.61) | 0.00 | 0.00 | 0.00 | 0.02 | 0.14 | 0.00 |

- **What the other word is in its pair** (offset 0, the table). In seeds 42, 45 and 46 the other word is a word absent from the original or another verb of the original's sentence. Seed 43 also writes the adjective again (0.24 to 0.27 on average). Seed 44 writes a relativizer of the original's sentence in 0.07 to 0.09 after layers 1 and 2.
- **Its part of speech** (offset 0). The kinds of the table do not say what part of speech an absent word is. Counted from the saved top predictions (`top_after` in the `.npz` files) with the lexicon, over the kept pairs of all the grids of a seed:
  - Seeds 42, 45 and 46: 0.86 to 1.00 of the other words are verbs of the lexicon. The rest are adverbs, except four predictions of seed 46 (an adjective twice and a relativizer twice).
  - Seed 43: after layer 0, 0.44 are verbs and 0.56 adjectives; after layer 1, 0.64 are verbs and 0.36 adjectives.
  - Seed 44: 1.00, 0.72 and 0.68 are verbs of the lexicon after layers 0, 1 and 2. The rest are relativizers (0.13 and 0.09 after layers 1 and 2) and words that are in the model's vocabulary and in no sentence of the data (`grammar/unused_words.py`): 0.14 and 0.23, mostly `fears` and `fear`. Plural verb forms, which no sentence of the pairs has (all nouns are singular), are 0.94, 0.51 and 0.53 of seed 44's other words; two of them, `escort` and `nudge`, are 166 and 164 of the 823 other words after layer 2. So in seed 44 a large part of the other words is not a verb form that either sentence could have at that place.
- **Named words** (offset 0). Every pair has its own words, so one word's share is usually small: the most frequent named word of a cell has a share of at most 0.20 in seeds 42, 43 and 45. Seed 46 has one word that is the top prediction of more than half of the kept pairs of a grid: `escorts` (0.56 and 0.58, C3-trained det after layers 0 and 1). Seed 44 has four: `fears` (0.62 after layer 1 and 0.91 after layer 2, C5 det), `fear` (0.72, C4 det after layer 2), `hug` (0.55, C2-trained bare after layer 2) and `nudge` (0.52, that is 33 of 64 pairs, in 10 cells of C3 and C3-trained across layers 0 to 2). All five words are absent from the original. At offsets 50 and 99 the largest share is 0.98 and 0.91 in seed 44 (`fear`, C4 det after layer 2) and 0.34 and 0.53 in seed 45 (`nicely`, an adverb, C3-trained bare after layer 1).
- **At the swapped word** it is the other way round.
  - In `verb_into_adj` another word is on top in at most 0.04 of the kept pairs at offset 0, at any site. At offsets 50 and 99 it is at most 0.02 in every grid except C1 of seed 45, which is reported at those offsets only: there another word is on top in 0.54 to 0.86 of the kept pairs at the embedding, and in up to 0.26 after layer 1.
  - In `adj_into_verb` at offset 0 another word is on top in 0.46 to 0.82 of the kept pairs on average after layers 0 and 1. In seeds 42, 44 and 46 it is mostly a word absent from the original (0.31 to 0.64 of the kept pairs). In seed 45 after layer 0 the noun is the most frequent kind (0.31, against 0.17 for an absent word), and in seed 43 after layer 0 the adjective and an absent word are level (0.21 each). After layer 1 an absent word is the most frequent kind in every seed (0.30 to 0.64).

### Offsets

Each grid of offset 50 or 99 is compared with the same grid at offset 0, where both are reported. The table has the largest absolute difference of a mean in any cell and at the shared verb (layers 0 to 2), the median at the shared verb, and how many of the shared verb's cells (layers 0 to 2) have another M2 verdict than at offset 0.

| Seed | Offset | Grids | M2, largest, any cell | M2, largest, shared verb | M2, median, shared verb | M2 verdicts that differ, shared verb | M1, largest, shared verb |
|---|---|---|---|---|---|---|---|
| 42 | 50 | 32 | 0.22 | 0.21 | 0.01 | 15 of 96 | 0.01 |
| 42 | 99 | 32 | 0.26 | 0.26 | 0.01 | 10 of 96 | 0.01 |
| 43 | 50 | 26 | 0.30 | 0.28 | 0.01 | 10 of 78 | 0.12 |
| 43 | 99 | 28 | 0.30 | 0.30 | 0.02 | 8 of 84 | 0.12 |
| 44 | 50 | 32 | 0.28 | 0.22 | 0.01 | 10 of 96 | 0.59 |
| 44 | 99 | 32 | 0.21 | 0.16 | 0.00 | 7 of 96 | 0.35 |
| 45 | 50 | 28 | 0.25 | 0.25 | 0.04 | 14 of 84 | 0.49 |
| 45 | 99 | 28 | 0.26 | 0.25 | 0.04 | 15 of 84 | 0.61 |
| 46 | 50 | 26 | 0.33 | 0.18 | 0.03 | 9 of 78 | 0.18 |
| 46 | 99 | 26 | 0.36 | 0.36 | 0.04 | 16 of 78 | 0.33 |

- **Most cells do not move.** The median difference of M2 at the shared verb is at most 0.04.
- **Some move a lot.** The largest difference at the shared verb is 0.16 to 0.36 per seed and offset. Example: seed 46, C3-trained bare in `adj_into_verb` after layer 1 is 0.62 at offset 0 and 0.26 at offset 99.
- **Verdicts.** 7 to 16 of the 78 to 96 cells at the shared verb change verdict. Whether an `adj_into_verb` grid carries at the shared verb at some layer is the same at offset 0 and at the other offset in 135 of 145 comparisons. The 10 that differ:
  - seed 42: C3 det and C5 bare carry at offset 0 and not at offset 50, and C5 det the other way round;
  - seed 43: C2 det carries at offset 50 only;
  - seed 46: C3-trained det carries at offset 0 and not at offset 99;
  - seed 45: five gains, C4 bare at offset 99, C4 det at offsets 50 and 99, and C1-trained det at offsets 50 and 99.
- **What the comparison leaves out.** A grid that is not reported at offset 0 has nothing to be compared with. That hides the largest change between offsets: C1 of seed 45, which carries in both variants at offsets 50 and 99.
- **M1** at the shared verb moves by at most 0.01 in seed 42, and by up to 0.59 in seed 44 and 0.61 in seed 45.

The design sets no tolerance for the offsets. Whether a grid carries is mostly the same at the three offsets in seeds 42, 43, 44 and 46 (4 or 5, 11 or 12, 9, and 7 to 9 grids); a single cell's mean is not. Seed 45 is the exception: it carries in 1 of 14 grids at offset 0 and in 5 and 6 of 16 at offsets 50 and 99.

### How this reads against the table of "How a cell is read"

The table of that section asks for M1 and M2 at the shared verb after layer 1 and after layer 2. The counts below are the reported grids of `adj_into_verb` at offset 0 in the six contrasts with M1 (both variants), by where M1 is and whether M2 carries. The table of that section has no row for an M1 from 0.2 to 0.5.

| Seed | Site | Grids | M1 at least 0.5, M2 carries | M1 at least 0.5, M2 does not carry | M1 below 0.2, M2 carries | M1 below 0.2, M2 does not carry | M1 from 0.2 to 0.5, M2 carries | M1 from 0.2 to 0.5, M2 does not carry |
|---|---|---|---|---|---|---|---|---|
| 42 | Layer 0 | 12 | 0 | 12 | 0 | 0 | 0 | 0 |
| 42 | Layer 1 | 12 | 4 | 8 | 0 | 0 | 0 | 0 |
| 42 | Layer 2 | 12 | 0 | 12 | 0 | 0 | 0 | 0 |
| 43 | Layer 0 | 11 | 8 | 3 | 0 | 0 | 0 | 0 |
| 43 | Layer 1 | 11 | 9 | 2 | 0 | 0 | 0 | 0 |
| 43 | Layer 2 | 11 | 0 | 11 | 0 | 0 | 0 | 0 |
| 44 | Layer 0 | 12 | 0 | 6 | 4 | 0 | 0 | 2 |
| 44 | Layer 1 | 12 | 0 | 8 | 0 | 0 | 4 | 0 |
| 44 | Layer 2 | 12 | 8 | 4 | 0 | 0 | 0 | 0 |
| 45 | Layer 0 | 10 | 1 | 5 | 0 | 0 | 0 | 4 |
| 45 | Layer 1 | 10 | 0 | 2 | 0 | 4 | 0 | 4 |
| 45 | Layer 2 | 10 | 0 | 1 | 0 | 2 | 0 | 7 |
| 46 | Layer 0 | 10 | 3 | 7 | 0 | 0 | 0 | 0 |
| 46 | Layer 1 | 10 | 4 | 6 | 0 | 0 | 0 | 0 |
| 46 | Layer 2 | 10 | 3 | 7 | 0 | 0 | 0 | 0 |

- **Seed 42.** After layer 1, C3 and C3-trained (4 grids) are in the first row: M1 is at least 0.5 and M2 carries in the same cell. The other 8 do not carry, 7 of them partial. After layer 2 all 12 are in the second row: M1 is 0.99 or more and M2 at most 0.04.
- **Seed 43.** After layer 1, 9 of 11 grids are in the first row, and after layer 0, 8 of 11. After layer 2 all 11 are in the second row (M2 0.00).
- **Seed 44.** After layer 2, C1 and C2 with their trained versions (8 grids) are in the first row and C3 (4 grids) in the second. After layer 1, C1 carries (0.98 to 1.00) with an M1 of 0.41 to 0.48, which the table has no row for. After layer 0, C1 carries with an M1 of 0.12 to 0.20 (below 0.2 before rounding), the third row, in 4 grids.
- **Seed 45.** No grid carries after layer 1 or layer 2, and one is in the first row after layer 0 (C1-trained bare: M2 0.64, M1 0.91). C2 is in the fourth row after layer 1 (M1 0.14 to 0.16); most of the rest has an M1 from 0.2 to 0.5.
- **Seed 46.** After layer 1, 4 of 10 grids are in the first row (C1, C3 bare and C3-trained bare), and after layer 2, 3 (C3 bare and C3-trained); the others are in the second.

The first row at the three offsets: how many grids have a cell at the shared verb with M1 at least 0.5 and M2 carrying, after layer 0, 1 or 2, and in brackets how many after layer 0 / layer 1 / layer 2.

| Seed | Offset 0 | Offset 50 | Offset 99 |
|---|---|---|---|
| 42 | 4 of 12 (0 / 4 / 0) | 3 of 12 (2 / 3 / 0) | 4 of 12 (4 / 4 / 0) |
| 43 | 10 of 11 (8 / 9 / 0) | 9 of 10 (6 / 7 / 0) | 9 of 11 (7 / 7 / 0) |
| 44 | 8 of 12 (0 / 0 / 8) | 8 of 12 (0 / 0 / 8) | 8 of 12 (0 / 0 / 8) |
| 45 | 1 of 10 (1 / 0 / 0) | 4 of 12 (4 / 2 / 0) | 4 of 12 (4 / 2 / 0) |
| 46 | 5 of 10 (3 / 4 / 3) | 4 of 9 (1 / 2 / 3) | 3 of 9 (1 / 0 / 2) |

In seed 45 at offsets 50 and 99 the first-row cells are C1 after layers 0 and 1 (M2 0.57 to 0.83, M1 0.59 to 0.88) and C1-trained after layer 0 (M2 0.56 to 0.77, M1 0.77 to 0.89).

What these numbers support:

- In every seed there are contrasts where one cell, the shared verb's position after one layer, holds both enough to move the prediction of the next head-initial word (M1 at least 0.5) and enough of the clause decision to change which verb the translation writes (M2 carries). That is the first row. In seeds 42, 43, 44 and 46 it is so in 3 to 10 grids at every offset; in seed 45 in 1 of 10 grids at offset 0 and in 4 of 12 at offsets 50 and 99.
- The grids show that the two are at the same position and layer. They do not show that the two are one structure: the patch replaces the whole residual stream of the cell, and the design claims no subspace. The label of the first row, "One structure serves head-initial prediction and translation", is the design's hypothesis for that row, not something these grids establish.
- The second row, "the translation does not use it", must be read per layer. In seeds 42 and 43, at every offset, a patch at the shared verb's position after layer 2 moves the head-initial prediction (M1 0.96 or more) and changes nothing in the translation (M2 at most 0.06), while a patch after layer 1 does change the translation in some grids. That is consistent with a head-final side that reads the shared verb's position before the output of layer 2; it does not show that the translation ignores the position.
- A cell that does not carry is weaker evidence than one that carries. A single-cell patch leaves the run in a state the model does not produce by itself, so "does not carry" does not show that the position is unused.

What is not established:

- **Components.** The grids locate information by position and layer. They do not name the heads or MLPs that write it or read it. That is stage 6.
- **One checkpoint per seed**, at step 75,000, and 64 pairs from one seeded stream. Nothing here says how a seed arrives at its pattern.
- **Why the seeds differ.** The five seeds differ in the layer and in the contrasts that carry, and no contrast carries in every seed at any offset. Which difference between the seeds causes that is not examined.
- **`verb_into_adj`.** Because of its limit, this direction does not test the first or the second row.
- **Seed 45.** At offset 0 its shared-verb cells are mostly partial; at offsets 50 and 99 it carries in C1, C1-trained and C4. Whether one of its grids carries depends on the offset more than in the other seeds, and its C1 has no offset 0 grid to be compared with. In `adj_into_verb` a patch at the shared verb after layer 2 moves its M1 only to 0.18 to 0.65, at every offset. The table does not cover this case.
- **Held-out contrasts.** Seeds 43, 45 and 46 mistranslate part of C1 to C3, so those grids have fewer pairs or are not reported.
- **Position.** Single cells move by up to 0.36 between offsets.
- **Verdicts on a cut-off.** 7 of the 57 carrying cells of `adj_into_verb` at offset 0 are within two standard errors of 0.5, four grids carry through such a cell alone, and 10 of the 145 comparisons between offsets gain or lose "carries at some layer". In seeds 42, 44 and 46, one or two of the grids counted as carrying at offset 0 rest on such a cell.
- **`verb_into_adj` verdicts.** 25 of its 35 carrying cells at offset 0 are within two standard errors of 0.5, and the top prediction there is another word in 0.87 to 1.00 of the kept pairs. Its "carries" is not evidence that the swapped verb is written.

### The first design

The first design read M2 as `logit(relativizer) − logit(shared verb)` where head-final word `j` is predicted in both sentences. At that position the two sentences have already been given different head-final words and are one word out of step, so the words already written decide most of it. The extra check of `run_prefix_check.py`, which is at offset 0 only, shows this in all five seeds: with the whole head-initial side and `<sep>` swapped for the counterfactual's, that measurement is 0.33 to 0.45 in `verb_into_adj` and −0.02 to 0.04 in `adj_into_verb`; with only the head-final words already written swapped, it is 0.96 to 1.02 and 0.55 to 0.67. The whole-side swap is not an upper bound on a patch of one cell, which leaves the run in a mixed state: in the saved grids the largest mean of that measurement in a single cell is 0.53 in `verb_into_adj` (seed 46, C3-trained bare at offset 0, layer 1, the shared verb) and 0.23 in `adj_into_verb` (seed 44, C1-trained det at offset 50, the Embedding, the swapped word), over every reported grid, site, position and offset. The redefined M2 gives 0.97 to 1.13 and 1.00 to 1.01 with the head-initial side swapped (outside 0.98 to 1.02 only in C1 of seed 46), and −0.01 to 0.00 and −0.13 to 0.03 with the head-final words swapped (outside ±0.02 only in C1 of seed 46). The first design's M2 is kept as the relativizer measurement, without verdicts, in every `grids.json`, `.npz` and `summary.md`; the check is in each seed's `prefix_check.md` and `prefix_check.json`.

| Seed | Direction | Checks | Relativizer measurement, head-initial side swapped | Relativizer measurement, head-final words swapped | M2, head-initial side swapped | M2, head-final words swapped | M2, swapped word and shared verb together (Layers 0, 1) | M2, all positions together (Layers 0, 1) |
|---|---|---|---|---|---|---|---|---|
| 42 | `verb_into_adj` | 16 | 0.34 to 0.39 | 0.96 to 1.00 | 1.00 to 1.00 | -0.00 to 0.00 | 1.00 to 1.00 | 1.00 to 1.00 |
| 42 | `adj_into_verb` | 16 | -0.00 to 0.04 | 0.61 to 0.66 | 1.00 to 1.00 | -0.00 to 0.00 | 0.80 to 1.00 | 0.99 to 1.00 |
| 43 | `verb_into_adj` | 15 | 0.36 to 0.39 | 0.97 to 1.00 | 1.00 to 1.00 | -0.01 to 0.00 | 1.00 to 1.01 | 1.00 to 1.00 |
| 43 | `adj_into_verb` | 15 | -0.00 to 0.03 | 0.61 to 0.64 | 1.00 to 1.01 | -0.00 to 0.00 | 0.71 to 1.04 | 1.00 to 1.04 |
| 44 | `verb_into_adj` | 16 | 0.34 to 0.38 | 0.98 to 1.02 | 1.00 to 1.00 | -0.00 to 0.00 | 1.00 to 1.01 | 1.00 to 1.01 |
| 44 | `adj_into_verb` | 16 | -0.02 to 0.02 | 0.62 to 0.66 | 1.00 to 1.00 | -0.00 to 0.00 | 0.93 to 1.00 | 1.00 to 1.00 |
| 45 | `verb_into_adj` | 14 | 0.33 to 0.36 | 0.99 to 1.02 | 1.00 to 1.00 | -0.00 to 0.00 | 0.99 to 1.00 | 0.99 to 1.00 |
| 45 | `adj_into_verb` | 14 | -0.02 to 0.01 | 0.64 to 0.67 | 1.00 to 1.00 | -0.00 to 0.00 | 0.52 to 1.00 | 1.00 to 1.01 |
| 46 | `verb_into_adj` | 14 | 0.39 to 0.45 | 0.98 to 1.00 | 0.97 to 1.13 | -0.00 to 0.00 | 1.00 to 1.18 | 1.00 to 1.18 |
| 46 | `adj_into_verb` | 14 | -0.00 to 0.02 | 0.55 to 0.61 | 1.00 to 1.00 | -0.13 to 0.03 | 0.90 to 1.01 | 0.86 to 1.00 |

## Follow-up experiments: attention, the head-final patch and path patching

Three experiments were added on 2026-12-23, after the residual-stream grids. The grids say at which head-initial position and site a patch moves M2; these ask how the M2 reading position gets that decision. This section is their specification. Their results are not on this page yet (section "Stages"). None is in the paper.

**Confirmed on 2026-12-23, after the runs.** The researcher asked for these runs from a list of four experiments (attention from the M2 reading position, path patching for the key and the value of the shared verb, path patching for what the shared verb reads, the head-final patch). The details below were fixed while building. The researcher then confirmed the receivers and source positions, the second scoring with M1, the alignment by the noun, and the scope, and changed two rules: what writes a key is traced by each sender's share of the change in attention score (stage 8), and key against value is judged with both heads of a layer together.

What the three share with the grids:

- **Stimuli.** The same pairs (`pairs.sample_pairs`: 64 per contrast and variant), both directions, offsets 0, 50 and 99, seeds 42 to 46.
- **Kept pairs.** A pair is kept when the model translates both of its sentences at the offset of the run. A grid with fewer than 16 kept pairs is not reported. Every statistic is a mean and a population standard deviation over the kept pairs.
- **Measurements.** M2 and M1 as in section "Measurements", normalized the same way (0 = the original's value, 1 = the counterfactual's), with the cut-offs 0.5 (carries) and 0.2 (partial). M2 is always read at the original's M2 reading position; M1 at the shared verb.

### How the two sentences are aligned

The grids patch head-initial positions, which have the same index in both sentences. These experiments also read and patch positions from `<sep>` on, where the two sentences are out of step. So each position of the original is given the position of the counterfactual that holds the same word in the same role. C1 without determiners, up to the M2 reading position of each sentence (bold):

| | `<bos>` | | | swapped word | | shared verb | | `<sep>` | head-final adjective | relative clause's noun |
|---|---|---|---|---|---|---|---|---|---|---|
| Adjective sentence | 0 `<bos>` | 1 dog | 2 which | 3 angry | 4 cat | 5 chases | 6 vanishes | 7 `<sep>` | 8 angry | **9 cat: M2 reading position** |
| Verb sentence | 0 `<bos>` | 1 dog | 2 which | 3 hugs | 4 cat | 5 chases | 6 owl | 7 `<sep>` | none | **8 cat: M2 reading position** |
| Aligned | yes | yes | yes | yes | yes | yes | no | yes | no | yes, at another index |
| Attention, query at the M2 reading position | key | key | key | key; patched | key | key; patched | key | key | key | query; M2 |
| Attention, query at the shared verb | key | key | key | key | key | query | | | | |
| Head-final patch | | | | | | | | patched | | patched; M2 |
| Path patching, P-M2 | | | | K, V | K, V | K, V | | K, V | | Q, K, V, MLP input; M2 |
| Path patching, P-M1 | | | | K, V | K, V | Q, K, V, MLP input; M1 | | | | |

The rows of the path patching name the initial receivers; the recursion can add K and V receivers at any aligned position.

- From `<bos>` to the shared verb a position is aligned with the same index.
- `<sep>` is aligned with `<sep>`.
- The head-final words before the first one on which the two translations differ (head-final words 0 to `j − 3`; none in C1) are aligned word by word.
- The M2 reading position of one sentence is aligned with the M2 reading position of the other. Both hold the relative clause's noun.
- **Not aligned:** the head-initial positions after the shared verb, which hold different words, and the adjective sentence's head-final adjective, which the verb sentence does not have before its M2 reading position. These positions are not patched, are not patched from, and get no receiver.

Where the aligned position has another index (the M2 reading position in C1; `<sep>` and the shared head-final words where the two sentences differ in length), a vector copied from the counterfactual carries the counterfactual's position embedding.

### Attention

**Question.** Which positions do the heads attend to from the M2 reading position, and does a patch at the shared verb or at the swapped word move that attention?

- **Part (a): query = the M2 reading position.** The attention weights of every head from the query to every position 0 to the query, in eight runs:
  - the original, queried at its own M2 reading position;
  - the counterfactual, queried at its own M2 reading position;
  - six intervened runs of the original, each one cell of the residual grid: the counterfactual's residual stream written at the shared verb after layer 0, 1 or 2, or at the swapped word after layer 0, 1 or 2. An intervened run is queried at the original's M2 reading position, and M2 is read there in the same run, with the rates of the three roles of the top prediction.
- **Part (b): query = the shared verb.** The weights of every head from the shared verb to positions 0 to the shared verb, in the original and in the counterfactual. No intervened run.
- **Reported per run and head.**
  - Mean and standard deviation of the weight on every position.
  - The weight summed over groups of positions that partition 0 to the query: `<bos>`; head-initial before the swapped word; the swapped word; each position between it and the shared verb; the shared verb; head-initial after the shared verb; `<sep>`; head-final before the query; the query.
  - The share of the kept pairs whose largest weight is on the swapped word, on the shared verb (part b: on the query itself), or elsewhere.
- **Checks.** The weights of a kept pair over positions 0 to the query sum to 1, and so do the groups. M2 of an intervened run equals the cell of the saved residual grid at the same position and site, pair by pair, when the grid's `.npz` with the same kept pairs is in the folder.
- **How it is read.** In `adj_into_verb` the original is the verb sentence, whose next word at the M2 reading position is the swapped verb at position 3, and the counterfactual's is the shared verb at position 5. If a patch at the shared verb that moves M2 also moves the attention of the layer 2 and 3 heads from position 3 to position 5, the patch changed where the heads look (the key). If M2 moves and the attention stays, it changed what is copied (the value).
- **Limit.** A weight says where a head looks. It does not say what the head copies or whether the model uses it; the path patching below is for that.

### The head-final residual patch

**Question.** The grids patch positions 1 to the shared verb. What does the same patch do from `<sep>` on, at the M2 reading position itself and before it?

- **Patch.** As in the grids: the counterfactual's residual stream written into the original at one position and one of the five sites, the rest recomputed.
- **Positions.** `<sep>`; every head-final word before the first one on which the two translations differ; the M2 reading position. Each is patched from the aligned position of the counterfactual. In C1 these are `<sep>` and the M2 reading position.
- **Measurement.** M2 at the original's M2 reading position, with its verdict and the rates of the three roles of the top prediction. M1 is not measured: the shared verb comes before every patched position, so nothing at the shared verb changes.
- **Known by construction.**
  - The cell (M2 reading position, Layer 3) is 1 for every pair: the logits at a position depend only on the stream at that position after the last layer.
  - The cells of the other positions after Layer 3 are 0.
  - An Embedding cell whose two positions have the same index is 0: the same token at the same position.
  - An Embedding cell whose two positions differ in index is not 0 by construction: the copied vector has the same token embedding and the counterfactual's position embedding.

### Path patching

**The rule is Experiment 4's** (`experiments/exp4/pathpatching.py`, `residualpatching.pathpatch`), with one difference in which receivers are edge-patched.

- **Receiver.** The Q, K or V input of one head at one position, or the input of one MLP.
- **Restricted to one query.** A Q patch replaces that query's vector. A K patch at a position replaces the attention score from the query to that position only. A V patch at a position replaces that position's share of the head's output at the query only.
- **Node patch.** The receiver's input is replaced by the counterfactual's input at the aligned position.
- **Edge patch.** The receiver's input is recomputed from the original's residual stream with the output of one sender swapped for the counterfactual's at the aligned position. The senders are the token embedding (`emb`), every head and MLP below the receiver, and the position embedding (`pos`) where the aligned position has another index. `pos` is an addition, so that the edges of such a receiver cover the whole difference of its input.
- **Recursion.** A receiver whose node patch reaches 0.2 is edge-patched from each sender. A head whose edge reaches 0.2 becomes a receiver read at its own query: its Q there, its K and V at the aligned positions up to it. An MLP becomes its input. The embeddings end a path. The depth is at most 4. Every patch of an exploration is scored at that exploration's one position.
- **Difference from Experiment 4.** Experiment 4 edge-patches every initial receiver. Here an initial receiver is edge-patched only when its node patch reaches 0.2.
- **Cut runs.** Both runs are cut after the scored position. Attention is causal, so the logits there do not depend on later tokens.

Two explorations per grid:

| | P-M2 | P-M1 |
|---|---|---|
| Run for | every grid | the contrasts that report M1 (C1 to C3 and their trained versions) |
| Scored by | M2 at the original's M2 reading position | M1 at the shared verb |
| Query of the initial receivers | the M2 reading position | the shared verb |
| Source positions (K and V of every head) | the swapped word to the shared verb; `<sep>`; the shared head-final words before the noun; the M2 reading position | the swapped word to the shared verb |
| Also initial receivers | Q of every head and the input of every MLP at the M2 reading position | Q of every head and the input of every MLP at the shared verb |
| Initial receivers in C1 | 8 heads × (1 + 2 × 5) + 4 = 92 | 8 heads × (1 + 2 × 3) + 4 = 60 |
| Alignment | as in the table above | every position has the same index in both runs |

Beside the single node patches:

- **Joint node patches.** Several receivers replaced in one run, because single patches do not add up: one input of one head can stay near 0 where the same inputs of both heads together carry.
  - Per layer: K of both heads, V of both heads, K and V of both heads, at the shared verb and at the swapped word (P-M1: at the swapped word).
  - Over all layers: K and V of all heads at each kind of source position (P-M1: at the swapped word, and at the positions between it and the shared verb); at every position from the swapped word to the shared verb; Q of all heads at the query; Q of all heads with every MLP input at the query.
  - Per head: all its inputs.
  - Everything together: all initial receivers.
- **Score decomposition.** For every K receiver: the attention score from the query to the position in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for. It needs no run of the model.

Scope by offset: at offset 0 everything above. At offsets 50 and 99 only the node patches, the joint node patches and the two attention scores of each K receiver; no edge patch, no recursion, no figure.

Known by construction, and checked in every reported grid:

- A patch with the original's own input changes nothing.
- K and V of the layer 0 heads at the shared verb are 0: the shared verb has the same token and the same position in both runs.
- P-M1, everything together, is 1: with every input at the shared verb replaced, the run there is the counterfactual's.
- P-M2, everything together, is **not** 1 by construction: the positions without an aligned position stay the original's.

What the rule does not show:

- **Routes that no single sender carries.** The recursion follows one sender at a time. Where the change of a receiver's input is spread over several senders, no single edge reaches 0.2 and the recursion stops there, although the node patch is large. The edge tables and the tree are the routes that one edge carries alone, not every route. Where they stop, the joint node patches and the score decomposition are what there is to read.
- **Receivers below 0.2.** They have no edge patch. A K receiver among them still has its score decomposition at offset 0.
- **The MLP inputs at the query.** The input of a layer's MLP at the query is the stream there after that layer's heads. The last MLP's input is nearly the whole final stream, so a large node patch of it says that the decision has arrived at the query, not through what.
- **Near-ties.** Which receivers are edge-patched and which senders are followed turns on the cut-off 0.2. Each seed's `paths.md` lists the means within 0.01 of it.

How the three experiments bear on the reading the researcher proposed on 2026-12-23:

| Step of the proposed reading | What speaks to it | What it cannot settle |
|---|---|---|
| The Migration Heads move the verb from its head-initial position to the M2 reading position (assumed from Experiment 1) | Attention, part (a), unpatched; P-M2, K and V at the swapped word and at the shared verb | |
| The swapped word tells the shared verb which clause it closes | P-M1; attention, part (b); the score decomposition of the K receivers at the shared verb | The recursion names a head at the shared verb only where one edge alone reaches 0.2 |
| The shared verb then sets its key, to be chosen or not | P-M2, K against V at the shared verb, single and joint; attention, part (a), in the runs patched at the shared verb | A residual patch changes key and value at once; the K and V patches separate them |

## Decisions

All confirmed in a design review on 2026-12-22, except the row "Direction names", which is from 2026-12-23. The rows of M2 and M0 are from the redefinition of 2026-12-22, after the seed 42 grids of the first design.

| Item | Decision |
|---|---|
| Claim | Position, layer and (later) components of the closure decision. No subspace claim. |
| Names | Adjective sentence and verb sentence; directions `adj_into_verb` and `verb_into_adj`, counterfactual first (section "Directions"). |
| Direction names | Renamed on 2026-12-23 at the researcher's request, counterfactual first: `verb_to_adj` → `adj_into_verb` (the adjective sentence copied into the verb sentence) and `adj_to_verb` → `verb_into_adj` (the verb sentence copied into the adjective sentence). The patches, the defaults and the numbers are unchanged; the saved files, the figures and the page were written again under the new names. |
| Contrasts | C1 to C5 and C1-trained to C3-trained. |
| Variants and size | Bare and det; 64 pairs; offsets 0, 50, 99; seeds 42 to 46. |
| Mistranslation | Experiment 4's rule; fewer than 16 kept pairs leaves the grid blank. |
| Patch | Positions 1 to the shared verb, five sites, both directions. |
| M2 (primary) | Redefined on 2026-12-22: normalized LogitDif between the swapped verb and the shared verb, read in each sentence where the relative clause's noun has just been written (n + 1 + `j` in the adjective sentence, n + `j` in the verb sentence); carries at 0.5, partial at 0.2; the raw difference, the top-prediction rates and the named other words beside it. `adj_into_verb`, where both verbs are in the original, is the cleaner direction for the shared verb's column; in `verb_into_adj` the swapped verb is not in the original (section "Measurements", known limit). The first design's M2 (the relativizer against the shared verb where head-final word `j` is predicted) stays in the saved files as the relativizer measurement, without verdicts, and its second number of `adj_into_verb` is now M2 itself. |
| M0 (control) | Added on 2026-12-22: normalized LogitDif between the noun and the adjective where head-final word `j − 2` is predicted, the first head-final word on which the two translations differ. Expected near 1 at the swapped word at the embedding and after layer 0, and near 0 at the shared verb at every site. No verdict, and no part in the reading of the shared verb. |
| M1 | Class-level, normalized, same cut-offs; C1 to C3 and their trained versions. |
| Outputs | One heat map per grid, and a local generated page `results/visualization/index.html`: two contrast pickers (C1 to C5, and the trained versions), each tile naming which clause the shared verb closes in each sentence; pickers for direction, variant, seed and offset; the two aligned sentences with the swapped word, the shared verb and the reading positions marked; the M2 and M1 grids (mean ± standard deviation over the kept pairs) side by side. |

**The wording of M2's known limit differs from the decision of 2026-12-22 (confirmed on 2026-12-23).** The decision's sentence was: "the swapped verb does not occur in the adjective sentence, so a patch that leaves out the swapped word's position cannot raise its logit", so that M2 there tops out near 0.5. The data contradict that reason: with the shared verb alone patched after layer 0, the swapped verb's logit rises on average in 45 of the 75 reported `verb_into_adj` grids of offset 0 (mean change per grid −7.6 to +8.9; `results/limit_split.md`). This page therefore keeps only what follows from the design (the patch has to bring the identity of the swapped verb as well as the clause decision) and states the 0.5 as an observation: the largest mean of M2 at the shared verb in `verb_into_adj` is 0.55 and the flip rate is at most 0.11. The researcher confirmed this wording on 2026-12-23.

## Stages

Each stage is reported with its figures before the next starts.

1. The pair sampler and the grid runner, with tests. Done, with the redefined M2, the control M0 and the relativizer measurement.
2. Every grid on seed 42. Done on 2026-12-22 with the first design, and again the same day with the redefined M2.
3. The same grids on seeds 43 to 46. Done on 2026-12-22 and 2026-12-23 with the redefined M2 (section "Results").
4. The page over all runs. Rebuilt on 2026-12-23 from the records of the redefined M2 of seeds 42 to 46: [results/visualization/index.html](results/visualization/index.html). It was looked at in headless Chrome only, and the researcher has not reviewed it yet.
5. Attention. Planned as "seed 42 only: the attention of layer 1 head 0 from the shared verb", and widened on 2026-12-23 to every head, every seed, and the M2 reading position as a second query, in the original, the counterfactual and six intervened runs. Run on seeds 42 to 46 on 2026-12-23 (`run_attention.py`). The results are in each seed's `attention.md` and are not written into this page yet.
6. Path patching. Planned as "path patching into the shared verb's position, designed from the grids in a new design review". Run on seeds 42 to 46 on 2026-12-23 by Experiment 4's rule, scored by M2 at the M2 reading position (P-M2) and by M1 at the shared verb (P-M1) (`run_closure_paths.py`). The results are in each seed's `paths.md` and are not written into this page yet. There was no design review in rounds: the researcher asked for the run from a list of experiments, and the details were confirmed afterwards (section "Follow-up experiments").
7. The head-final residual patch, added on 2026-12-23 at the researcher's question: the grids' patch at `<sep>`, at the shared head-final words and at the M2 reading position. Run on seeds 42 to 46 on 2026-12-23 (`run_headfinal.py`). The results are in each seed's `headfinal.md` and are not written into this page yet.
8. The trace of what writes the key at the shared verb. Added on 2026-12-23 when the researcher confirmed the tracing rule: follow a sender by its share of the change in attention score (20% or more), and judge key against value with both heads of a layer together. Run on seeds 42 to 46 on 2026-12-23, offset 0 (`run_keytrace.py`). The results are in `results/keytrace/keytrace.md` and in `SUMMARY.md`, and are not written into this page yet.
9. The layer 0 route, confirmed by the researcher on 2026-12-23: in one run both layer 0 heads read the counterfactual's value of the swapped word, for the output at the shared verb only, and M2 is read. With the keys as well it must equal the residual patch at the shared verb after Layer 0, which is the check on the code. Run on seeds 42 to 46 on 2026-12-23, offsets 0, 50 and 99 (`layer0route.py`). The results are in `results/layer0route/layer0route.md` and in `SUMMARY.md`, and are not written into this page yet.

The specification of stages 5 to 7 is section "Follow-up experiments: attention, the head-final patch and path patching". The page of stage 4 shows them in three sections.

## Commands and files

None of these items is in the paper. Every command runs on the CPU from the repository root.

| What | Command | Output | CPU time |
|---|---|---|---|
| Design figures, aligned tables, the README's block of contrasts | `uv run python experiments/exp5/design_figures.py` | `design/<contrast>_verb_into_adj.png` (8), `design/C1_adj_into_verb.png`, `design/aligned_tables.md`, the block between the two `contrasts` markers of this page | seconds, no model |
| Unpatched check, seeds 42 to 46 | `uv run python experiments/exp5/run_unpatched_check.py` | `design/unpatched_check.md`, and from it the block between the two `unpatched` markers of this page | under a minute |
| Every grid of one seed (stages 2 and 3) | `uv run python experiments/exp5/run_closure_grids.py --seed 42` | under `results/seed42/`: `<contrast>_<variant>_<direction>_offset<o>.png` and `.npz` (96 of each), `grids.json`, `summary.md` | 259 to 261 s per seed on seeds 42 to 46 (96 grids, the loading of the model included) |
| Extra check on M2 and on the relativizer measurement, one seed | `uv run python experiments/exp5/run_prefix_check.py --seed 42` (`--out FILE` for another place) | `results/seed42/prefix_check.md`, and the same numbers unrounded in `results/seed42/prefix_check.json` | under a minute |
| Extra check on the limit of M2 in `verb_into_adj`, seeds 42 to 46 | `uv run python experiments/exp5/run_limit_split.py` (`--seeds 42 43` for a part, `--out FILE` for another place) | `results/limit_split.md`, and the rows unrounded in `results/limit_split.json` | under a minute for the five seeds, one model at a time |
| The page over every seed that has been run | `uv run python experiments/exp5/run_visualization.py` | `results/visualization/index.html`, one self-contained file to open from disk. Run it again after any seed, `run_prefix_check.py`, `run_limit_split.py` or one of the three follow-up commands has been run: a test fails while the page on disk is out of date | about 7 seconds, no model |
| A part of the grids | the same with any of `--contrasts C1 C4`, `--variants bare`, `--directions verb_into_adj`, `--offsets 0`, `--pairs 64`, `--out DIR` | the same files for those grids, in `DIR` when given | as above |
| Attention, one seed (stage 5) | `uv run python experiments/exp5/run_attention.py --seed 42` | under `results/seed42/`: `attention_<grid>.npz` (96), `attention_<grid>.png` (the 32 grids of offset 0), `attention.json`, `attention.md` | 106 to 149 s per seed on seeds 42 to 46 |
| The head-final residual patch, one seed (stage 7) | `uv run python experiments/exp5/run_headfinal.py --seed 42` | under `results/seed42/`: `headfinal_<grid>.png` and `headfinal_<grid>.npz` (96 of each), `headfinal.json`, `headfinal.md` | 128 to 167 s per seed on seeds 42 to 46 |
| Path patching, one seed (stage 6) | `uv run python experiments/exp5/run_closure_paths.py --seed 42` | under `results/seed42/`: `paths_<grid>.npz` (96); for a reported grid of offset 0 the figures `paths_<grid>_m2.png`, `paths_<grid>_m2_edges.png` and, where M1 is reported, `paths_<grid>_m1.png`, `paths_<grid>_m1_edges.png`; `paths.json`, `paths.md` | 854 to 955 s per seed (14 to 16 min) |
| A part of the grids of a follow-up experiment | any of the three with `--contrasts C1 C4`, `--variants bare`, `--directions adj_into_verb`, `--offsets 0`, `--pairs 64`, `--out DIR` | the same files for those grids, in `DIR` when given | as above |

`run_closure_grids.py` takes `--seed` (42 to 46; required), `--contrasts` (default: all eight), `--variants` (default: `bare det`), `--directions` (default: both), `--offsets` (default: `0 50 99`), `--pairs` (default: 64) and `--out DIR` (default: `results/seed<seed>`; the files go into `DIR` itself). Seed 42 is the paper's checkpoint as `residualpatching.model.checkpoint_dir` finds it; seeds 43 to 46 come from the Hugging Face Hub cache (`residualpatching.model.hub_checkpoint`). When the output folder already holds a `grids.json` of the same seed, the grids of the run replace those of the same name and the others stay; `summary.md` always covers every grid of `grids.json`. Both files are written again after every grid, so a run that stops part-way leaves the records and the summary of the grids it finished. A folder that holds another seed's `grids.json` is refused.

`run_attention.py`, `run_headfinal.py` and `run_closure_paths.py` take the arguments of `run_closure_grids.py` and write into the same folder, `results/seed<seed>`, by default.

- **No file of the grids is replaced.** Every file name of theirs starts with `attention`, `headfinal` or `paths`, and `<grid>` in it is the grid's own name, `<contrast>_<variant>_<direction>_offset<o>`.
- **Order.** Run `run_closure_grids.py` and `run_prefix_check.py` for the seed first. `run_attention.py` compares M2 of its six intervened runs with the grid's `.npz` in the output folder. `run_closure_paths.py` reads `results/seed<seed>/prefix_check.json` (`--prefix-check FILE` for another place) and puts its value beside "everything together". Without those files the two comparisons are left out and nothing else changes.
- **A run that stops.** Each runner writes its `.json` and `.md` again after every grid. A second run into a folder of the same seed replaces the grids it runs and keeps the others. A folder that holds another seed's file is refused.
- **Stale figures.** `run_closure_paths.py` deletes a figure of a grid it runs when the grid's new record does not name it any more (an edge drawing when no receiver is edge-patched).
- **A grid with fewer than 16 kept pairs** is not an error: its record has the kept count and no number. Its attention and head-final figures are drawn blank with the kept count; path patching draws no figure for it.

What a seed's folder holds:

| File | What it holds |
|---|---|
| `<contrast>_<variant>_<direction>_offset<o>.png` | The heat map of one grid: rows are the five sites, columns the patched positions 1 to the shared verb with pair 0's word in the original and in the counterfactual (the swapped word and the shared verb are named above the columns and bold below). A cell is the mean of the normalized measurement over the kept pairs with the population standard deviation under it. Left panel M2; then M1 where it is reported; on the right the control M0 as a smaller panel, with columns of half the width, the position alone under a column and the mean alone in a cell. The title says where M2 is read in the original, after which noun, and names pair 0's two words of M2. The colour is the mean clipped to 0 to 1; the numbers are not clipped. A grid with fewer than 16 kept pairs is drawn grey with its kept count. |
| `<contrast>_<variant>_<direction>_offset<o>.npz` | The per-pair arrays of the grid, for every pair, with `keep` the mask of the kept pairs: `m2`, `m1`, `m0`, `mrel`, their logit differences `ld`, `ld0`, `ldrel`, `raw_after`, `role_after`, `tag_after` (what another word is in its pair) and `top_after` (the top prediction as a token id) (`[pair, site, position]`), their unpatched values (`[pair]`: `ld_original`, `ld_counterfactual`, the same for `ld0` and `ldrel`, `raw_before`, `role_before`, `top_before`), the statistics, `vocab` (the word of every token id), `roles` and `other_tags` (the names of the role and tag indices), the two token arrays and the positions of the layout (`read`, `read_counterfactual`, `read_m0`, `read_m0_counterfactual`, `read_rel`, `read_rel_counterfactual`; `gridreport.save_arrays`). Floats are float32, token ids int16, roles and tags int8. |
| `grids.json` | One record per grid, one line each (`gridreport.record` lists the keys): mean, standard deviation and verdict per cell of M2 (`m2`) and M1 (`m1`); mean and standard deviation per cell of M0 (`m0`) and of the relativizer measurement (`mrel`), without verdicts; the unpatched values of each; the raw difference before and after (`raw`); the rates of the three roles of the top prediction (`roles`) and the flip rate (`flip_rate`); the other words (`other_words`: per cell the share of the kept pairs per kind of word, and the most frequent words with share and kind); the kept count; pair 0's two sentences (head-initial and head-final words, and the tokens by position) and its words (`pair0`); the layout (`layout`: swapped word, shared verb, and the reading positions `read`, `read_counterfactual`, `read_m1`, `read_m0`, `read_m0_counterfactual`, `read_rel`, `read_rel_counterfactual`); and the construction checks (`checks`). A number that does not exist is `null`. The heat maps and `summary.md` are made from this file alone. |
| `summary.md` | For offset 0, per contrast, variant and direction: kept pairs, pair 0, the unpatched values, the cells that carry and the partial cells of M2 and M1, a table of M2, M1 and M0 (mean ± std) from the swapped word to the shared verb by site with the flip rate in the shared verb's column, a second table over the same columns with the raw difference after the patch (mean ± std) and the rates of the three roles of the top prediction after the patch (original / counterfactual / other), the cells where another word is the top prediction of at least 5% of the kept pairs with what those words are and the most frequent ones, the relativizer measurement in one table without verdicts, and the heat map. In `verb_into_adj` the section states the limit of M2. Then the largest cell-wise difference of M2 and M1 between offsets 50 and 99 and offset 0 per grid. Then the two construction checks per grid: the largest absolute cell before the swapped word of M2, M0, M1 and the relativizer measurement (0 by construction) and M1 at the shared verb after layer 3 (1 by construction), with a first line that says whether all reported grids pass. |
| `prefix_check.md`, `prefix_check.json` | The extra check, written by `run_prefix_check.py`, at offset 0, for M2 and for the relativizer measurement: the value with the whole head-initial side swapped (the counterfactual's head-initial words and `<sep>`, then the original's head-final words up to the reading position), the value with only those head-final words swapped, and the value with several positions patched at once. The page has one table per measurement with one row per contrast, variant and direction, rounded to two decimals. The JSON file has the same numbers unrounded, one check per line (`run_prefix_check.check` lists the keys): under `m2` and under `mrel` the reading positions, the value (mean and standard deviation over the kept pairs) and the rates of the three roles of the top prediction for the two hybrid inputs and for the joint patches, and pair 0's two hybrid token sequences; beside them the kept count and the positions. The rate of another word is in the JSON file only. |
| `attention_<grid>.png` | Offset 0 only. Three panels. The first two are the attention from the M2 reading position in the original and in the counterfactual, both unpatched: rows are the eight heads (layer 0 at the bottom), columns the positions 0 to that run's own M2 reading position with pair 0's token; the swapped word, the shared verb and the query are named above the columns. The third has, for the heads of layers 2 and 3, the weight on the swapped word and on the shared verb in all eight runs, with M2 of each intervened run under its column. A cell is the mean weight over the kept pairs. A grid that is not reported is grey with its kept count. |
| `attention_<grid>.npz` | The per-pair arrays, for every pair, with `keep` the mask of the kept pairs: the weights `at_m2_<run>` of the eight runs (`original`, `counterfactual`, `verb_layer0` to `verb_layer2`, `swap_layer0` to `swap_layer2`) and `at_verb_original`, `at_verb_counterfactual` (`[pair, layer, head, key]`); of the six intervened runs `ld`, `m2`, `role` and `top`, the top prediction as a token id (`[pair, patch]`); the unpatched `ld_original`, `ld_counterfactual` and the two translation checks (`[pair]`); the names of the axes (`runs`, `patches`, `heads`, `roles`, `vocab`); the two token arrays; `swap`, `verb`, `read`, `read_counterfactual` (the two M2 reading positions) and `offset`. Floats are float32, token ids int16, roles int8. |
| `attention.json` | One record per grid, one line each (`attention.record` lists the keys). Per run of part (a) and per head: mean and standard deviation of the weight on every position, the same summed over the groups of positions, and the shares of the kept pairs whose largest weight is on the swapped word, on the shared verb or elsewhere. For part (b) the same without the groups, for the original and the counterfactual. M2 of the six intervened runs with verdict and the rates of the three roles of the top prediction. The kept count, the layout, pair 0's tokens, and the checks (`checks`). Numbers are not rounded; a number that does not exist is `null`. `gridreport.read_grids` reads the file. The figure and `attention.md` are made from it alone. |
| `attention.md` | For offset 0, per contrast, variant and direction: the table of part (a) (per head and run the weight on the swapped word / on the shared verb, and under it the shares of the largest weight), M2 of the six intervened runs at the original's M2 reading position, the table of part (b), and the figure. Then the checks of every grid of every offset. |
| `headfinal_<grid>.png` | The heat map of one grid, at every offset: rows are the five sites, columns the patched positions (`<sep>`, the shared head-final words, the M2 reading position) with the position and pair 0's token in the original and in the counterfactual. A cell is the mean of M2 at the original's M2 reading position over the kept pairs, with the standard deviation under it. The colour is the mean clipped to 0 to 1. A grid that is not reported is grey with its kept count. |
| `headfinal_<grid>.npz` | The per-pair arrays, for every pair, with `keep`: `ld`, `m2`, `role`, `top` (`[pair, site, column]`); the unpatched `ld_original`, `ld_counterfactual` and the two translation checks; the statistics `m2_mean`, `m2_std`, `role_rates`; `positions` and `positions_counterfactual` (per column the patched position and the position it is patched from), `column_names`, `site_labels`, `roles`, `vocab`; the two token arrays; `swap`, `verb`, `j`, `read`, `read_counterfactual`, `offset`. |
| `headfinal.json` | One record per grid, one line each (`headfinal.record` lists the keys): mean, standard deviation and verdict of M2 per site and column; the rates of the three roles of the top prediction and the flip rate; the columns with their two positions and whether these have the same index; the positions that are not patched and not patched from; the kept count, the layout, pair 0's tokens; and the checks (`checks`). `gridreport.read_grids` reads the file. |
| `headfinal.md` | For offset 0, per contrast, variant and direction: what is patched from where, M2 by site and position (mean ± std), the cells that carry and the partial cells, the rates of the top prediction, and the heat map. The cell that is 1 by construction is marked as such where it is listed. Then the checks of every grid of every offset, with a first line that says whether all reported grids pass. |
| `paths_<grid>.npz` | The per-pair arrays of the path patching, for every pair, with `keep`. Per exploration, with the prefix `m2_` or `m1_`: `nodes` (`[pair, receiver]`, the normalized measurement of every node patch), `node_names`, `node_depth`, `node_top`; `joints`, `joint_names`, `joint_top`; `edges` (all edge patches side by side), `edge_names` (`sender -> receiver`), `edge_top`; for the K receivers `score_names`, `score_original`, `score_node` (the attention score in the original run and with the counterfactual's key) and `score_edges`, `score_edge_names` (each sender's part of the change); `own`, `own_names` (the check with the original's own input); `original`, `counterfactual` (the unpatched value before it is normalized). Beside them the two token arrays, `vocab`, `roles`, `read`, `read_counterfactual`, `verb`, `swap`, `offset`. A grid that is not reported has only the mask and the tokens. |
| `paths_<grid>_m2.png`, `paths_<grid>_m1.png` | The receiver map of an exploration, for a reported grid of offset 0: four panels with the heads as rows, layer 0 at the bottom: K at every source position, V at every source position, Q at the query, and the MLP input at the query (one row per layer). A cell is the mean of the normalized measurement with that one input replaced, over the kept pairs, with the standard deviation under it. |
| `paths_<grid>_m2_edges.png`, `paths_<grid>_m1_edges.png` | The edge patches of an exploration: one column per receiver that was edge-patched, one row per sender. Grey where there is no such edge. The file does not exist when no receiver was edge-patched. |
| `paths.json` | One record per grid, one line each (`pathsreport.record` and `pathsreport.exploration_record` list the keys). Per exploration: every receiver with its depth, the edge it was reached through, mean, standard deviation, verdict and rates of its node patch, its edge patches, and for a K receiver its score decomposition; the joint sets with their receivers; the recursion; the checks. Beside them the layout with the aligned positions and the positions without one, pair 0, the kept count, and the cut-off and depth that were used. `pathsreport.read_paths` reads the file. The figures and `paths.md` are made from it alone. |
| `paths.md` | First what is patched and what the rule does not show. Then, for offset 0, per contrast, variant and direction and per exploration: the node patches that reach 0.2, largest first; key against value per layer at the shared verb and at the swapped word; the other joint node patches; the score decomposition; the edge patches; the tree of the recursion; the means within 0.01 of the cut-off; the checks; the figures. Then the node and joint patches that reach 0.2 at any offset, across the offsets. Then the construction checks of every reported grid, with a first line that says whether all pass. |

Beside the seeds' folders, `results/limit_split.md` and `results/limit_split.json` hold the extra check of `run_limit_split.py`, at offset 0 in `verb_into_adj`, with the patch at the shared verb after layer 0, layer 1 and layer 2: the change of `logit(swapped verb)` and of `logit(shared verb)` at the original's M2 position, and the part of M2 that each gives. The JSON file has one row per seed, contrast, variant and site (`run_limit_split.split` lists the keys) and the ranges per site; the page has the ranges per site and, after layer 0, per seed.

The modules:

| File | What it holds |
|---|---|
| `config.py` | Pairs per grid (64), `MIN_KEPT` 16, `CARRIES` 0.5, `PARTIAL` 0.2, offsets (0, 50, 99), seeds (42 to 46), the variants, the directions, the eight contrast names, where M1 is reported, the roles of the top prediction, the kinds of other word (`OTHER_TAGS`) with the share from which they are named (`OTHER_MIN_SHARE`, 5%) and how many are named (`OTHER_MAX_WORDS`, 3), the site labels, paths. Data only. |
| `contrasts.py` | The eight contrasts: the two frames of each, the lexicalisations of the adjective sentence and of the verb sentence in either variant from one word assignment (`Contrast.build`), and the positions and tokens of a pair with every check the design relies on (`layout`, `Layout`: the positions of M2 `m2_adjective` and `m2_verb`, of M0 `m0_adjective` and `m0_verb`, of the relativizer measurement `rel_adjective` and `rel_verb`, and the noun). |
| `pairs.py` | The seeded pairs: `pair_words(i)` (one word assignment per `i`, for every contrast and variant), `sample_pairs`, `Pair`. |
| `closuregrid.py` | The grid of one model, contrast, variant, direction and offset (`closure_grid`): the translation check, the unpatched values, the patched runs at every site and position, M2, M0, M1, the relativizer measurement, the raw difference, the top prediction of every pair and cell with its role and, for another word, what it is in its pair (`other_tags`), and the statistics over the kept pairs (`ClosureGrid`). Also `load_seed`. |
| `gridreport.py` | What is written about a grid: its record (`record`), the per-pair arrays (`save_arrays`), `grids.json` (`write_grids`, `read_grids`), the heat map (`draw`), and the summary page (`summary`, with `grid_section`, `compact_table`, `predictions_table`, `other_words_lines`, `relativizer_table`, `offsets_table`, `checks_table`). |
| `run_closure_grids.py` | Runs the grids of one seed and writes the seed's folder (`run`, `write_records`, `main`). |
| `design_figures.py` | Draws the design figures and writes the aligned tables and the README's block of contrasts. No model. |
| `run_unpatched_check.py` | Writes `design/unpatched_check.md`: kept pairs and, in both sentences, the unpatched `D` of M1 and the unpatched `LD` of M2, of M0 and of the relativizer measurement, per seed, contrast and variant (`page_text`). Writes the block of section "Unpatched check" of this page from that page (`readme_block`, `write_readme_block`); a page of the first design is refused. |
| `design/` | The nine design figures, `aligned_tables.md`, `unpatched_check.md`. |
| `run_prefix_check.py` | An extra check added after the seed 42 grids, not part of the confirmed design. M2 and the relativizer measurement with one whole side of the input swapped, and with several positions patched at once (`check`, `cell`), written as a page (`row_cells`, `page_text`) and as JSON (`json_text`). |
| `run_limit_split.py` | An extra check added with the five-seed results, not part of the confirmed design. In `verb_into_adj` at offset 0, M2 at the shared verb split into the part of the swapped verb's logit and the part of the shared verb's logit (`split`, `grid_rows`, `patch_at_verb`), the ranges over the grids (`ranges`), the comparison with the saved means (`saved_differences`), written as a page (`page_text`) and as JSON (`json_text`). |
| `attention.py` | The attention tables of one grid (`attention_grid`, `AttentionGrid`): the eight runs with their attention patterns kept (`attention_runs`, `run_captured`), M2 of the intervened runs (`score_m2`), the groups of positions (`groups`), the statistics over the kept pairs (`kept_stats`, `role_rates`); and what is written about it: the record (`record`), the arrays (`save_arrays`), `attention.json` (`write_records`), the page (`page`, `m2_table`, `patched_table`, `verb_table`, `checks_table`) and the figure (`draw`). `headfinal.py` uses its scoring and its writer. |
| `run_attention.py` | Runs the attention tables of one seed and writes the seed's files (`run`, `write_outputs`, `main`). |
| `headfinal.py` | The head-final residual patch of one grid (`head_final_grid`, `HeadFinalGrid`): the patched positions with the positions they are patched from and every check that makes them aligned (`columns`, `unaligned`), the patched runs (`patch_runs`, on `residualpatching.patch.run_patched`), and the record, the arrays, the page and the heat map (`record`, `save_arrays`, `write_records`, `page`, `check_passes`, `draw`). |
| `run_headfinal.py` | Runs the head-final residual patch of one seed and writes the seed's files (`run`, `write_outputs`, `main`). |
| `closurepaths.py` | The path patching of one grid (`closure_paths`, `ClosurePaths`): the alignment (`aligned`, `unaligned`), the source positions, the initial receivers and the joint sets of P-M2 and P-M1 (`m2_sources`, `m2_receivers`, `m2_joints`, and the same for `m1`), the two scorers (`m2_scorer`, `m1_scorer`), the vectors of a node patch and of an edge patch with the position embedding as a sender (`counterfactual_input`, `edge_input`, `senders_into`), and one exploration by the rule (`explore`, `Exploration`). The patched runs are `residualpatching.pathpatch.run_with_receiver_inputs`. |
| `pathsreport.py` | What is written about the path patching: the record (`record`, `exploration_record`), the arrays (`save_arrays`), `paths.json` (`write_paths`, `read_paths`), the page (`page`, `grid_section`, `ranked_table`, `key_value_table`, `joints_table`, `score_table`, `edge_tables`, `tree_lines`, `near_ties`, `offsets_table`, `check_rows`) and the figures (`draw_map`, `draw_edges`, `remove_stale_figures`). |
| `run_closure_paths.py` | Runs the path patching of one seed and writes the seed's files (`run`, `write_records`, `prefix_checks`, `main`). |
| `keytrace.py`, `run_keytrace.py`, `keytrace_figures.py` | What writes the key at the shared verb: the tracing rule and the key-or-value rule confirmed on 2026-12-23 (`trace`, `layer_verdicts`), the runner (`--seeds 42 43 44 45 46`; needs `paths.json` of the seed; no seeds rewrites the page only), and its two figures. Writes `results/keytrace/`. |
| `layer0route.py` | The test of the layer 0 route (`route_patches`, `edges`), its runner (`--seeds`; needs `grids.json` of the seed), page and figure. Writes `results/layer0route/`. |
| `summary_figures.py` | The pictures of `SUMMARY.md`, read from the saved results (no model) and drawn at the width they print at on A4. Writes `results/summary/`. The two pictures of its section 5 come from `keytrace_figures.py`. |
| `visualization.py` | The page from the saved files, no model. The seeds on disk (`seeds_on_disk`); the data the page holds (`page_data`: every record of every `grids.json` unchanged plus the one line of a grid that is not reported, each seed's `prefix_check.json`, `results/limit_split.json`, the parts of speech of the other words counted from the `.npz` files by `other_kinds`, and per seed the three follow-up experiments where their files exist (`follow_data`: `paths_data` and `exploration_data` for `paths.json`, `attention_data` for `attention.json`, `headfinal_data` for `headfinal.json`; numbers rounded to four decimals, rates held as numbers of kept pairs, and the mean raw measurement after each patch computed from the per-pair arrays of the `.npz` files by `raw_means`)); the sentences of "What this grid shows" for every grid (`grid_summary`); the findings across the seeds, each with the cells its buttons show, and the numbers of "Why M2 was redefined", every number computed from that data when the page is written (`findings`, `redefined`); and the page itself (`page_html`, `write_page`). |
| `run_visualization.py` | Writes the page (`main`; `--results DIR`, `--out DIR`) and prints its path and the seeds on it. |
| `page/` | The hand-written sources of the page: `template.html` (the sections and the fixed text), `style.css` (the two themes and the colour scale), `page.js` (the pickers; the patching picture, whose lattice shows the chosen measurement's mean in every cell; the grids of M2, M1 and M0; the small lattices and the matrix across seeds; the grid drawn under each finding for the cell of its pressed button; the jump from a finding, a small lattice or a matrix cell to the explorer and the way back; the picture of the first design's reading position; the table view; the tooltip; the address of a state, in which a direction's name from before the rename of 2026-12-23 is read as its new name; and the three follow-up sections, each headed by a line that says it is a pilot whose design has not been confirmed. "Path patching": a table of every single patch of every head, a picture of one head after Figure 3 of arXiv 2502.04577 with one route per patched K, V and Q input, the same two for the joint sets of both heads of a layer, a table with one row per edge as it is written in the counterfactual prompt and in the original prompt, what feeds a key, and a switch between the explorations scored with M2 and with M1. "Attention": the weights of every head from the M2 reading position in one of the eight runs, arcs for the heads of layers 2 and 3 before and after a patch, key against value at the shared verb, and the weights from the shared verb. "Head-final patch": the lattice of sites by positions from `<sep>` on. Each has a row of small panels across the seeds). `visualization.py` puts them into one file with the data. |
| `results/seed<seed>/` | The outputs of `run_closure_grids.py` and of `run_prefix_check.py`, described above, for seeds 42 to 46, all with the redefined M2. The first design's seed 42 files were deleted when seed 42 was run again. Since 2026-12-23 also the outputs of `run_attention.py`, `run_headfinal.py` and `run_closure_paths.py` for seeds 42 to 46. |
| `results/visualization/` | The generated page (`index.html`), written by `run_visualization.py` on 2026-12-23 from seeds 42 to 46. It opens from disk and loads nothing from the network. It shows the residual grids and their extra checks, and, in three further sections, the path patching, the attention tables and the head-final patch of the follow-up experiments. About 16 MB. |

The tests are in `tests/experiments/exp5/`; those that need the paper's checkpoint are marked `checkpoint` and are skipped without it. They and the docstring examples of this folder run with

```bash
uv run pytest tests/experiments/exp5 experiments/exp5
```
