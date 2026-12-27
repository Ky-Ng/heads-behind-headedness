# Experiment 6: do the mechanisms recur across seeds when source and target share no words?

**Status, 2026-12-26: training code written and tested; nothing trained yet.** [HANDOFF.md](HANDOFF.md) says how to train them on the cluster. Stage 0 is separate, needs no GPU and has not been run. The analysis code (analyses 2 to 6) is not written; the existing patching code reads only the shared vocabulary.

## Questions

1. **Behaviour.** How much does translation of held-out constructions vary across initializations?
2. **Mechanism.** In the seeds that generalize, does some head move each token from its source position to the position that predicts it? The layer and head may differ between seeds.
3. **Vocabulary.** Does that mechanism still appear when the two languages share no word tokens?
4. **Training.** When does the mechanism form, and does it change when held-out accuracy changes?

Why question 3: with a shared vocabulary the model can match identical tokens across `<sep>`, for example to track which words it has already translated. This could supplement or partly bypass syntactic computation. Disjoint vocabularies remove that direct identity cue. The model can still learn the word correspondence, so this does not rule out such a strategy.

## Design

| | |
|---|---|
| Grammar | The paper's, with a separate token for every word on each side: `the_en dog_en chases_en this_en cat_en <sep> the_zp dog_zp this_zp cat_zp chases_zp` |
| Mixture | The paper's, `00_02_12_21_22`. Held out: (0,1), (1,0), (1,1), (2,0) |
| Model, recipe | `gpt2-4l2h256d`, 75,000 steps, learning rate decaying to zero from step 50,000; unchanged |
| Seeds | Pilot 42-46, then 47-56 |
| Baseline | The paper's shared-vocabulary runs, seeds 42-46; extended to 47-56 after the pilot |

A seed sets the initial weights only; every run sees the same batches. The larger vocabulary changes the initialization, so seed 42 here is not a counterpart of the paper's seed 42. Compare distributions, not pairs.

## What the shared-vocabulary runs show

Exact match in percent, mean over offsets 0, 50 and 99, `_report` halves.

**Trained constructions saturate early; held-out ones never settle.** By step 7,500 every seed is above 99% on trained frames. "Held-out" is the mean of the four held-out constructions.

| Seed | Trained, step 2,500 | Trained, step 7,500 | Held-out, step 2,500 | Held-out, lowest and highest from step 10,000 | Held-out, step 75,000 |
|---|---|---|---|---|---|
| 42 | 71.1 | 99.9 | 88.6 | 67.8 - 99.7 | 97.8 |
| 43 | 92.5 | 99.6 | 76.0 | 53.3 - 95.9 | 76.6 |
| 44 | 97.0 | 99.3 | 80.4 | 48.3 - 99.7 | 96.1 |
| 45 | 98.3 | 99.3 | 90.0 | 27.5 - 88.3 | 57.0 |
| 46 | 97.6 | 99.1 | 94.6 | 68.2 - 99.0 | 85.3 |

**Swings are smaller late in the decay, but do not stop.** Mean absolute change in held-out accuracy between consecutive evaluations (2,500 steps apart):

| Seed | Steps 10,000-50,000 (constant rate) | Steps 62,500-75,000 (second half of the decay) |
|---|---|---|
| 42 | 9.3 | 6.1 |
| 43 | 9.4 | 5.1 |
| 44 | 16.4 | 1.8 |
| 45 | 19.5 | 11.3 |
| 46 | 13.2 | 5.8 |

No run kept a constant rate after step 50,000, so this does not separate the decay from training longer.

**Where the token moves is mostly set by step 5,000.** The Fig 4 LogitDif at the prediction position after layer 2 stays near 1 for seed 43 and near 0 for seed 44 (which moves the token in layer 3) at every saved checkpoint with correctly translated pairs, while held-out accuracy in seed 44 ranges from 48% to 99.7%. Seeds 45 and 46 drift by a few tenths on the verb and noun. This covers one layer and two frames, so it is a lead, not a result: the movement step may be stable while the choice of which token to move is what fluctuates.

## Checkpoints

Save and evaluate at steps 0, 100, 250, 500, 750, 1,000, 1,500 and 2,000, then every 2,500 to 75,000: 38 checkpoints, about 0.5 GB per run.

- The early ones cover the period before the present first checkpoint (5,000), by which time the mechanism already exists.
- The later ones are every 2,500 rather than 5,000 so that every evaluation has weights. Otherwise a swing can be seen but not analysed.
- Keep the optimizer state at step 50,000, for the constant-rate continuation of the pilot seeds.

## Which seeds and frames are analysed

Selection uses the final checkpoint, fixed in advance; never a seed's best checkpoint.

- **Per construction:** a seed is analysed on a held-out construction if it scores at least 90% there. In the baseline that keeps 2, 3, 4 and 3 of 5 seeds on (0,1), (1,0), (1,1) and (2,0). Requiring a held-out mean of 90% keeps only seeds 42 and 44.
- **Per frame:** within it, use frames with at least 90% exact match, and only pairs whose two sentences are both translated correctly.
- **Trained frames:** analysed in every seed, which gives one comparison that does not depend on selection.
- **Reporting:** give accuracy for all 15 seeds and the number kept at each step. Claims about held-out mechanisms are about seeds that generalize.

## Analyses

1. Accuracy over training, all seeds.
2. Residual-stream patching (Fig 4) at the final checkpoint. Measure: the layer at which LogitDif passes from the source to the prediction position.
3. Head patching (Table 2, Fig 6) to name the heads, per seed.
4. Anchor-token value swap (Experiment 2).
5. Analysis 2 across checkpoints, including the early ones.
6. Good against bad checkpoints of one seed. The baseline already has a pair on the Hub: seed 44 at step 40,000 (59.1%) and step 45,000 (99.7%).

## Stages

0. Analysis 6 on the existing baseline checkpoints. No training needed.
1. Second vocabulary beside the old one (the released checkpoints need the old one), checkpoint schedule, tests.
2. Pilot, seeds 42-46, each with its constant-rate continuation. **Go** if every seed has at least 98% on trained constructions and at least one has a held-out mean of 90%. Otherwise revisit the recipe.
3. Seeds 47-56 with both vocabularies, then analyses 1 to 5.

Training time: 83 minutes per run on a cluster GPU, about 27 hours on the M2 MacBook Air, before the extra evaluations.

## Decided on 2026-12-26

- The pilot seeds also get a constant-rate continuation from step 50,000 to 75,000, the control for the effect of the decay (about a third of a run per seed).
- After the pilot, the shared-vocabulary baseline is extended to seeds 47-56, for 15 against 15.
- Training runs on the CARC Slurm cluster, one job with one GPU per run.
- The main stage starts only after the researcher has looked at the pilot's accuracy table.
- Seeds are selected per construction, not by held-out mean. Because each construction then has its own group of seeds, differences between constructions are also checked within the seeds that pass both.
