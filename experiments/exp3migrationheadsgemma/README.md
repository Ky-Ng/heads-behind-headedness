# Experiment 3: Migration Heads in Gemma-3-4b-it

This folder reproduces Sec 6 and Appendix B of the paper: the residual-stream patching experiment of Sec 4 repeated on the pretrained model `google/gemma-3-4b-it`, translating from head-initial English to head-final Japanese and Korean (Figs 9, 10, 11), the prompt templates of App. B.1, and the translation accuracy by construction (Table 5).

What it shows. When Gemma is about to write a word of the head-final sentence, patching the counterfactual run's residual stream into the original run changes the prediction mainly at two places: at the word's English token in the lower layers, and at the prediction position in the upper layers. Between them the word migrates. The other columns of the figures matter little: the largest mean LogitDif at any of them is 0.28 (Korean matrix object, at the prefilled subject noun, embedding output), and from layer 9 upwards none exceeds 0.05. The matrix verb leaves its English token from about layer 17 and has arrived by layer 23 (Fig 9). The matrix subject and the matrix object move later and faster, mostly in layers 22 to 25 (Figs 10, 11). Japanese and Korean give the same picture. Table 5 shows why only the construction (0, 0) is patched: Gemma keeps the syntax of a sentence without relative clauses almost always, and of a sentence with a relative clause of depth two rarely.

All commands are run from the repository root.

## Paper item, command, output

| Paper item | Command | Output file under `experiments/exp3migrationheadsgemma/` |
|---|---|---|
| Data of Figs 9-11 (GPU) | `sbatch slurm/run_gpu.sbatch experiments/exp3migrationheadsgemma/run_patching.py --force` (replaces the stored results, see "Running on a GPU") | `results/patching/<language>/patching_<target>.npz`, `results/patching/<language>/patching_<target>_run_info.json` |
| Fig 9a, Japanese matrix verb | `uv run python experiments/exp3migrationheadsgemma/run_figures.py` | `results/figures/fig9a_japanese_matrix_verb.{pdf,png}` |
| Fig 9b, Korean matrix verb | same command | `results/figures/fig9b_korean_matrix_verb.{pdf,png}` |
| Fig 10a, Japanese matrix subject | same command | `results/figures/fig10a_japanese_matrix_subject.{pdf,png}` |
| Fig 10b, Korean matrix subject | same command | `results/figures/fig10b_korean_matrix_subject.{pdf,png}` |
| Fig 11a, Japanese matrix object | same command | `results/figures/fig11a_japanese_matrix_object.{pdf,png}` |
| Fig 11b, Korean matrix object | same command | `results/figures/fig11b_korean_matrix_object.{pdf,png}` |
| Sec 6 "layer 17 ... layer 23", App. B.3 "layers 22 to 25" | same command | `results/figures/migration_by_layer.md` (LogitDif per layer at the source token and at the prediction position) |
| Migration curves, Japanese and Korean (not a numbered figure of the paper, see "Migration curves") | same command | `results/figures/migration_curves_japanese.{pdf,png}`, `results/figures/migration_curves_korean.{pdf,png}` |
| App. B.1 prompt templates | none (constants) | `config.py` (`USER_PROMPT`), `prompting.py` (`encode`); the full text of every patched prompt is stored in the `.npz` files (`original_prompt`, `counterfactual_prompt`) |
| Translations for Table 5 (GPU) | `sbatch slurm/run_gpu.sbatch experiments/exp3migrationheadsgemma/run_translate.py --force` (replaces the stored translations, see "Running on a GPU") | `results/table5/translations_<language>.csv`, `results/table5/translations_<language>_run_info.json` |
| Judge batches for Table 5 | `uv run python experiments/exp3migrationheadsgemma/run_judge_batches.py` | `results/table5/judge/batch_00.csv` .. `batch_11.csv` |
| Judge verdicts for Table 5 | none: written by LLM judges, stored data (see "Judging") | `results/table5/judge/verdicts_{a,b}_batch_<k>.csv`, `results/table5/judge/verdicts_adjudicated.csv` |
| Table 5 | `uv run python experiments/exp3migrationheadsgemma/run_table5.py` | `results/table5/table5.tex`, `results/table5/table5.md` |
| Sec 6 "glosses parsed from the morphological analyzer" | `uv sync --extra japanese`, then `uv run python experiments/exp3migrationheadsgemma/run_glosses.py` | printed, not stored (a reconstruction, see "Glosses") |

`<language>` is `japanese` or `korean`; `<target>` is `subject_noun`, `object_noun` or `matrix_verb`.

The CPU commands (`run_figures.py`, `run_judge_batches.py`, `run_table5.py`) work on the stored results and rewrite the tracked figures, batches and tables with the same bytes.

## Running on a GPU

The figures and the table of the paper are made from the files stored under `results/`, so nobody needs a GPU to reproduce them. The two GPU scripts recompute those files.

```bash
# 1. Trial run: writes under artifacts/smoke/ (gitignored), leaves results/ alone
sbatch slurm/run_gpu.sbatch experiments/exp3migrationheadsgemma/run_patching.py --smoke 2
sbatch slurm/run_gpu.sbatch experiments/exp3migrationheadsgemma/run_translate.py --smoke 2
uv run python experiments/exp3migrationheadsgemma/run_figures.py --smoke
uv run python experiments/exp3migrationheadsgemma/run_judge_batches.py --smoke

# 2. Full rerun: replaces the stored results
sbatch slurm/run_gpu.sbatch experiments/exp3migrationheadsgemma/run_patching.py --force
sbatch slurm/run_gpu.sbatch experiments/exp3migrationheadsgemma/run_translate.py --force
```

- `--smoke N` patches N pairs per language (`run_patching.py`) or translates N sentences per construction (`run_translate.py`). `run_figures.py --smoke` and `run_judge_batches.py --smoke` then work on those trial outputs. With `--smoke 2` the two pairs of a language are the first two candidate pairs, which are pairs 1 and 2 of the stored results when the model translates as it did, so their `base`, `counterfactual`, `logits` and `original_answer` can be compared with the first two entries of the stored `.npz`.
- Both scripts skip every output that already exists, and the repository ships all of them. Without `--force` they do nothing and do not load the model.
- `--force` overwrites the tracked files the paper was made from. A rerun on other hardware is expected to reproduce them closely, not bit for bit. Afterwards the tests that pin the stored data fail by design (`test_config.py` pins the sha256 of every stored file; `test_figures.py`, `test_table5.py` and others pin numbers of the paper), and Table 5 cannot be made until the new translations have been judged (see "Judging"). `git checkout -- experiments/exp3migrationheadsgemma/results` restores the stored files.
- Both scripts also take `--device` (default `cuda`) and `--language`.

## Requirements

- The CPU commands (`run_figures.py`, `run_judge_batches.py`, `run_table5.py`) need only the environment of the repository (`uv sync`) and take seconds.
- The GPU commands need one GPU with about 20 GB of memory (the model is loaded in float32), about 20 minutes for `run_patching.py` (both languages, three targets) and about 25 minutes for `run_translate.py` (900 translations).
- `google/gemma-3-4b-it` is a gated model. Accept its licence on the Hugging Face Hub and log in once with the cache folder the job will use, for example `HF_HOME=/scratch1/$USER/hf_cache uv run hf auth login`. `slurm/run_gpu.sbatch` sets the same `HF_HOME`. The weights are about 8.6 GB. The revision is pinned in `config.MODEL_REVISION`.
- `run_glosses.py` needs the optional extra `japanese` (`fugashi`, `unidic-lite`).
- Library versions are pinned in `pyproject.toml` to the ones the stored results were produced with (`torch` 2.14.1, `transformers` 5.20.2, `tokenizers` 0.23.3). With `matplotlib` 3.11.2 the figures drawn here are the paper's files (see "What is stored and what is recomputed"); another version may place text differently.

## Files

| File | What it holds |
|---|---|
| `config.py` | Every constant: model id and revision, the prompt, the languages with their hard-coded word lists and particles, pair and candidate counts, seed, prediction targets and their prefill lengths, figure names, the nine constructions, judge constants and the digests of the judged batches, paths. Data only. |
| `stimuli.py` | The word lists of `config.py` per language (`LANGUAGES`), the `the N V the N` sentences, the check that a translation is valid, candidate sentences, pairing into original and counterfactual. |
| `prompting.py` | Loading the model, the chat prompt of App. B.1 (`encode`), the greedy answer, the run information written next to GPU outputs. |
| `patching.py` | Pair selection, answer prefill and residual-stream patching of one language (`select_pairs`, `patch_target`, `patch_language`). |
| `result.py` | `PatchingResult` (the content of one `.npz`) and `logit_dif`. |
| `figures.py` | What a figure shows of a result, its labels and title, the CJK fonts, the per-layer summary; the heat maps are drawn with `src/residualpatching/heatmap.py`. Also the migration curves (`migration_curves`, `draw_migration`). |
| `constructions.py` | The English sentences of Table 5: frames of the nine constructions built by rule, seeded sentences. |
| `translation.py` | Greedy translation of the construction sentences; reading and writing the CSV files. |
| `judging.py` | The expected head-final structure shown to the judges, the judge batches, the check that the batches on disk are the judged ones, reading and settling the stored verdicts. |
| `table5.py` | Rates with binomial standard errors, the LaTeX and Markdown tables. |
| `run_patching.py` | GPU: writes `results/patching/`. |
| `run_figures.py` | CPU: writes `results/figures/`. |
| `run_translate.py` | GPU: writes `results/table5/translations_<language>.csv`. |
| `run_judge_batches.py` | CPU: writes `results/table5/judge/batch_<k>.csv`. |
| `run_table5.py` | CPU: writes `results/table5/table5.tex` and `table5.md`; stops when the stored verdicts do not belong to the translations. |
| `run_glosses.py` | CPU, optional: prints MeCab glosses of the stored Japanese translations. |
| `fonts/` | `NotoSansJP-Regular.ttf`, `NotoSansKR-Regular.ttf` and their `README.md` (source, licence). |
| `results/` | Stored and generated results, tracked (next section). |

The patching itself (forward hooks on a Hugging Face decoder) is `src/residualpatching/hf_patch.py`. Tests are under `tests/experiments/exp3migrationheadsgemma/`, `tests/residualpatching/test_hf_patch.py` and `tests/residualpatching/test_heatmap.py`; they run on a CPU with a small rule-based stand-in for the model. A few tests use Gemma's tokenizer from the local Hugging Face cache and are skipped when it is not there (set `HF_HOME` to run them).

## What is stored and what is recomputed

| Under `results/` | Origin | Regenerated by |
|---|---|---|
| `patching/<language>/patching_<target>.npz` (6 files, about 0.6 MB) | Copied from the original run of 2026-11-30. The figures of the paper were drawn from these files. | `run_patching.py --force` (GPU). A new run also writes `patching_<target>_run_info.json` next to each result; the stored files have none, because the original run did not write one. |
| `table5/translations_<language>.csv` (2 files, 450 rows each) | Copied from the original run of 2026-12-01. These are the translations the judges read. | `run_translate.py --force` (GPU), which also writes `translations_<language>_run_info.json`; the stored files have none. |
| `table5/judge/batch_<k>.csv` (12 files) | Copied; identical to what `run_judge_batches.py` writes from the stored translations. Their sha256 digests are recorded in `config.JUDGED_BATCH_SHA256`, which ties the verdicts to the text that was judged. | `run_judge_batches.py` |
| `table5/judge/judge_instructions.md` | Copied: what each judge was told. | not regenerable |
| `table5/judge/verdicts_{a,b}_batch_<k>.csv` (24 files), `verdicts_adjudicated.csv` | Copied: written by the LLM judges on 2026-12-01. | not regenerable by a script |
| `figures/fig*.pdf`, `figures/fig*.png`, `figures/migration_by_layer.md` | Written by `run_figures.py` from the stored `.npz`. The paper includes the PDF versions. Each PDF here has the same objects (page content, heat-map image, embedded fonts) as the PDF used in the paper; the one difference is that it carries no creation date, so that a redraw gives the same bytes. Each PNG is byte-identical to the PNG that the original run wrote next to that PDF. | `run_figures.py` |
| `figures/migration_curves_<language>.{pdf,png}` (4 files) | Written by `run_figures.py` from the stored `.npz` on 2026-12-13, after the paper's figures. A redraw gives the same bytes. | `run_figures.py` |
| `table5/table5.tex`, `table5/table5.md` | Written by `run_table5.py` from the stored translations and verdicts. All 36 values and standard errors equal Table 5 of the paper. | `run_table5.py` |

The original runs used `transformers` 5.20.2 and `torch` 2.14.1 on one GPU and were started interactively; their command lines were not recorded. No script of this repository has been run on the real model yet: the GPU scripts are tested with a rule-based stand-in model and with Gemma's own tokenizer, and the patching hooks give the same tensors as the original code on small random Gemma 3 models. A GPU rerun is expected to reproduce the stored numbers closely but not bit for bit. If a recomputed translation differs from the stored one, the stored verdicts no longer apply to it: `run_judge_batches.py` and `run_table5.py` stop with a message in that case (see "Judging").

## How the patching runs work

Prompt (App. B.1). The user turn is one line, `Translate the following sentence from English to {Japanese|Korean}. Output only the translation: {english}`, put into Gemma's chat template with the generation prompt. The English sentence is lower case without a final period. Its words are the last tokens of the user turn, one token each (asserted for every prompt), followed by the five template tokens `<end_of_turn>`, newline, `<start_of_turn>`, `model`, newline. The full prompt of pair 1 for the Japanese matrix verb, as stored:

```
<bos><start_of_turn>user
Translate the following sentence from English to Japanese. Output only the translation: the dog chases the cat<end_of_turn>
<start_of_turn>model
犬が猫を
```

Stimuli. Sentences are `the N V the N` over the word lists of `config.py` (`NOUNS`, `VERBS`): 20 nouns and 14 verbs for Japanese, 8 nouns and 15 verbs for Korean. A sentence is valid when Gemma's own greedy translation starts with exactly subject noun, subject particle, object noun, object particle, first token of the verb. Of 402 candidate sentences per language (the language's two example sentences, then 400 drawn with seed 0), 318 are valid in Japanese and 304 in Korean. The valid sentences are paired in order into 32 pairs per language: the two sentences of a pair share no noun, and their verbs start with different target tokens. The same 32 pairs serve all three prediction targets. Pair 1, which labels the figures' columns, is `the dog chases the cat` (original) and `the fox watches the deer` (counterfactual) in Japanese, `the dog follows the bird` and `the cow grabs the crab` in Korean.

Prediction targets and answer prefix. The answer is prefilled with Gemma's own first greedy tokens, and the token after the prefill is scored:

| Target | Figure | Prefilled answer tokens | Prediction position | Patched positions |
|---|---|---|---|---|
| `subject_noun` | Fig 10 | none | last template token (newline) | 5 English + 5 template |
| `object_noun` | Fig 11 | subject noun, particle | subject particle | the above + 2 answer tokens |
| `matrix_verb` | Fig 9 | subject noun, particle, object noun, particle | object particle | the above + 4 answer tokens |

Patching. The patch sites are the embedding output and the output of each of the 34 layers (35 rows, `Layer 0` to `Layer 33`). One patched run replaces the original run's stream at one site and one position by the counterfactual run's stream there and reads the logits of the two scored tokens at the prediction position. The instruction tokens before the English sentence are not patched: they are identical in both prompts, and the measured difference between the two runs' streams there is 0 in all six stored results (`prefix_gap`).

LogitDif (Sec 3.3). With `d = logit(counterfactual's token) - logit(original's token)` at the prediction position, `LogitDif = (d_patched - d_original) / (d_counterfactual - d_original)` per pair: 0 is the unpatched original, 1 the unpatched counterfactual. A cell of a figure is the mean over the 32 pairs.

Figures. A figure shows the five English words, the prefilled answer tokens and the prediction position, and one grey column for the token being predicted. The template tokens are in the stored results but not in the figures, except the last one in Fig 10, where it is the prediction position. Their mean LogitDif is at most 0.045 at every layer. The number above the two token lines of a column counts the drawn columns from 1; it is not the token position in the prompt (the English words are at positions 18 to 22 of the 28-token prompt, and in Figs 9 and 11 five template positions lie between columns 5 and 6). Under a cell, `±` is the population standard deviation over the 32 pairs.

The numbers behind the sentences of Sec 6 and App. B.3, from `results/figures/migration_by_layer.md` (mean over 32 pairs, source English token / prediction position):

| Layer | Japanese verb | Korean verb | Japanese subject | Korean subject | Japanese object | Korean object |
|---|---|---|---|---|---|---|
| 16 | 0.85 / 0.05 | 0.83 / 0.04 | 0.99 / 0.00 | 0.98 / 0.00 | 0.97 / 0.00 | 1.01 / 0.01 |
| 17 | 0.70 / 0.11 | 0.65 / 0.09 | 0.98 / 0.01 | 0.97 / 0.01 | 0.96 / 0.01 | 1.00 / 0.03 |
| 21 | 0.31 / 0.48 | 0.20 / 0.62 | 0.92 / 0.07 | 0.91 / 0.06 | 0.85 / 0.13 | 0.89 / 0.20 |
| 22 | 0.28 / 0.60 | 0.18 / 0.72 | 0.82 / 0.16 | 0.81 / 0.15 | 0.63 / 0.37 | 0.57 / 0.53 |
| 23 | 0.11 / 0.79 | 0.06 / 0.89 | 0.47 / 0.48 | 0.38 / 0.53 | 0.22 / 0.77 | 0.11 / 0.92 |
| 25 | 0.03 / 0.91 | 0.01 / 0.95 | 0.34 / 0.61 | 0.20 / 0.72 | 0.14 / 0.85 | 0.06 / 0.96 |
| 26 | 0.01 / 0.93 | 0.00 / 0.97 | 0.13 / 0.81 | 0.03 / 0.95 | 0.04 / 0.94 | 0.01 / 0.99 |

### Migration curves

`results/figures/migration_curves_<language>` shows two columns of the three heat maps of a language as lines over the layers: LogitDif when the source English token is patched (blue) and when the prediction position is patched (red). There is one panel per prediction target (subject noun, object noun, matrix verb, from the top down) on a shared layer axis. A thin light line is one of the 32 pairs, a thick line the mean over the pairs, which is the value of the heat-map cell. The x-axis of every panel has the 34 layers, 0 to 33; the embedding output, the bottom row of the heat maps, is left out. The y-axis has ticks from 0 to 1 and runs from -0.15 to 1.2, because single pairs leave the interval (lowest and highest drawn value: -0.11 and 1.17).

The figure shows that the gradual handoff of the heat maps is not made by averaging pairs that switch at different layers: every pair by itself moves over several layers. For the Japanese matrix verb at layer 20, where the mean at the source token is 0.50, 31 of the 32 pairs lie between 0.2 and 0.8, and the standard deviation over the pairs is 0.16 (it would be 0.50 if every pair were at 0 or at 1).

## How Table 5 is made

Sentences. A construction `(s, o)` has `s` relative clauses nested at the matrix subject and `o` at the matrix object. Every clause is transitive and is a subject-gap clause (`the N that V the N`) or an object-gap clause (`the N that the N V`); a construction mixes all combinations of gap types evenly (1 to 16 sentence shapes per construction, 49 in all). The relativizer is always `that` and the determiner always `the`; the nouns and verbs are the word lists of the patching runs. These sentences are independent of the toy grammar of Sec 3.1. There are 50 sentences per construction and language (seed 0), 900 in all.

Translation. The answer prefix is empty and Gemma writes greedily until `<end_of_turn>`, with a limit of 96 new tokens.

Scores. *Same Syntax*: the translation has the structure of the head-final rendering: one main clause with subject, object and an active verb; every relative clause before the same head noun, with the same nesting and the same gap; no noun or verb missing, repeated or added; whatever words fill it. *Correct Translation*: Same Syntax, and every noun and verb is a correct translation of the English word in its place. A cell of the table is the proportion of the 50 sentences with the score, with the binomial standard error `sqrt(p (1 - p) / 50)`.

### Judging

The judging is not code, and no script in this repository can regenerate the verdicts. This is how the stored verdicts were produced on 2026-12-01:

1. `run_judge_batches.py` shuffled the 900 translations of both languages together (seed 0) and wrote 12 batches of 75 rows with the columns id, target language, English sentence, translation, and the expected head-final structure in English words (for example `tiger-SUBJ [deer-SUBJ chases] snake-OBJ mocks`). The construction of a sentence is not in the batch.
2. Every batch was read twice, independently, by an LLM judge: Claude Code agents running its `opus` model, recorded only as "Claude Opus". Each judge was given one batch file and `results/table5/judge/judge_instructions.md`, and wrote one file `verdicts_<judge>_batch_<k>.csv` with the columns id, `kind`, `words_correct`, reason. The two readings are named `a` and `b`. `kind` is `same` or one of seven ways of not having the expected structure; `words_correct` is 0 or 1. The instructions file is stored exactly as the judges received it; its first line names the script of the research repository that `run_judge_batches.py` replaces.
3. The two judges gave different scores for 11 of the 900 translations. These 11 rows, and 3 more rows in which both judges had gone against a ruling applied to all other rows, were settled in `verdicts_adjudicated.csv`, one row each with the reason. This file was not produced by a script; the repository does not record more about how it was written.
4. `run_table5.py` takes the adjudicated verdict where there is one and otherwise judge `a`'s, after checking that both judges give the same two scores.

A verdict file names a translation by its id only; the text it is about is the row of that id in the batch the judge read. `run_table5.py` therefore checks two things before it uses the stored verdicts, and stops if one fails: every translation equals the text of its id in the batch files, and the batch files are byte for byte the ones the verdicts were written for (their sha256 digests are in `config.JUDGED_BATCH_SHA256`). The stored verdicts can thus not be applied to recomputed translations, also not after `run_judge_batches.py --force` has rewritten the batches for them.

The judges name the same kind in 791 of the 900 rows; they differ mostly on which kind a broken translation is, which changes neither score. Counts per judge are in `results/table5/table5.md`.

The rulings of the adjudicated rows, as written in their reasons: 追いかける (chase) is not a translation of *follows*, because *chases* is a separate verb of the word list, while 追う is accepted for *follows*; surprise or startle (驚かせる, 놀라게 하다) is not a translation of *upsets*; plain see (見る, 보다) is accepted for *observes*; the misconjugated 押しる is read as 押す (push); an added adjective keeps the structure but is a wrong word; a final 것 is a sentence ending.

To judge new translations (after `run_translate.py --force` changed some, or for another model):

1. Run `run_judge_batches.py --force`. It replaces the batches that changed and names them. From here on `run_table5.py` stops.
2. Have every batch read twice following `judge_instructions.md` and save the readings as `verdicts_a_batch_<k>.csv` and `verdicts_b_batch_<k>.csv`, replacing the stored ones. A changed batch needs both readings again; the verdicts of an unchanged batch still apply.
3. Remove from `verdicts_adjudicated.csv` the rows of translations that changed, and settle there the rows where the two new scores differ.
4. Record the batches that were judged: replace the digests in `config.JUDGED_BATCH_SHA256` by the output of `sha256sum experiments/exp3migrationheadsgemma/results/table5/judge/batch_*.csv`.
5. Run `run_table5.py`.

The result depends on the judge and will not equal the stored table exactly. The tests that pin the stored verdicts and Table 5 then fail by design.

### Glosses

Sec 6 also mentions "manually reviewing a subset of glosses parsed from the morphological analyzer (Kudo et al., 2004)", which is MeCab. The script that produced those glosses was not kept, no gloss file was stored, and which translations were reviewed is not recorded. `run_glosses.py` is a reconstruction: it applies the authors' MeCab wrapper from another project (MeCab through `fugashi` with the dictionary `unidic-lite`) to the stored Japanese translations and prints, per translation, the English sentence, the expected structure and one line per morpheme (surface form, dictionary form, part of speech, inflection form). Its output is not an input of Table 5. There is no analyzer for Korean here.