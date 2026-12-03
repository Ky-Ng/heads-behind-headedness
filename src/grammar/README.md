# grammar: head-initial English, head-final Zapanese

This package is the toy grammar of the paper and the data made from it. It implements Sec 3.1 (the
synchronous context-free grammar that maps head-initial English to head-final "Zapanese": Tables 1, 3
and 4, Appendix A), the data side of Sec 3.2 (the constructions (s, o), frames, training mixtures, the
online training stream and the frozen evaluation sets), and the vocabulary and sequence template of
Sec 2.2 (`<bos> head-initial <sep> head-final`). It uses only the Python standard library. Everything
it generates is deterministic. The evaluation sets and the sample of the training stream that it writes
are equal, byte for byte, to the files the research code generated (see "Equality with the research
code").

## Files

| File | What it holds |
|---|---|
| `structure.py` | The clause tree of a sentence: `Clause` (verb class, subject, object) and `Noun` (optional relative clause of one of three kinds); the skeleton notation `N [_ V N] V N`; paths such as `S.subj.rc_sgap.obj`. |
| `rules.py` | Data only. Table 4 as a table of synchronous rules (`TABLE_4`), and Table 1 (`TABLE_1`), which is Table 4 without `Adj?` and `Adv?`. |
| `lexicon.py` | Data only. Table 3: the word lists, plural forms, and the probabilities of the caption. |
| `lexicalise.py` | Drawing words for a tree: nouns, verbs, number, agreement, optional determiners, adjectives and adverbs, relativizers. The order of the random draws is fixed here. |
| `linearise.py` | The head-initial and head-final word order of a tree. It executes `rules.py`: each node picks its Table 4 rule and emits its parts in the order of that rule's English or Zapanese side. Also the alignment between the two sides. |
| `constructions.py` | The construction (s, o); the nine transitive and three intransitive constructions; the paper's training mixture and the five mixtures of the sweep; the train / held-out split rule; the weights of the training stream. |
| `frame_ids.py` | Data only. The 506 frames with their frozen ids (`F001` ... `F888`, with holes), each as a skeleton. |
| `frames.py` | The frame table: id, tree, construction, split under the paper's mixture, longest sequence; the frames of every split and of every stream bucket of a mixture. |
| `vocab.py` | Token ids (equal to the checkpoints' `tokenizer.json`) and the sequence template. |
| `unused_words.py` | Data only. 53 words that have a token id in the checkpoints but never occur in the data. |
| `datasets.py` | The training stream, the frozen evaluation sets, position offsets and the position-table size, the CSV writer. |
| `run_generate.py` | Command line that writes the CSV files under `artifacts/dataset/`. |

## Commands

```bash
uv run python src/grammar/run_generate.py                  # the paper's mixture -> artifacts/dataset/00_02_12_21_22/
uv run python src/grammar/run_generate.py --mixture all    # the five mixtures of the sweep
uv run pytest tests/grammar src/grammar                    # tests and doctests of this package (about 20 s)
```

`artifacts/` is not tracked by git. One mixture takes about two seconds to generate and 12 MB on disk.

## How a sentence is made

```python
import random
from grammar.frames import frame
from grammar.lexicalise import lexicalise
from grammar.linearise import realise
from grammar.vocab import VOCAB, sequence

tree = frame("F007").clause                      # N [_ V N] V N, a (1,0) construction
lex = lexicalise(tree, random.Random(0))         # words, number, optional Det / Adj / Adv, which / who
pair = realise(tree, lex)                        # both word orders and their alignment
pair.head_initial                                # English words
pair.head_final                                  # Zapanese words, a permutation of the English ones
pair.source                                      # for each Zapanese word, the index of the English word it copies
ids = VOCAB.encode(sequence(pair.head_initial, pair.head_final))     # <bos> English <sep> Zapanese
```

The training stream and the evaluation sets are made the same way (`datasets.py`); their examples hold
the two sides as tuples of words, like `pair` above:

```python
from grammar.datasets import evaluation_sets, sample_training

batch = sample_training(256, random.Random("0:1"))     # 256 fresh examples of the training stream
report = evaluation_sets()["subj1_obj0_report"]        # the frozen report half of the held-out (1,0)
ids = VOCAB.encode(sequence(report[0].head_initial, report[0].head_final))
```

## The grammar (Sec 3.1)

### Table 4, as `rules.TABLE_4`

`?` marks an optional symbol. `linearise.py` reads the order of every phrase from this table.

| Left-hand side | English (head-initial) | Zapanese (head-final) | Description |
|---|---|---|---|
| S | DP1 V_dp Adv? DP2 | DP1 DP2 Adv? V_dp | transitive |
| S | DP V_in Adv? | DP Adv? V_in | intransitive |
| DP | Det? Adj? N | Det? Adj? N | noun phrase |
| DP | Det? Adj? N REL RC | Det? RC REL Adj? N | relative clause |
| RC | V_in Adv? | Adv? V_in | subject gap, intransitive |
| RC | V_dp Adv? DP | DP Adv? V_dp | subject gap, transitive |
| RC | DP V_dp Adv? | DP Adv? V_dp | object gap |
| REL | which \| who | which \| who | relativizer |

### Table 1, as `rules.TABLE_1`

Table 4 without the optional adjectives and adverbs.

| Left-hand side | English (head-initial) | Zapanese (head-final) | Description |
|---|---|---|---|
| S | DP1 V_dp DP2 | DP1 DP2 V_dp | transitive |
| S | DP V_in | DP V_in | intransitive |
| DP | Det? N | Det? N | noun phrase |
| DP | Det? N REL RC | Det? RC REL N | relative clause |
| RC | V_in | V_in | subject gap |
| RC | V_dp DP | DP V_dp | subject gap |
| RC | DP V_dp | DP V_dp | object gap |
| REL | which \| who | which \| who | relativizer |

### Table 3, as `lexicon.py`

Nouns and verbs are shown in the singular; each also has a distinct plural token (`cats`, `chase`).

| Class | # | Words |
|---|---|---|
| N | 26 | aardvark, bird, cat, dog, elephant, fox, goat, horse, iguana, jaguar, koala, lion, mole, newt, owl, pig, quail, rabbit, snake, tiger, urchin, vulture, wombat, xerus, yak, zebra |
| V_in | 26 | arrives, blinks, crawls, dances, exercises, flies, giggles, hides, itches, jumps, kneels, laughs, meditates, naps, oversleeps, pauses, quivers, rests, sleeps, tiptoes, unwinds, vanishes, waits, wobbles, yawns, zooms |
| V_dp | 26 | admires, bites, chases, drags, escorts, follows, grabs, hugs, ignores, joins, kicks, lifts, mocks, nudges, observes, pushes, questions, rescues, sees, touches, upsets, visits, watches, warns, yanks, zaps |
| Adj | 26 | angry, big, calm, dark, eager, fancy, gentle, happy, icy, jolly, kind, lazy, mean, nice, odd, proud, quiet, rude, shy, tiny, ugly, vain, wild, weary, young, zany |
| Adv | 26 | angrily, boldly, calmly, daily, eagerly, firmly, gently, happily, idly, joyfully, kindly, lazily, meekly, nicely, oddly, proudly, quietly, rudely, shyly, tenderly, urgently, vainly, wildly, warmly, yearly, zealously |
| Det (sg) | 3 | the, this, every |
| Det (pl) | 3 | the, these, those |
| REL | 2 | which, who |

Sampling (`lexicalise.lexicalise`, constants in `lexicon.py`): a noun is plural with probability 0.5
(`P_PLURAL`), takes a determiner of its number with probability 0.75 (`P_DETERMINER`, uniform over the
three) and an adjective with probability 0.5 (`P_ADJECTIVE`); a verb takes an adverb with probability
0.5 (`P_ADVERB`); a relative clause draws `which` or `who` uniformly. A verb agrees in number with its
subject, or with the head noun in a subject-gap relative clause. Words are drawn with replacement.

## Constructions, frames and training mixtures (Sec 3.2)

A transitive sentence is the construction (s, o): the relative-clause nesting degree at the matrix
subject and at the matrix object (`constructions.construction_of`). An intransitive sentence has only
the subject degree. A frame is one clause tree; `frames.FRAMES` holds all 506.

| Construction | Frames | Frame ids | Under the paper's mixture |
|---|---|---|---|
| (0,0) | 1 | F002 | train |
| (0,1) | 3 | F009-F011 | held out, `subj0_obj1` |
| (0,2) | 6 | F045-F050 | train |
| (1,0) | 3 | F006-F008 | held out, `subj1_obj0` |
| (1,1) | 9 | F012-F020 | held out, `subj1_obj1` |
| (1,2) | 18 | F053-F058, F079-F090 | train |
| (2,0) | 6 | F037-F042 | held out, `subj2_obj0` |
| (2,1) | 18 | F061-F078 | train |
| (2,2) | 36 | F101-F112, F117-F140 | train |
| intransitive (0) | 1 | F001 | train |
| intransitive (1) | 3 | F003-F005 | held out, `intransitive_subj1` |
| intransitive (2) | 6 | F029-F034 | train |
| three nested relative clauses | 396 | F493-F888 | evaluation only, `rc_rc_rc_matrix_{subject,object,both}` (132 / 120 / 144 frames) |

`constructions.PAPER_MIXTURE` is {(0,0), (0,2), (1,2), (2,1), (2,2)}: 86 training frames and 24 held-out
frames of depth <= 2. `constructions.SWEEP_MIXTURES` names the five mixtures of the sweep behind
"Training Results": `00_22`, `00_11_22`, `00_02_12_22`, `00_02_12_21_22` (the paper's) and
`00_02_12_20_21_22`. Functions that depend on the mixture take it as an argument and default to the
paper's. The properties `Frame.split` and `Frame.trained` answer for the paper's mixture; for another
mixture use `constructions.split_of(frame.clause, mixture)`.

Frame ids are frozen in `frame_ids.py`; its docstring explains the numbering and why it is kept (the
id is part of the random seeds of the evaluation sets and of the patching experiments).

## Data

**Training stream** (`datasets.sample_training`). Each example: a bucket by weight
(`constructions.stream_weights`: one bucket per trained construction with equal weight, plus one
`intransitive` bucket at 0.10; for the paper's mixture 0.18 x 5 + 0.10), a frame uniformly within the
bucket, fresh words, and a position offset uniform on 0..123 (`datasets.train_max_offset`).

**Evaluation sets** (`datasets.evaluation_sets`). Frozen: frame `F` contributes
`max(20, ceil(2000 / frames in its split))` distinct sentences (rounded up to even) drawn from
`random.Random(f"0:{F}")`. `dev` holds the sentences of the training frames; every held-out construction
and each of the three depth-3 splits is cut into `<split>_select` (first half of each frame's sentences)
and `<split>_report` (second half).

| Evaluation sets (paper's mixture) | Frames | Sentences per frame | Rows |
|---|---|---|---|
| `dev` | 86 | 24 | 2,064 |
| `subj1_obj1_select` / `_report` | 9 | 224 | 1,008 / 1,008 |
| `subj0_obj1_select` / `_report` | 3 | 668 | 1,002 / 1,002 |
| `subj1_obj0_select` / `_report` | 3 | 668 | 1,002 / 1,002 |
| `subj2_obj0_select` / `_report` | 6 | 334 | 1,002 / 1,002 |
| `intransitive_subj1_select` / `_report` | 3 | 668 | 1,002 / 1,002 |
| `rc_rc_rc_matrix_subject_select` / `_report` | 132 | 20 | 1,320 / 1,320 |
| `rc_rc_rc_matrix_object_select` / `_report` | 120 | 20 | 1,200 / 1,200 |
| `rc_rc_rc_matrix_both_select` / `_report` | 144 | 20 | 1,440 / 1,440 |

**Files** (`datasets.write_dataset`, `run_generate.py`): `frames.csv` (the frame table),
`filled/<evaluation set>.csv` and `filled/train_sample.csv` (25,600 examples of the stream from
`random.Random("0:train_sample")`, for inspection). No experiment reads `frames.csv`; the trainer can
read the files of `filled/` or call `datasets.evaluation_sets`, which returns the same sentences.

| Column | Meaning |
|---|---|
| `frames.csv`: `frame_id`, `clause_path` | frame id; the tree as `path:verb class` entries (`structure.describe`) |
| `split`, `bucket` | split under the mixture (`train`, a held-out construction, a depth-3 split); stream bucket of a training frame, empty otherwise |
| `construction` | the construction, `(1,0)` or `intransitive (1)`; `depth 3: <split>` for a frame with three nested relative clauses |
| `root_vclass`, `depth`, `n_clauses`, `n_rc_sgap`, `n_rc_ogap` | verb class of the matrix clause; nesting depth; number of clauses, of subject-gap and of object-gap relative clauses |
| `head_initial`, `head_final`, `n_tokens` | the bare example of the frame (singular nouns with `the`, `which`) in English and in Zapanese; its number of words |
| `longest_sequence` | tokens of the longest sequence of the frame (`Frame.longest_sequence`) |
| `head_final_twins` | the other frames with the same head-final word order (`frames.head_final_twins`) |
| `filled/*.csv`: `frame_id`, `frame_split`, `subset` | frame id, its split, the evaluation set (file) name |
| `source`, `target`, `length` | head-initial sentence, head-final sentence, number of words per side |
| `train_sample.csv`: `bucket`, `offset` | stream bucket and position offset of the example |

## Vocabulary and positions

`vocab.VOCAB` has 271 tokens: `<pad>` 0, `<bos>` 1, `<sep>` 2, then 268 words in sorted order. 215 are
the word forms of Table 3; 53 (`unused_words.UNUSED_WORDS`) never occur in the data. The ids equal the
`tokenizer.json` of the trained checkpoints. `datasets.N_POSITIONS` is 189: the longest sequence of any
frame (`datasets.MAX_SEQUENCE_LENGTH`, 90 tokens, a depth-3 frame with every optional slot filled) plus
the largest evaluation offset (99). The longest training sequence has 66 tokens, so training offsets
range over 0..123.

## Equality with the research code

The tests in `tests/grammar/` hold sha256 digests computed from the research repository and fail if
behaviour drifts. They read nothing outside this repository. "The research code's files" are the CSV
files that code generated on 2026-11-08, one folder per training mixture. They were compared with
those local files only; no dataset on the Hugging Face Hub was read or compared.

| What | Compared with | Test |
|---|---|---|
| the 18 files of `filled/` for the paper's mixture, byte for byte | the research code's files | `test_datasets.py::test_paper_dataset_files_equal_the_research_code` |
| `frames.csv` for the paper's mixture, byte for byte | the research code's `frames.csv` with three columns dropped and six renamed (below) | the same test |
| all files of the other four mixtures, in the same two ways | the research code's files, per mixture | `test_datasets.py::test_sweep_dataset_files_equal_the_research_code` |
| frame id -> tree, for the 506 frames | the research code's frame table | `test_frame_ids.py` |
| head-initial and head-final token sequences of the 506 frames | the research code's two templates | `test_linearise.py::test_templates_equal_the_research_code` |
| 80 lexicalisations from the seeds of the patching experiments, `random.Random(f"patching:{frame_id}:{i}")` | the research code's lexicaliser | `test_lexicalise.py::test_patching_seed_draws_equal_the_research_code` |
| token ids | `tokenizer.json` of the seed-42 checkpoint | `test_vocab.py` |
| stream weights, evaluation-set order, `N_POSITIONS` = 189, training offsets 0..123 | values printed by the research code | `test_constructions.py`, `test_datasets.py` |

`frames.csv` differs from the research code's file in its columns and in nothing else. The research file
had 18 columns. Three are not written: the research code's own name of the training mixture (the folder
name says which mixture a file belongs to) and two columns that restated the construction as labels of
relative-clause chains. Six are renamed to the paper's vocabulary:

| Column here | Column in the research code's file |
|---|---|
| `construction` | `cell` |
| `bucket` | `buckets` |
| `longest_sequence` | `longest_pair` |
| `head_final_twins` | `same_zapanese_as` |
| `head_initial` | `english` |
| `head_final` | `zapanese` |

The values of the 15 columns, the row order and the CSV formatting are those of the research file.

Independent of the research code, `test_linearise.py` expands `rules.TABLE_4` as a synchronous grammar
and checks that the linearisers generate exactly its language (110 sentence types with at most two
nested relative clauses, 506 with at most three), and `test_frame_ids.py` checks that an enumeration of
all relative-clause trees yields exactly the frozen frames.
