"""Regenerate structure.js, the data behind codebase-structure.html, from the code.

    python3 structure-visualizer/generate_structure.py

Run from anywhere. Only the standard library is used (Python 3.10 or later), and no file of the repository
is imported or executed: every file is read as text and Python files are parsed with ``ast``.

The page draws each code file of ``src/``, ``experiments/`` and ``slurm/`` as a node, in the order of the paper:
Sec 3.1 grammar, Sec 3.2 training, Sec 3.3 patching library and attention, Exp. 1 (Sec 4), Exp. 2 (Sec 5),
Exp. 3 (Sec 6, App. B), slurm. Tests and ``results/`` folders are not drawn.

Read from the code, for every file of :data:`FILES`:

* classes with their fields, methods and properties, functions, module constants and type aliases, each with its
  signature, the first paragraph of its docstring and its docstring example;
* the imports of other files of the repository (the edges), with the imported names;
* the third-party packages a file imports;
* the commands in the module docstring of a script, and the ``sbatch slurm/... <script>`` lines among them
  (the ``runs`` edges from the batch script).

Kept by hand in this file:

* :data:`ROWS` and :data:`GROUPS`: the layout, in the order of the paper;
* :data:`FILES`: one entry per file with its column, its kind and a one-paragraph description that names the paper
  section, figure or table the file implements.

The script stops with an error that names the file when a file has no entry in :data:`FILES`, when an entry has
no file, when a function, class or method has no docstring example, when a constant has no docstring, or when an
edge points at a file that is not drawn. The output carries no date: running the script twice on the same code
writes the same bytes.
"""

from __future__ import annotations

import ast
import io
import json
import re
import sys
import tokenize
from collections import Counter
from pathlib import Path

ROOT: Path = Path(__file__).resolve().parents[1]
"""The repository root: this folder sits at the top level of the repository."""

OUT: Path = Path(__file__).with_name("structure.js")
"""The generated file, loaded by codebase-structure.html through a ``<script>`` tag."""

CODE_ROOTS: tuple[str, ...] = ("src", "experiments")
"""Folders in which every ``.py`` file must have an entry in ``FILES`` (see ``unlisted_files`` for the one
exception, an ``__init__.py`` that holds nothing but its docstring)."""

BATCH_ROOT: str = "slurm"
"""Folder in which every file must have an entry in ``FILES``, except ``.gitkeep`` files and the job logs."""

BATCH_LOGS: str = "slurm/logs"
"""The folder of job logs under ``BATCH_ROOT``; its contents are not tracked and not drawn."""

KINDS: tuple[str, ...] = ("code", "data", "config", "doc")
"""What a node can be: ``code`` (logic or a script), ``data`` (a module whose docstring says "Data only."),
``config`` (the "Data only." module ``config.py`` that holds the constants of a package or experiment), ``doc``
(a Markdown file)."""

DATA_ONLY: str = "Data only."
"""The words by which the first paragraph of a module docstring marks a module without logic (house style of
this repository). A Python file is of kind ``data`` or ``config`` exactly when its docstring has them."""

PAPER_ITEM: re.Pattern[str] = re.compile(r"\b(Sec|Figs?|Tables?|App\.) ")
"""What every description in ``FILES`` must contain: a reference to a section, figure, table or appendix of the
paper, so that the page can be read next to the paper."""

COMMAND_STARTS: tuple[str, ...] = ("uv run ", "uv sync", "sbatch ")
"""A line of a module docstring that starts with one of these is shown on the page as a command of the file."""

SBATCH_COMMAND: re.Pattern[str] = re.compile(r"sbatch (?:-\S+ )*(slurm/\S+\.sbatch) (\S+\.py)\b")
"""A command line that submits a Python script through a batch script: group 1 is the batch script, group 2 the
Python script. Such a line in the docstring of the Python script itself becomes a ``runs`` edge."""

MAX_VALUE_LENGTH: int = 140
"""Longest value of a constant shown in full; a longer one is cut and ends in ``...`` (the frame table and the
word lists are hundreds of lines)."""

UPPER_CASE: re.Pattern[str] = re.compile(r"_?[A-Z][A-Z0-9_]*")
"""Name of a module constant, public or private."""

CAMEL_CASE: re.Pattern[str] = re.compile(r"[A-Z][A-Za-z0-9]*")
"""Name of a module-level type alias such as ``Construction`` (tested after ``UPPER_CASE``)."""

DUNDER: re.Pattern[str] = re.compile(r"__\w+__")
"""Module-level names of Python itself, such as ``__all__``; they are not shown."""

WHOLE_MODULE: str = "(module)"
"""What stands among the imported names of an edge when the module itself is imported (``import a.b`` or
``from a import b`` with ``b`` a module)."""

# ---------------------------------------------------------------- the drawing: rows, columns, files

ROWS: tuple[dict[str, str], ...] = (
    {"id": "grammar", "label": "Sec 3.1  Grammar  (src/grammar: Tables 1, 3, 4, App. A; the tokens of Sec 2.2; the data of Sec 3.2)"},
    {"id": "training", "label": "Sec 3.2  Training  (src/training: model, optimisation, evaluation, the sweep)"},
    {"id": "patching", "label": "Sec 3.3  Causal Interventions  (src/residualpatching: activation patching, LogitDif; src/attentionvis: the attention figure of Sec 5)"},
    {"id": "exp1", "label": "Sec 4  Exp. 1: Discovering Migration Heads  (experiments/exp1migrationheads: Fig 4, Table 2, Fig 6)"},
    {"id": "exp2", "label": "Sec 5  Exp. 2: Anchor Token Heads  (experiments/exp2anchortokenhead: Fig 7, the three interventions, Fig 8)"},
    {"id": "exp3", "label": "Sec 6, App. B  Exp. 3: Migration Heads in Large Language Models  (experiments/exp3migrationheadsgemma: Gemma-3-4b-it, Figs 9-11, Table 5)"},
    {"id": "slurm", "label": "slurm  (the GPU launcher of the training runs and of the Gemma runs)"},
)
"""The bands of the drawing from top to bottom, in the order of the paper. A labelled divider is drawn between
two rows."""

GROUPS: tuple[dict[str, str], ...] = (
    {"id": "grammar_rules", "row": "grammar", "label": "src/grammar  (Sec 3.1: trees, Tables 1, 3, 4, word order)"},
    {"id": "grammar_tokens", "row": "grammar", "label": "src/grammar  (Sec 2.2: vocabulary, sequence template)"},
    {"id": "grammar_data", "row": "grammar", "label": "src/grammar  (Sec 3.2: constructions, frames, datasets)"},
    {"id": "training_config", "row": "training", "label": "src/training  (constants)"},
    {"id": "training_run", "row": "training", "label": "src/training  (data, objective, model, optimiser, loop)"},
    {"id": "training_results", "row": "training", "label": "src/training  (evaluation, sweep: Training Results)"},
    {"id": "training_scripts", "row": "training", "label": "src/training  (run scripts)"},
    {"id": "patching_toy", "row": "patching", "label": "src/residualpatching  (toy model: pairs, sites, patching)"},
    {"id": "patching_shared", "row": "patching", "label": "src/residualpatching  (LogitDif, heat map, large-model hooks)"},
    {"id": "attention", "row": "patching", "label": "src/attentionvis  (attention patterns, Fig 7)"},
    {"id": "exp1_config", "row": "exp1", "label": "experiments/exp1migrationheads  (constants)"},
    {"id": "exp1_logic", "row": "exp1", "label": "experiments/exp1migrationheads  (Sec 4.1 residual stream, Sec 4.2 single heads)"},
    {"id": "exp1_scripts", "row": "exp1", "label": "experiments/exp1migrationheads  (run scripts)"},
    {"id": "exp2_config", "row": "exp2", "label": "experiments/exp2anchortokenhead  (constants)"},
    {"id": "exp2_logic", "row": "exp2", "label": "experiments/exp2anchortokenhead  (anchors, sentences, interventions, result files)"},
    {"id": "exp2_scripts", "row": "exp2", "label": "experiments/exp2anchortokenhead  (run scripts)"},
    {"id": "exp3_config", "row": "exp3", "label": "experiments/exp3migrationheadsgemma  (constants)"},
    {"id": "exp3_patching", "row": "exp3", "label": "experiments/exp3migrationheadsgemma  (patching: Figs 9-11)"},
    {"id": "exp3_table5", "row": "exp3", "label": "experiments/exp3migrationheadsgemma  (translation accuracy: Table 5)"},
    {"id": "exp3_scripts", "row": "exp3", "label": "experiments/exp3migrationheadsgemma  (run scripts)"},
    {"id": "slurm", "row": "slurm", "label": "slurm  (GPU launcher)"},
)
"""The columns. Each belongs to a row; within a row the columns stand left to right in this order, which puts a
file to the left of most files that import it. A label of the form ``path  (note)`` is drawn on two lines."""

FILES: tuple[tuple[str, str, str, str], ...] = (
    # ------------------------------------------------------------ src/grammar
    ("src/grammar/structure.py", "grammar_rules", "code",
     "Sec 3.1, Tables 1 and 4. The clause tree of one sentence: Clause (verb class, subject, object) and Noun, which may carry one relative clause of one of the three kinds of Table 4 (subject gap intransitive, subject gap transitive, object gap). The tree fixes everything that changes word order between head-initial English and head-final Zapanese. Two written forms: the skeleton, e.g. 'N [_ V N] V N', and dotted paths such as S.subj.rc_sgap.obj, which key the words of a sentence."),
    ("src/grammar/rules.py", "grammar_rules", "data",
     "Sec 3.1, Tables 1 and 4. Data only. The synchronous context-free grammar as a table of rules, each with a head-initial (English) and a head-final (Zapanese) right-hand side over the same symbols: TABLE_4 (the full grammar, with the optional Adj and Adv) and TABLE_1 (Table 4 without them). linearise.py reads the order of every phrase from this table."),
    ("src/grammar/lexicon.py", "grammar_rules", "data",
     "Table 3 and its caption. Data only. The words shared by English and Zapanese (nouns and verbs with separate singular and plural forms, determiners, adjectives, adverbs, relativizers) and the per-slot probabilities of the caption, with which lexicalise.py draws."),
    ("src/grammar/lexicalise.py", "grammar_rules", "code",
     "Sec 3.1, Table 3 and its caption. Draws the words of a clause tree, once per sentence: for every noun a noun, its number, an optional determiner and adjective and, where the noun carries a relative clause, the relativizer; for every clause a verb that agrees with its controller and an optional adverb. The order of the random draws is part of the dataset definition: evaluation sets, training stream and counterfactual pairs are all reproduced from seeds."),
    ("src/grammar/linearise.py", "grammar_rules", "code",
     "Table 4, App. A. The head-initial and the head-final word order of a clause tree, both produced by executing the rules of rules.py: each node picks its Table 4 rule and emits its parts in the order of that rule's English or Zapanese side. realise() returns both sides with, for every head-final word, the head-initial position it is a copy of."),
    ("src/grammar/vocab.py", "grammar_tokens", "code",
     "Sec 2.2. Token ids, equal to those of the trained checkpoints (<pad> 0, <bos> 1, <sep> 2, then every word in sorted order), and the sequence template '<bos> head-initial <sep> head-final': one token per word, no end-of-sequence token."),
    ("src/grammar/unused_words.py", "grammar_tokens", "data",
     "Data only. Vocabulary items of the trained checkpoints that no rule of the paper's grammar (Tables 1 and 4) generates. The list exists so that vocab.py gives every word of Table 3 the id it has in the checkpoints; nothing else uses it."),
    ("src/grammar/constructions.py", "grammar_data", "code",
     "Sec 3.2. The construction (s, o): the relative-clause nesting degree at the matrix subject and at the matrix object; the nine transitive and three intransitive constructions; the paper's training mixture {(0,0), (0,2), (1,2), (2,1), (2,2)} and the five mixtures of the sweep; the rule that splits frames into trained and held-out; the weights of the training stream."),
    ("src/grammar/frame_ids.py", "grammar_data", "data",
     "Sec 3.2. Data only. The frames with their frozen ids, each as a skeleton: the trees with at most two nested relative clauses, which make up the constructions, and the trees with three, used only to evaluate deeper nesting. A frame id is part of the random seeds of the experiments, so the numbering is kept as it was in the research code."),
    ("src/grammar/frames.py", "grammar_data", "code",
     "Sec 3.2. The frame table: every clause tree of the dataset with its id, its construction, its depth, its longest sequence and its split under the paper's mixture; lookup by id (frame), the frames of every split and of every bucket of the training stream of a mixture."),
    ("src/grammar/datasets.py", "grammar_data", "code",
     "Sec 3.2. The data: the online training stream (every example drawn fresh: a bucket by weight, a frame, words, a position offset), the frozen evaluation sets (dev, and a _select and a _report half of every held-out split), the evaluation offsets 0, 50 and 99, the size of the position table, and the CSV writer."),
    ("src/grammar/run_generate.py", "grammar_data", "code",
     "Sec 3.2. Script: writes the dataset as CSV files (the frame table, the frozen evaluation sets, a sample of the training stream), for the paper's training mixture or for the five mixtures of the sweep. Deterministic; standard library only."),
    # ------------------------------------------------------------ src/training
    ("src/training/config.py", "training_config", "config",
     "Sec 3.2, 'Model Hyperparameters and Training Details' and 'Training Results'. Data only. The constants of the model, of the optimisation and of the sweep: architecture, AdamW, schedule, batch size, steps, evaluation and checkpoint cadence, seeds. The data side of Sec 3.2 is in src/grammar."),
    ("src/training/batches.py", "training_run", "code",
     "Sec 3.2. The training data as tensors: the batch of optimiser step t is drawn fresh from the training stream with a generator seeded by the data seed and t, encoded and padded, each example with its position offset. Every run of a mixture therefore sees the same batches in the same order."),
    ("src/training/objective.py", "training_run", "code",
     "Sec 3.2. The loss: next-token cross-entropy, averaged over the positions whose target is a head-initial or head-final word (<sep> and padding do not count), and the shifted position ids of a sequence with an offset."),
    ("src/training/model.py", "training_run", "code",
     "Sec 3.2. The model: a small GPT-2 with untied embeddings in the two architectures of the sweep (4 layers with 2 heads, the paper's model, and 4 layers with 4 heads), its seeded construction, its tokenizer and its checkpoint folder."),
    ("src/training/optim.py", "training_run", "code",
     "Sec 3.2. AdamW and the learning-rate schedule as it was run: linear warm-up, the peak rate, linear decay to zero."),
    ("src/training/train.py", "training_run", "code",
     "Sec 3.2. The training loop of one run (training mixture, architecture, seed): model and optimiser, one batch per step from the stream, gradient clipping, evaluation and checkpoints at their cadence, the run folder with run_config.json and metrics.csv, optional Weights & Biases logging."),
    ("src/training/evaluation.py", "training_results", "code",
     "Sec 3.2. Teacher-forced exact match on the frozen evaluation sets at the position offsets 0, 50 and 99: result rows per evaluation set, frame and offset, their pooling and their means, the text of exact_match.md, CSV reading and writing."),
    ("src/training/sweep.py", "training_results", "code",
     "Sec 3.2, 'Training Results'. The sweep over training mixtures, architectures and seeds: the last evaluation of a run as rows, the score of a run per split, the mean over seeds per mixture and architecture, the seed with the highest mean over the held-out constructions, the text of sweep.md and the rows of per_run.csv."),
    ("src/training/run_train.py", "training_scripts", "code",
     "Sec 3.2. Script: trains one run, by default the paper's model. A full run is a GPU job, submitted with slurm/run_gpu.sbatch. Writes run_config.json, metrics.csv and the checkpoints of the run under artifacts/training/."),
    ("src/training/run_evaluate.py", "training_scripts", "code",
     "Sec 3.2. Script: evaluates a checkpoint, by default the paper's, and writes exact_match.md and exact_match_by_frame.csv under src/training/results/evaluation/. The _report rows are the numbers behind 'near-ceiling generalization' in 'Training Results'."),
    ("src/training/run_results.py", "training_scripts", "code",
     "Sec 3.2, 'Training Results'. Script: the tables of the sweep (sweep.md, per_run.csv), from the stored final-step metrics of the paper's runs or, with --runs, from training runs made with run_train.py."),
    # ------------------------------------------------------------ src/residualpatching
    ("src/residualpatching/model.py", "patching_toy", "code",
     "Sec 3.2 (the model), Sec 3.3 (the method). Finds the checkpoint of the paper's model, loads it as a plain Hugging Face model (load_hf) and as a TransformerLens TransformerBridge whose hooked activations are the trained model's own values (load_bridge, checked against an unwrapped copy), and gives the position ids of a run at a position offset."),
    ("src/residualpatching/counterfactuals.py", "patching_toy", "code",
     "Sec 4.1, 'Setup'. Original / counterfactual sentence pairs of one frame with disjoint lexical items: the original is drawn under a modification skeleton, the counterfactual replaces every word by another of the same class and number. Pair i of a frame is a function of the frame, the skeleton and i alone; the first 32 are the stimuli of Fig 4, Table 2 and Fig 6."),
    ("src/residualpatching/sites.py", "patching_toy", "code",
     "Sec 3.3, Sec 4.1. Where the toy model is patched and scored: the residual-stream sites that are the rows of Fig 4 (the stream entering layer 0, then the stream leaving each layer) and, per sentence, the prediction positions, their head-initial source positions (Fig 3) and the part of speech each predicts."),
    ("src/residualpatching/patch.py", "patching_toy", "code",
     "Sec 3.3, Sec 4.1, Fig 4. Residual-stream activation patching of the toy model: one activation of the counterfactual run written into the original run at one site and one position, for the full grid of sites and positions and for all pairs of a frame at once. The result keeps the logits at every prediction position, so every metric is computed afterwards without another run."),
    ("src/residualpatching/heads.py", "patching_toy", "code",
     "Sec 4.2, Table 2, Fig 6. Activation patching of single attention heads of the toy model: the output z of head 0, of head 1 or of both heads of a layer is replaced, at the prediction position, by that of the counterfactual run."),
    ("src/residualpatching/headoutput.py", "patching_toy", "code",
     "Sec 5. Reading one attention head of the toy model (attention pattern, value vectors, output z) and rerunning or greedily decoding with its output overwritten at chosen query positions: what the three interventions on the Anchor Token Head share. Also the two exact-match tests, and what an output vector adds to the residual stream."),
    ("src/residualpatching/metrics.py", "patching_shared", "code",
     "Sec 3.3 (LogitDif), Sec 4. LogitDif, the normalized logit difference: 0 when the patched run behaves like the original, 1 when it behaves like the counterfactual. Its mean and spread over pairs (Fig 4); the per-position summary of where a word migrates and whether another position holds a copy of it (Sec 4.1); the per-position rows of single-head patching (Fig 6) and their pooling by part of speech (Table 2). Everything is computed from stored logits; no model is run."),
    ("src/residualpatching/heatmap.py", "patching_shared", "code",
     "Figs 4, 9, 10, 11. The heat map of every residual-stream patching figure: mean LogitDif as patch layers (rows) by patch positions (columns), the spread under each mean, and a grey band over the positions after the prediction position. Saves PNG and PDF."),
    ("src/residualpatching/hf_patch.py", "patching_shared", "code",
     "Sec 3.3, used in Sec 6 and App. B.3 (Figs 9, 10, 11). Residual-stream activation patching of a Hugging Face decoder through plain forward hooks, for Gemma-3-4b-it: caching the stream at every site, the patch grid over sites and positions, and the row labels Embedding, Layer 0, ... that Fig 4 shares."),
    # ------------------------------------------------------------ src/attentionvis
    ("src/attentionvis/patterns.py", "attention", "code",
     "Sec 5, Fig 7. Runs one sequence '<bos> head-initial <sep> head-final' through the checkpoint loaded with eager attention, keeps the attention probabilities of every head and whether the model translates the sentence, and cuts out what Fig 7 shows for one head: the head-initial words as queries, <bos> and the head-initial words as keys."),
    ("src/attentionvis/labels.py", "attention", "code",
     "Sec 5, Fig 7. The word class printed under each head-initial token in the right panel of Fig 7."),
    ("src/attentionvis/figure.py", "attention", "code",
     "Sec 5, Fig 7. The two-panel attention figure: the attention matrix on the left and, on the right, the same values as lines between the tokens, one line for every value of at least MIN_ATTENTION, with a width proportional to the value. Saves PNG and PDF."),
    # ------------------------------------------------------------ experiments/exp1migrationheads
    ("experiments/exp1migrationheads/config.py", "exp1_config", "config",
     "Sec 4 (Fig 4, Table 2, Fig 6). Data only. Every constant of Experiment 1: pairs per frame, the frames, the skeletons, the examples and panels of Fig 4, the rows, columns and bold rule of Table 2, the frame, examples and drawing constants of Fig 6, the paths."),
    ("experiments/exp1migrationheads/fig4.py", "exp1_logic", "code",
     "Sec 4.1, Fig 4. Residual-stream patching of a frame at every layer and position, after checking that the model translates its pairs; the cells of a panel (mean and standard deviation of LogitDif over the pairs), its drawing with src/residualpatching/heatmap.py, the values page and the stored LogitDif."),
    ("experiments/exp1migrationheads/depth_budget.py", "exp1_logic", "code",
     "Sec 4.1, the claims without a figure: the depth budget of each part of speech and the absence of backup positions. The residual-stream patching of Fig 4 on the frames of config.FRAMES with every optional slot filled, reduced to one row per prediction position: where the word arrives, where it has left its source, and whether a third position carries it."),
    ("experiments/exp1migrationheads/table2.py", "exp1_logic", "code",
     "Sec 4.2, Table 2. Single-head patching of the frames of config.FRAMES, pooled by the part of speech a prediction position predicts: per position the mean of LogitDif over the pairs, then per part of speech the mean and the population standard deviation of those means. The cell format and bold rule, the LaTeX and Markdown tables, the CSV of the per-position values."),
    ("experiments/exp1migrationheads/fig6.py", "exp1_logic", "code",
     "Sec 4.2, Fig 6. The LogitDif of head 0, head 1 and both heads of a layer at every prediction position of one frame: the per-position rows, the drawing (layer 3 above layer 2), the CSV of the plotted values."),
    ("experiments/exp1migrationheads/run_fig4_residual_patching.py", "exp1_scripts", "code",
     "Sec 4.1, Fig 4a-d. Script: writes the four panels (determiner, relativizer, verb, noun), fig4_values.md and fig4_logit_dif.npz under results/."),
    ("experiments/exp1migrationheads/run_depth_budget.py", "exp1_scripts", "code",
     "Sec 4.1, the text on depth budget and backup positions. Script: writes depth_budget.md and depth_budget_positions.csv under results/."),
    ("experiments/exp1migrationheads/run_table2_head_patching.py", "exp1_scripts", "code",
     "Sec 4.2, Table 2. Script: writes table2_head_patching.tex, table2_head_patching.md and table2_positions.csv under results/."),
    ("experiments/exp1migrationheads/run_fig6_head_patching.py", "exp1_scripts", "code",
     "Sec 4.2, Fig 6. Script: writes the figure and fig6_values.csv under results/."),
    # ------------------------------------------------------------ experiments/exp2anchortokenhead
    ("experiments/exp2anchortokenhead/config.py", "exp2_config", "config",
     "Sec 5 (Figs 7 and 8). Data only. Every constant of Experiment 2: the head (layer 1 head 0), the six anchor classes, the three sentences of Fig 7, the skeletons and the seed of the sentences of the interventions, recipient and donor counts, the swap frames with their skeletons, position offsets and conditions, the sentence of Fig 8, the paths."),
    ("experiments/exp2anchortokenhead/anchors.py", "exp2_logic", "code",
     "Sec 5, 'Setup'; Fig 7. The anchor token of every head-initial word, by a rule on the clause tree: <bos> for the words of the matrix subject outside a relative clause, the matrix verb for itself and for what follows it in the matrix clause, the relativizer for the words of the relative clause it opens. One Position per position of a sequence, and where the anchor token of each of the six classes stands."),
    ("experiments/exp2anchortokenhead/stimuli.py", "exp2_logic", "code",
     "Sec 5. The sentences of the three interventions: the frames with at most two nested relative clauses, the seeded sampler (the first sentences of a frame are recipients, the following ones donors), and the variant with alternating relativizers for the swap."),
    ("experiments/exp2anchortokenhead/anchor_attention.py", "exp2_logic", "code",
     "Sec 5, 'Setup' ('Each token attends to its corresponding anchor token'). Measures on the donor sentences of every frame how much layer 1 head 0 attends to the anchor token of each class, by the anchor class of the word, and at how many positions the word's own anchor token is the most-attended one."),
    ("experiments/exp2anchortokenhead/bank.py", "exp2_logic", "code",
     "Sec 5, the two replacement experiments. The donor bank: the output of the Anchor Token Head at every head-initial word of the donor sentences of every frame, its overall mean (intervention 1) and its six class means taken over the frames other than the recipient's (intervention 2)."),
    ("experiments/exp2anchortokenhead/replacement.py", "exp2_logic", "code",
     "Sec 5, the 'necessity' and the 'shared across constructions' experiments. Replaces the head's output at every head-initial word position of a recipient sentence by one mean, or by the mean of the word's anchor class, and scores the translation by exact match, frame by frame."),
    ("experiments/exp2anchortokenhead/swap.py", "exp2_logic", "code",
     "Sec 5, the third intervention; Fig 8. Swaps the values of two relativizers through the Anchor Token Head: the words that read a relativizer receive the other relativizer's value, in proportion to their attention to it. The traded target (the translation with the contents of the two clauses exchanged), the two controls, the score, the loop over skeletons and position offsets."),
    ("experiments/exp2anchortokenhead/tables.py", "exp2_logic", "code",
     "Sec 5 (Figs 7 and 8). The result files of Experiment 2: the Markdown pages and CSV rows that the scripts write under results/ (the values behind Fig 7, the attention to the anchor tokens, the two replacement experiments, the swap, the example of Fig 8), with the titles and opening paragraphs of the pages."),
    ("experiments/exp2anchortokenhead/run_fig7_attention.py", "exp2_scripts", "code",
     "Sec 5, Fig 7a-c. Script: draws the attention of layer 1 head 0 on the three hand-written sentences and writes the figures and fig7_attention.md under results/."),
    ("experiments/exp2anchortokenhead/run_anchor_attention.py", "exp2_scripts", "code",
     "Sec 5, 'Setup'. Script: writes anchor_attention.md and anchor_attention.csv under results/."),
    ("experiments/exp2anchortokenhead/run_donor_bank.py", "exp2_scripts", "code",
     "Sec 5. Script: writes the donor bank of the two replacement experiments, artifacts/donor_bank.npz. Run once before the two replacement scripts."),
    ("experiments/exp2anchortokenhead/run_mean_replacement.py", "exp2_scripts", "code",
     "Sec 5, intervention 1 ('necessity'). Script: writes mean_replacement.md and mean_replacement.csv under results/."),
    ("experiments/exp2anchortokenhead/run_class_mean_replacement.py", "exp2_scripts", "code",
     "Sec 5, intervention 2 ('shared across constructions'). Script: writes class_mean_replacement.md and class_mean_replacement.csv under results/."),
    ("experiments/exp2anchortokenhead/run_swap.py", "exp2_scripts", "code",
     "Sec 5, intervention 3; Fig 8. Script: writes swap.md, swap.csv and fig8_example.md under results/."),
    # ------------------------------------------------------------ experiments/exp3migrationheadsgemma
    ("experiments/exp3migrationheadsgemma/config.py", "exp3_config", "config",
     "Sec 6, App. B (Figs 9-11, Table 5). Data only. Every constant of Experiment 3: the model id and revision, the prompt of App. B.1, the Japanese and Korean word lists and particles, pair and candidate counts, the seed, the prediction targets and their prefill lengths, figure names, the nine constructions, the judge constants and the digests of the judged batches, the paths."),
    ("experiments/exp3migrationheadsgemma/stimuli.py", "exp3_patching", "code",
     "Sec 6, Figs 9-11. The stimuli of the patching runs: 'the N V the N' sentences over the word lists of each language, the check that Gemma's own greedy translation starts with subject noun, particle, object noun, particle and the first token of the verb (so that the prefilled answer is what the model writes itself), the candidate sentences and their pairing into original and counterfactual."),
    ("experiments/exp3migrationheadsgemma/prompting.py", "exp3_patching", "code",
     "App. B.1. Loading the model, the translation prompt in Gemma's chat template (encode), the greedy answer, and the run information written next to GPU outputs. Shared by the patching runs and Table 5."),
    ("experiments/exp3migrationheadsgemma/patching.py", "exp3_patching", "code",
     "Sec 6, App. B.3, Figs 9-11. For one language: selects valid original / counterfactual pairs and, for each prediction target (matrix subject, matrix object, matrix verb), patches the residual stream of the counterfactual run into the original run at every layer and at every position from the English sentence to the prediction position, with src/residualpatching/hf_patch.py."),
    ("experiments/exp3migrationheadsgemma/result.py", "exp3_patching", "code",
     "Sec 3.3, Figs 9-11. PatchingResult, what one patching run stores (one language, one prediction target), and LogitDif computed from it."),
    ("experiments/exp3migrationheadsgemma/figures.py", "exp3_patching", "code",
     "Sec 6, App. B.3, Figs 9, 10, 11. What a figure shows of a stored result (the English words, the prefilled answer tokens, the prediction position), its labels and title, the fonts for Japanese and Korean, and the per-layer summary. Draws with src/residualpatching/heatmap.py."),
    ("experiments/exp3migrationheadsgemma/constructions.py", "exp3_table5", "code",
     "Sec 6, App. B.2, Table 5. The English sentences of Table 5: the frames of the nine constructions (s, o) with relative clauses, built by rule, and the seeded sentences that cycle through them. Each frame carries the head-final order of a correct translation, which the judges are shown."),
    ("experiments/exp3migrationheadsgemma/translation.py", "exp3_table5", "code",
     "Sec 6, App. B.2, Table 5. Gemma's greedy translations of the construction sentences, with an empty answer prefix; reading and writing the CSV files."),
    ("experiments/exp3migrationheadsgemma/judging.py", "exp3_table5", "code",
     "Sec 6 ('LLM as judge'), Table 5. The blinded judge batches, the check that the batches on disk are the ones that were judged, and reading and settling the stored verdicts of the two judges. The judging itself is not code."),
    ("experiments/exp3migrationheadsgemma/table5.py", "exp3_table5", "code",
     "Sec 6, App. B.2, Table 5. Same Syntax and Correct Translation per construction and language, as proportions with binomial standard errors; the LaTeX and Markdown tables."),
    ("experiments/exp3migrationheadsgemma/run_patching.py", "exp3_scripts", "code",
     "Sec 6, App. B.3: the data of Figs 9, 10, 11. Script, a GPU job submitted with slurm/run_gpu.sbatch: writes one patching result per language and prediction target under results/patching/. The stored results are not recomputed without --force; --smoke N is the trial run."),
    ("experiments/exp3migrationheadsgemma/run_figures.py", "exp3_scripts", "code",
     "Sec 6, App. B.3, Figs 9, 10, 11. Script (CPU): draws the six figures from the stored patching results and writes migration_by_layer.md, under results/figures/."),
    ("experiments/exp3migrationheadsgemma/run_translate.py", "exp3_scripts", "code",
     "Sec 6, App. B.2: the raw material of Table 5. Script, a GPU job submitted with slurm/run_gpu.sbatch: writes Gemma's translations of the construction sentences, one CSV file per language under results/table5/. The stored files are not recomputed without --force."),
    ("experiments/exp3migrationheadsgemma/run_judge_batches.py", "exp3_scripts", "code",
     "Sec 6, App. B.2, Table 5. Script (CPU): writes the blinded judge batches under results/table5/judge/ from the stored translations; stops if a batch would differ from the one that was judged."),
    ("experiments/exp3migrationheadsgemma/run_table5.py", "exp3_scripts", "code",
     "Sec 6, App. B.2, Table 5. Script (CPU): writes table5.tex and table5.md under results/table5/ from the stored translations and judge verdicts; stops when the verdicts do not belong to the translations."),
    ("experiments/exp3migrationheadsgemma/run_glosses.py", "exp3_scripts", "code",
     "Sec 6 ('manually reviewing a subset of glosses'). Script (CPU, optional, needs the extra 'japanese'): prints MeCab morpheme glosses of the stored Japanese translations of Table 5, for reading by hand. A reconstruction: the script of the original review was not kept, and its output is not an input of Table 5."),
    # ------------------------------------------------------------ slurm
    ("slurm/run_gpu.sbatch", "slurm", "code",
     "The one GPU launcher of the repository: sbatch slurm/run_gpu.sbatch <script.py> [arguments], submitted from the repository root. It runs the training of Sec 3.2 and the two Gemma-3-4b-it runs of Sec 6 (patching, translations). Account, partition, module names and scratch paths are those of the authors' cluster and have to be changed elsewhere."),
    ("slurm/README.md", "slurm", "doc",
     "What run_gpu.sbatch asks for and runs, why slurm/logs/ is tracked, and what to change on another cluster. The GPU jobs are the training of Sec 3.2 and the Gemma-3-4b-it runs of Sec 6."),
)
"""One entry per drawn file: (path from the repository root, column id of ``GROUPS``, kind of ``KINDS``,
description). The nodes of a column are stacked in this order. A description says which paper section, figure or
table the file implements (checked against ``PAPER_ITEM``)."""

HEADER: str = """// Codebase structure data for codebase-structure.html.
//
// GENERATED by generate_structure.py in this folder: edit that script, not this file.
// Loaded via <script src="structure.js"> so the page works from file:// without a server.
//
// rows   : [{id, label}]  top-to-bottom bands of the drawing, in the order of the paper.
// groups : [{id, row, label}]  the columns; group.row says which band a column belongs to.
// nodes  : [{path, group, kind, description, functions, sections, packages, packages_deferred}]
//   kind              "code" | "data" (module that says "Data only.") | "config" | "doc"
//   functions         [{name, kind, signature, description, example_input, example_output}], in file order;
//                     kind is "class" | "def" | "method" | "prop" | "const" | "type"
//   sections          [{title, lines}]  text read from the file: the commands of a script, the lines of the batch script
//   packages          third-party packages imported when the file is imported
//   packages_deferred third-party packages imported only inside a function, for type checking or in a try block
// edges  : [{from, to, kind, names}]  meaning  `from` requires `to`.
//   kind "import": a Python import, names = the imported names ("(module)": the module itself)
//   kind "runs"  : the batch script `from` is the documented way to run the script `to`

window.CODEBASE = """
"""The comment that opens structure.js and the assignment the JSON payload follows. It carries no date."""


def summary(docstring: str | None) -> str:
    """Return the first paragraph of a docstring on one line.

    Parameters
    ----------
    docstring : str or None

    Returns
    -------
    str

    Examples
    --------
    >>> summary("Do a thing.\\n\\nMore detail.")
    'Do a thing.'
    >>> summary(None)
    ''
    """
    if not docstring:
        return ""
    return re.sub(r"\s+", " ", docstring.strip().split("\n\n")[0]).strip()


def docstring_example(docstring: str | None) -> tuple[list[str], str, str]:
    """Split the Examples section of a NumPy-style docstring into prose, input and output.

    Parameters
    ----------
    docstring : str or None
        A docstring without its indentation, as ``ast.get_docstring`` returns it.

    Returns
    -------
    tuple[list[str], str, str]
        (prose lines, the ``>>>`` and ``...`` lines joined without their prompts, the output lines joined);
        empty when the docstring has no Examples section.

    Examples
    --------
    >>> docstring_example("Add.\\n\\nExamples\\n--------\\n>>> 1 + 1\\n2\\n")
    ([], '1 + 1', '2')
    >>> docstring_example("Add.\\n\\nExamples\\n--------\\nIn a loop:\\n\\n>>> for i in (1, 2):\\n...     print(i)\\n1\\n2\\n")
    (['In a loop:'], 'for i in (1, 2):\\n    print(i)', '1\\n2')
    """
    match = re.search(r"^Examples\n-{3,}\n", docstring or "", re.M)
    if not match:
        return [], "", ""
    body = docstring[match.end():]
    next_section = re.search(r"^\S.*\n-{3,}\n", body, re.M)
    if next_section:
        body = body[:next_section.start()]
    prose, inputs, outputs, previous = [], [], [], "blank"
    for line in body.split("\n"):
        text = line.strip()
        if not text:
            previous = "blank"
        elif text.startswith(">>>") or (text.startswith("...") and previous == "code"):
            inputs.append(text[4:] if text[3:4] == " " else text[3:])
            previous = "code"
        elif previous in ("code", "output"):
            outputs.append(text)
            previous = "output"
        else:
            prose.append(text)
            previous = "prose"
    return prose, "\n".join(inputs), "\n".join(outputs)


def commands(docstring: str | None) -> list[str]:
    """Return the command lines of a module docstring.

    Parameters
    ----------
    docstring : str or None

    Returns
    -------
    list[str]
        The lines that start with one of ``COMMAND_STARTS``, without their indentation, in order.

    Examples
    --------
    >>> commands("Fig 4.\\n\\n    uv run python run_fig4.py   # CPU\\n\\nwrites the panels with uv run.")
    ['uv run python run_fig4.py   # CPU']
    """
    lines = [line.strip() for line in (docstring or "").split("\n")]
    return [line for line in lines if line.startswith(COMMAND_STARTS)]


def batch_sections(text: str) -> list[dict]:
    """Read what the page shows of a Slurm batch script.

    Parameters
    ----------
    text : str
        The content of the batch script.

    Returns
    -------
    list[dict]
        Sections ``{"title", "lines"}``: the ``sbatch`` commands of the header comment, the ``#SBATCH`` lines, and
        the lines that are executed. A section without lines is left out.

    Examples
    --------
    >>> script = "#!/bin/bash\\n#   sbatch slurm/run_gpu.sbatch <script.py>\\n#SBATCH --mem=40G\\n\\nmodule purge\\n"
    >>> [(section["title"].split(" (")[0], section["lines"]) for section in batch_sections(script)]
    [('Commands', ['sbatch slurm/run_gpu.sbatch <script.py>']), ('Resources requested', ['--mem=40G']), ('What the job runs', ['module purge'])]
    """
    lines = text.splitlines()
    usage = [match.group(1) for line in lines if (match := re.match(r"#\s+(sbatch .+)$", line))]
    directives = [line.split(None, 1)[1] for line in lines if line.startswith("#SBATCH ")]
    executed = [line.rstrip() for line in lines if line.strip() and not line.startswith("#")]
    sections = [
        {"title": "Commands (from the header comment)", "lines": usage},
        {"title": "Resources requested (the #SBATCH lines)", "lines": directives},
        {"title": "What the job runs (the lines that are not comments)", "lines": executed},
    ]
    return [section for section in sections if section["lines"]]


def python_entries(source: str, path: str) -> list[dict[str, str]]:
    """Read the classes, functions, constants and type aliases of a Python file.

    Parameters
    ----------
    source : str
        The text of the file.
    path : str
        Its path, used in error messages.

    Returns
    -------
    list[dict[str, str]]
        One entry per item in file order, a class directly followed by its class constants, methods and
        properties. Keys: ``name``, ``kind`` (``class``, ``def``, ``method``, ``prop``, ``const``, ``type``),
        ``signature``, ``description`` (first paragraph of the docstring), ``example_input``, ``example_output``.

    Raises
    ------
    ValueError
        If a function, class or method has no docstring or no docstring example, if a constant or type alias is
        not followed by a string literal, if a module-level name is neither ``UPPER_CASE`` nor ``CamelCase``, or
        if one statement assigns several module-level names.

    Examples
    --------
    >>> source = '''
    ... N_PAIRS: int = 32  # as in the paper
    ... \"\"\"Pairs per frame (Sec 4.1).\"\"\"
    ...
    ... def double(x: int = 1) -> int:
    ...     \"\"\"Return twice x.
    ...
    ...     Examples
    ...     --------
    ...     >>> double(2)
    ...     4
    ...     \"\"\"
    ...     return 2 * x
    ... '''
    >>> for entry in python_entries(source, "example.py"):
    ...     print(entry["kind"], "|", entry["signature"], "|", entry["description"], "|", entry["example_input"], "|", entry["example_output"])
    const | N_PAIRS: int | Pairs per frame (Sec 4.1). | 32 | (module constant)
    def | double(x: int = 1) -> int | Return twice x. | double(2) | 4
    >>> python_entries("def f():\\n    return 1\\n", "example.py")
    Traceback (most recent call last):
        ...
    ValueError: example.py: f has no docstring
    """
    entries: list[dict[str, str]] = []

    def add(name: str, kind: str, signature: str, description: str, example_input: str, example_output: str) -> None:
        entries.append({"name": name, "kind": kind, "signature": signature, "description": description,
                        "example_input": example_input, "example_output": example_output})

    def value_of(node: ast.AST) -> str:
        # The value as it is written in the file (1e-3 stays 1e-3), on one line and without its comments.
        lines = ("(" + (ast.get_source_segment(source, node) or "") + ")").split("\n")
        for token in tokenize.generate_tokens(io.StringIO("\n".join(lines)).readline):
            if token.type == tokenize.COMMENT:
                lines[token.start[0] - 1] = lines[token.start[0] - 1][:token.start[1]]
        text = re.sub(r"\s+", " ", "\n".join(lines)[1:-1]).strip()
        return text if len(text) <= MAX_VALUE_LENGTH else text[:MAX_VALUE_LENGTH - 3] + "..."

    def note_after(statements: list[ast.stmt], index: int, name: str) -> str:
        after = statements[index + 1] if index + 1 < len(statements) else None
        if isinstance(after, ast.Expr) and isinstance(after.value, ast.Constant) and isinstance(after.value.value, str):
            return summary(after.value.value)
        raise ValueError(f"{path}: {name} is not followed by a string literal that says what it is")

    def documented(node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef, name: str, kind: str, signature: str, note: str = "") -> None:
        docstring = ast.get_docstring(node)
        if not docstring:
            raise ValueError(f"{path}: {name} has no docstring")
        prose, example_input, example_output = docstring_example(docstring)
        if not (example_input or example_output):
            raise ValueError(f"{path}: {name} has no docstring example")
        description = summary(docstring) + note + (" Example context: " + " ".join(prose) if prose else "")
        add(name, kind, signature, description, example_input, example_output)

    def parameter(argument: ast.arg, default: ast.expr | None, prefix: str = "") -> str:
        annotation = f": {ast.unparse(argument.annotation)}" if argument.annotation else ""
        equals = " = " if annotation else "="
        return prefix + argument.arg + annotation + (equals + ast.unparse(default) if default is not None else "")

    def parameters(node: ast.FunctionDef | ast.AsyncFunctionDef, drop_first: bool) -> str:
        # Written as in the source (`x: int = 1`); ast.unparse would print `x: int=1`.
        arguments = node.args
        positional = arguments.posonlyargs + arguments.args
        defaults = [None] * (len(positional) - len(arguments.defaults)) + list(arguments.defaults)
        parts = [parameter(argument, default) for argument, default in zip(positional, defaults)]
        if arguments.posonlyargs:
            parts.insert(len(arguments.posonlyargs), "/")
        if arguments.vararg:
            parts.append(parameter(arguments.vararg, None, "*"))
        elif arguments.kwonlyargs:
            parts.append("*")
        parts += [parameter(argument, default) for argument, default in zip(arguments.kwonlyargs, arguments.kw_defaults)]
        if arguments.kwarg:
            parts.append(parameter(arguments.kwarg, None, "**"))
        return ", ".join(parts[1:] if drop_first else parts)

    def returns(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
        return f" -> {ast.unparse(node.returns)}" if node.returns else ""

    def is_class_constant(item: ast.stmt) -> bool:
        return isinstance(item, ast.AnnAssign) and ast.unparse(item.annotation).startswith("ClassVar")

    def read_class(node: ast.ClassDef) -> None:
        fields = [f"{item.target.id}: {ast.unparse(item.annotation)}" + (f" = {ast.unparse(item.value)}" if item.value is not None else "")
                  for item in node.body if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name) and not is_class_constant(item)]
        methods = [item for item in node.body if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))]
        initialiser = next((method for method in methods if method.name == "__init__"), None)
        constructor = ", ".join(fields) if fields or initialiser is None else parameters(initialiser, drop_first=True)
        bases = ", ".join(ast.unparse(base) for base in node.bases)
        is_dataclass = any("dataclass" in ast.unparse(decorator) for decorator in node.decorator_list)
        inherited = ", whose fields come before the ones shown" if is_dataclass else ""
        documented(node, node.name, "class", f"{node.name}({constructor})", f" Bases: {bases}{inherited}." if bases else "")
        for index, item in enumerate(node.body):
            if is_class_constant(item):
                name = f"{node.name}.{item.target.id}"
                add(name, "const", f"{name}: {ast.unparse(item.annotation)}", note_after(node.body, index, name),
                    value_of(item.value) if item.value is not None else "", "(class constant)")
        for method in methods:
            name = f"{node.name}.{method.name}"
            decorators = {ast.unparse(decorator) for decorator in method.decorator_list}
            if decorators & {"property", "cached_property", "functools.cached_property"}:
                documented(method, name, "prop", f"{name}:{returns(method)[3:]}" if method.returns else name)
            elif "staticmethod" in decorators:
                documented(method, name, "method", f"{name}({parameters(method, drop_first=False)}){returns(method)}", " Static method.")
            else:
                note = " Class method." if "classmethod" in decorators else ""
                documented(method, name, "method", f"{name}({parameters(method, drop_first=True)}){returns(method)}", note)

    body = ast.parse(source).body
    for index, statement in enumerate(body):
        if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
            documented(statement, statement.name, "def", f"{statement.name}({parameters(statement, drop_first=False)}){returns(statement)}")
        elif isinstance(statement, ast.ClassDef):
            read_class(statement)
        elif isinstance(statement, (ast.Assign, ast.AnnAssign)):
            targets = statement.targets if isinstance(statement, ast.Assign) else [statement.target]
            if len(targets) != 1 or not isinstance(targets[0], ast.Name):
                raise ValueError(f"{path}: line {statement.lineno} assigns several module-level names at once; give each its own line and docstring")
            name = targets[0].id
            if DUNDER.fullmatch(name):
                continue
            annotation = f": {ast.unparse(statement.annotation)}" if isinstance(statement, ast.AnnAssign) else ""
            value = value_of(statement.value) if statement.value is not None else ""
            if UPPER_CASE.fullmatch(name):
                add(name, "const", name + annotation, note_after(body, index, name), value, "(module constant)")
            elif CAMEL_CASE.fullmatch(name):
                add(name, "type", f"{name}{annotation} = {value}", note_after(body, index, name), value, "(type alias)")
            else:
                raise ValueError(f"{path}: module-level name {name} is neither an UPPER_CASE constant nor a CamelCase type alias")
    return entries


def python_imports(source: str, path: str) -> list[tuple[str, tuple[str, ...], bool]]:
    """List the import statements of a Python file, wherever they stand.

    Parameters
    ----------
    source : str
        The text of the file.
    path : str
        Its path, used in error messages.

    Returns
    -------
    list[tuple[str, tuple[str, ...], bool]]
        Per imported module, in the order of the lines: its dotted name, the names imported from it (empty for
        ``import module``), and whether the statement stands at module level, i.e. runs when the file is imported
        (False inside a function, under ``if TYPE_CHECKING:`` or in a ``try`` block).

    Raises
    ------
    ValueError
        For a relative import: the repository uses absolute imports only.

    Examples
    --------
    >>> source = "import numpy as np\\nfrom grammar.frames import FRAMES, frame\\ndef draw():\\n    import matplotlib.pyplot as plt\\n"
    >>> python_imports(source, "example.py")
    [('numpy', (), True), ('grammar.frames', ('FRAMES', 'frame'), True), ('matplotlib.pyplot', (), False)]
    """
    tree = ast.parse(source)
    at_module_level = {id(statement) for statement in tree.body}
    found: list[tuple[int, str, tuple[str, ...], bool]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found += [(node.lineno, alias.name, (), id(node) in at_module_level) for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level or node.module is None:
                raise ValueError(f"{path}: line {node.lineno} is a relative import; write the full module name")
            found.append((node.lineno, node.module, tuple(alias.name for alias in node.names), id(node) in at_module_level))
    return [(module, names, top) for _, module, names, top in sorted(found, key=lambda item: item[0])]


def repository_packages() -> frozenset[str]:
    """Return the names of the importable top-level packages of the repository.

    Returns
    -------
    frozenset[str]
        Every folder under ``src/`` that has an ``__init__.py``, and ``experiments`` (the packages that
        ``pyproject.toml`` installs).

    Examples
    --------
    >>> sorted(repository_packages())
    ['attentionvis', 'experiments', 'grammar', 'residualpatching', 'training']
    """
    return frozenset(init.parent.name for init in (ROOT / "src").glob("*/__init__.py")) | {"experiments"}


def module_file(module: str) -> str | None:
    """Return the file of a dotted module name of the repository.

    Parameters
    ----------
    module : str
        For example ``grammar.frames`` or ``experiments.exp1migrationheads.config``.

    Returns
    -------
    str or None
        The path from the repository root (``module.py`` or ``module/__init__.py``), or None when no such file
        exists.

    Examples
    --------
    >>> module_file("grammar.rules"), module_file("experiments.exp1migrationheads.config")
    ('src/grammar/rules.py', 'experiments/exp1migrationheads/config.py')
    >>> module_file("grammar"), module_file("grammar.no_such_module")
    ('src/grammar/__init__.py', None)
    """
    parts = module.split(".")
    stem = ROOT.joinpath(*parts) if parts[0] == "experiments" else ROOT.joinpath("src", *parts)
    for candidate in (stem.parent / (stem.name + ".py"), stem / "__init__.py"):
        if candidate.is_file():
            return candidate.relative_to(ROOT).as_posix()
    return None


def resolve_imports(path: str, imports: list[tuple[str, tuple[str, ...], bool]]) -> tuple[dict[str, list[str]], list[str], list[str]]:
    """Sort the imports of a file into files of the repository and third-party packages.

    Parameters
    ----------
    path : str
        The importing file, used in error messages.
    imports : list[tuple[str, tuple[str, ...], bool]]
        As returned by :func:`python_imports`.

    Returns
    -------
    tuple[dict[str, list[str]], list[str], list[str]]
        (imported file of the repository -> the names imported from it, with ``WHOLE_MODULE`` for the module
        itself; third-party packages imported at module level, sorted; third-party packages imported only
        elsewhere, sorted). Standard-library modules are dropped.

    Raises
    ------
    ValueError
        If a module of a repository package has no file.

    Examples
    --------
    >>> imports = [("json", (), True), ("numpy", (), True), ("matplotlib.pyplot", (), False),
    ...            ("grammar.rules", ("TABLE_4", "Rule"), True), ("residualpatching", ("heatmap",), True)]
    >>> resolve_imports("example.py", imports)
    ({'src/grammar/rules.py': ['TABLE_4', 'Rule'], 'src/residualpatching/heatmap.py': ['(module)']}, ['numpy'], ['matplotlib'])
    """
    packages = repository_packages()
    files: dict[str, list[str]] = {}
    at_import: set[str] = set()
    deferred: set[str] = set()
    for module, names, at_module_level in imports:
        top = module.split(".")[0]
        if top in packages:
            target = module_file(module)
            if target is None:
                raise ValueError(f"{path}: imports {module}, which has no file in the repository")
            submodules = {name: module_file(f"{module}.{name}") for name in names} if target.endswith("__init__.py") else {}
            for name in names or (WHOLE_MODULE,):
                imported = files.setdefault(submodules.get(name) or target, [])
                name = WHOLE_MODULE if submodules.get(name) else name
                if name not in imported:
                    imported.append(name)
        elif top not in sys.stdlib_module_names:
            (at_import if at_module_level else deferred).add(top)
    return files, sorted(at_import), sorted(deferred - at_import)


def unlisted_files() -> list[str]:
    """Compare the files on disk with ``FILES`` and describe every difference.

    A ``.py`` file under ``CODE_ROOTS`` and a file under ``BATCH_ROOT`` (``.gitkeep`` files and the job logs
    excepted) must have an entry, and an entry must have a file. One kind of file needs no entry: an
    ``__init__.py`` whose only statement is its docstring, which marks a package and holds no code.

    Returns
    -------
    list[str]
        One message per offending file, naming it; empty when disk and ``FILES`` agree.

    Examples
    --------
    >>> unlisted_files()
    []
    """
    listed = {path for path, _, _, _ in FILES}
    on_disk: set[str] = set()
    for folder in CODE_ROOTS:
        for file in (ROOT / folder).rglob("*.py"):
            statements = ast.parse(file.read_text(encoding="utf-8")).body
            only_docstring = len(statements) <= 1 and all(
                isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and isinstance(s.value.value, str) for s in statements)
            if not (file.name == "__init__.py" and only_docstring):
                on_disk.add(file.relative_to(ROOT).as_posix())
    for file in (ROOT / BATCH_ROOT).rglob("*"):
        path = file.relative_to(ROOT).as_posix()
        if file.is_file() and file.name != ".gitkeep" and not path.startswith(BATCH_LOGS + "/"):
            on_disk.add(path)
    problems = [f"{path}: the file exists but has no entry in FILES" for path in sorted(on_disk - listed)]
    problems += [f"{path}: FILES has an entry but the file does not exist" for path in sorted(listed - on_disk) if not (ROOT / path).is_file()]
    return problems


def read_node(path: str, group: str, kind: str, description: str) -> tuple[dict, list[dict]]:
    """Read one file of ``FILES`` into its node and the edges that start at it.

    Parameters
    ----------
    path : str
        Path from the repository root.
    group : str
        Column id.
    kind : str
        One of ``KINDS``.
    description : str
        The hand-written description.

    Returns
    -------
    tuple[dict, list[dict]]
        The node, and its edges ``{"from", "to", "kind", "names"}``: one ``import`` edge from the file to every
        file of the repository it imports and, for a script whose docstring gives an ``sbatch`` command for
        itself, one ``runs`` edge from the batch script to the file.

    Raises
    ------
    ValueError
        If a Python file has no module docstring, or if its kind disagrees with the "Data only." mark of its
        docstring; and what :func:`python_entries`, :func:`python_imports` and :func:`resolve_imports` raise.

    Examples
    --------
    >>> node, edges = read_node("src/grammar/lexicon.py", "grammar_rules", "data", "Table 3. Data only.")
    >>> node["kind"], node["packages"], [(edge["to"], edge["kind"]) for edge in edges]
    ('data', [], [('src/grammar/structure.py', 'import')])
    """
    text = (ROOT / path).read_text(encoding="utf-8")
    node = {"path": path, "group": group, "kind": kind, "description": description,
            "functions": [], "sections": [], "packages": [], "packages_deferred": []}
    edges: list[dict] = []
    if path.endswith(".py"):
        docstring = ast.get_docstring(ast.parse(text))
        if not docstring:
            raise ValueError(f"{path}: the module has no docstring")
        if (DATA_ONLY in summary(docstring)) != (kind in ("data", "config")):
            raise ValueError(f"{path}: kind {kind!r} in FILES disagrees with the module docstring, which "
                             f"{'says' if DATA_ONLY in summary(docstring) else 'does not say'} {DATA_ONLY!r}")
        node["functions"] = python_entries(text, path)
        files, node["packages"], node["packages_deferred"] = resolve_imports(path, python_imports(text, path))
        edges += [{"from": path, "to": target, "kind": "import", "names": names} for target, names in files.items()]
        lines = commands(docstring)
        if lines:
            node["sections"] = [{"title": "Commands (from the module docstring)", "lines": lines}]
        launchers = dict.fromkeys(match.group(1) for line in lines if (match := SBATCH_COMMAND.match(line)) and match.group(2) == path)
        edges += [{"from": launcher, "to": path, "kind": "runs", "names": []} for launcher in launchers]
    elif path.endswith(".sbatch"):
        node["sections"] = batch_sections(text)
    return node, edges


def build() -> dict:
    """Build the whole structure: rows, columns, nodes and edges.

    Returns
    -------
    dict
        The object assigned to ``window.CODEBASE``.

    Raises
    ------
    ValueError
        With one line per problem: a file without an entry or an entry without a file, a duplicate entry, an
        unknown column, row or kind, a description that names no paper section, figure or table, an edge to a
        file that is not drawn; and what :func:`read_node` raises.

    Examples
    --------
    >>> structure = build()
    >>> sorted(structure)
    ['edges', 'groups', 'nodes', 'rows']
    >>> paths = {node["path"] for node in structure["nodes"]}
    >>> all(edge["from"] in paths and edge["to"] in paths for edge in structure["edges"])
    True
    """
    group_ids = {group["id"] for group in GROUPS}
    row_ids = {row["id"] for row in ROWS}
    problems = unlisted_files()
    problems += [f"{path}: listed {n} times in FILES" for path, n in Counter(path for path, _, _, _ in FILES).items() if n > 1]
    problems += [f"{path}: unknown column {group!r}" for path, group, _, _ in FILES if group not in group_ids]
    problems += [f"{path}: unknown kind {kind!r}" for path, _, kind, _ in FILES if kind not in KINDS]
    problems += [f"{path}: the description names no section, figure, table or appendix of the paper" for path, _, _, text in FILES if not PAPER_ITEM.search(text)]
    problems += [f"column {group['id']}: unknown row {group['row']!r}" for group in GROUPS if group["row"] not in row_ids]
    problems += [f"column {group_id}: no file in FILES" for group_id in sorted(group_ids - {group for _, group, _, _ in FILES})]
    if problems:
        raise ValueError("\n".join(problems))

    nodes, edges = [], []
    for entry in FILES:
        node, node_edges = read_node(*entry)
        nodes.append(node)
        edges += node_edges
    paths = {node["path"] for node in nodes}
    problems = [f"{edge['from']}: {edge['kind']} edge to {edge['to']}, which is not a file in FILES" for edge in edges if edge["to"] not in paths]
    problems += [f"{edge['to']}: {edge['kind']} edge from {edge['from']}, which is not a file in FILES" for edge in edges if edge["from"] not in paths]
    if problems:
        raise ValueError("\n".join(problems))
    return {"rows": list(ROWS), "groups": list(GROUPS), "nodes": nodes, "edges": edges}


def render(structure: dict) -> str:
    """Return the text of structure.js for a structure.

    Parameters
    ----------
    structure : dict
        As returned by :func:`build`.

    Returns
    -------
    str
        ``HEADER``, the structure as indented JSON (non-ASCII characters kept as they are), ``;`` and a newline.

    Examples
    --------
    >>> text = render({"rows": [], "groups": [], "nodes": [], "edges": []})
    >>> text[len(HEADER):]
    '{\\n  "rows": [],\\n  "groups": [],\\n  "nodes": [],\\n  "edges": []\\n};\\n'
    """
    return HEADER + json.dumps(structure, ensure_ascii=False, indent=2) + ";\n"


def main() -> None:
    """Write structure.js and print what it holds.

    Returns
    -------
    None

    Examples
    --------
    >>> main()  # doctest: +SKIP
    wrote structure-visualizer/structure.js: 76 files, ...
    """
    structure = build()
    OUT.write_text(render(structure), encoding="utf-8")
    kinds = Counter(entry["kind"] for node in structure["nodes"] for entry in node["functions"])
    edge_kinds = Counter(edge["kind"] for edge in structure["edges"])
    print(f"wrote {OUT.relative_to(ROOT).as_posix()}: {len(structure['nodes'])} files in {len(GROUPS)} columns and {len(ROWS)} rows; "
          f"{kinds['class']} classes, {kinds['def']} functions, {kinds['method']} methods, {kinds['prop']} properties, "
          f"{kinds['const']} constants, {kinds['type']} type aliases; "
          f"{edge_kinds['import']} import edges, {edge_kinds['runs']} runs edges")


if __name__ == "__main__":
    main()
