"""Constants of model training (paper Sec 3.2, "Model Hyperparameters and Training Details" and "Training Results"). Data only.

The data side of Sec 3.2 (constructions, training mixtures, the stream, the evaluation sets, the position
offsets, the data seed) is in the ``grammar`` package; this module holds the numbers of the model, of the
optimisation and of the sweep. Where a value is not stated in the paper it is the value of the research code
that trained the paper's model, and the docstring says so.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------------------------------------------------
# Architecture (Sec 3.2: "hidden size 256, MLP dimension 1024, no dropout, and untied embeddings and unembedding")
# ---------------------------------------------------------------------------------------------------------------------

N_LAYER: int = 4
"""Transformer blocks of every model of the sweep (Sec 3.2 "Training Results": "4 layer 2 head GPT-2 architecture")."""

N_HEADS: tuple[int, ...] = (2, 4)
"""Attention heads per block of the two architectures of the sweep. The paper's model has 2; the 4-head model was
trained on every mixture next to it and is not analysed in the paper."""

PAPER_N_HEAD: int = 2
"""Attention heads per block of the paper's model (Sec 3.2: "4 layer 2 head")."""

D_MODEL: int = 256
"""Width of the residual stream (Sec 3.2: "hidden size 256")."""

D_MLP: int = 1024
"""Hidden width of the MLP of every block (Sec 3.2: "MLP dimension 1024")."""

DROPOUT: float = 0.0
"""Dropout probability of the embeddings, the residual branches and the attention weights (Sec 3.2: "no dropout")."""

TIE_EMBEDDINGS: bool = False
"""Whether the unembedding shares its matrix with the token embedding (Sec 3.2: "untied embeddings and unembedding
weights", "to keep the head-initial input and head-final output space separated")."""

# ---------------------------------------------------------------------------------------------------------------------
# Optimisation (Sec 3.2: "AdamW optimizer (eta = 1e-3, beta = (0.9, 0.95)), batch size of 256, and 75k steps")
# ---------------------------------------------------------------------------------------------------------------------

LEARNING_RATE: float = 1e-3
"""Peak learning rate of AdamW (Sec 3.2: "eta = 10^-3")."""

ADAM_BETAS: tuple[float, float] = (0.9, 0.95)
"""Moment coefficients of AdamW (Sec 3.2: "beta = (0.9, 0.95)")."""

WEIGHT_DECAY: float = 0.0
"""Decoupled weight decay of AdamW. Not stated in the paper; the value of the research code."""

GRAD_CLIP: float = 1.0
"""Largest L2 norm of the gradient over all parameters; a larger gradient is scaled down to it at every step.
Not stated in the paper; the value of the research code."""

BATCH_SIZE: int = 256
"""Sequences per optimiser step (Sec 3.2: "batch size of 256")."""

TOTAL_STEPS: int = 75_000
"""Optimiser steps of a run (Sec 3.2: "75k steps"). The paper's checkpoint is the one written after the last step."""

WARMUP_STEPS: int = 1_000
"""Steps of the linear warm-up of the learning rate (Sec 3.2: "a 1k step linear warmup")."""

DECAY_START_STEP: int = 50_000
"""Step at which the linear decay of the learning rate to zero begins (Sec 3.2: "a linear decay to zero after 50k
steps"). Between the warm-up and this step the rate stays at its peak, which the sentence of the paper leaves out."""

# ---------------------------------------------------------------------------------------------------------------------
# Evaluation and checkpoints during a run (not stated in the paper; the values of the research code)
# ---------------------------------------------------------------------------------------------------------------------

EVAL_EVERY: int = 2_500
"""Steps between two evaluations on the frozen evaluation sets; the last step is always evaluated."""

CHECKPOINT_EVERY: int = 5_000
"""Steps between two checkpoints; the last step is always saved, and so is ``DECAY_START_STEP``."""

EVAL_BATCH_SIZE: int = 1_024
"""Sequences per forward pass of an evaluation."""

RESUME_EVERY: int = 500
"""Steps between two saves of the resumable state of a run (weights, optimiser, schedule, step, elapsed time); the
value of the research code. The state is also saved at every checkpoint. It changes nothing in the run: a resumed
run continues from the saved weights and optimiser state and regenerates its batches from the step number."""

# ---------------------------------------------------------------------------------------------------------------------
# Seeds and the sweep (Sec 3.2: "For each training mixture, we train 5 seeds")
# ---------------------------------------------------------------------------------------------------------------------

SEEDS: tuple[int, ...] = (42, 43, 44, 45, 46)
"""The five run seeds of every training mixture and architecture (Sec 3.2: "we train 5 seeds"). A run seed sets the
initial weights and nothing else: the training stream is drawn from the data seed (``grammar.datasets.SEED``) and
is the same for every run of a mixture."""

PAPER_SEED: int = 42
"""Seed of the model the experiments analyse (Sec 3.2: "the single seed with the best performing
final-checkpoint")."""
