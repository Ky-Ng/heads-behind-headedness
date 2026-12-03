"""Training of the toy models (paper Sec 3.2, "Model Hyperparameters and Training Details" and "Training Results").

Modules, in the order of the paragraphs of Sec 3.2:

    config.py         every constant: architecture, optimisation, cadence, seeds
    batches.py        the data: one batch per step from the online training stream
    objective.py      the loss on head-initial and head-final words; shifted positions
    model.py          the GPT-2 architecture, its initialisation, the checkpoint files
    optim.py          AdamW and the learning-rate schedule
    evaluation.py     teacher-forced exact match on the frozen evaluation sets at the offsets 0, 50, 99
    train.py          the training loop of one run (mixture, architecture, seed)
    sweep.py          the sweep: final-step exact match of every run as tables
    run_train.py      command line: train one run
    run_evaluate.py   command line: evaluate a checkpoint
    run_results.py    command line: the tables of the sweep

The grammar, the training mixtures, the stream and the evaluation sets are in the ``grammar`` package.
See README.md in this folder.
"""
