# Grammar

This package holds a synchronous context free grammar between a toy head-initial English and head-final "Zapanese".

English is head-initial: verb before object, relative clause after its noun. Zapanese is the same vocabulary head-final: object before verb, relative clause before its noun with the relativizer clause-final. Every Zapanese sentence is a permutation of its English sentence.

## Synchronous Context Free Grammar

A synchronous context free grammar expands a left hand side into two right hand sides (one English, one Zapanese). For a more in-depth analysis of Synchronous CFGs, see David Chiang's [An Introduction to Synchronous Grammars](https://academicweb.nd.edu/~dchiang/papers/synchtut.pdf)

## Package Layout
```
src/grammar/
├── README.md                     # this file: the contract for the package
├── __init__.py                   # public API: NT, Rule, Derivation, SCFG (does not exist yet)
├── scfg.py                       # the engine (black box) and the entry point that takes a grammar folder
├── temp_scfg.py                  # scratch copy of the engine; tests import this today, fold into scfg.py
├── grammars/                     # one folder per grammar; the folder name is the grammar name
│   └── grammar_00_11_22_depth2/
│       └── cfg.py                # production rules and terminal symbols for this grammar
└── out/
    └── frames/
        ├── grammar_00_11_22_depth2-frames.csv   # Output 1: frame id, metadata, frame
        └── grammar_00_11_22_depth2-filled.csv   # Output 2: lexicalizations of each frame

tests/
└── test_scfg.py                  # executable spec for the engine, built on Chiang's toy grammars
```

## Terms
Terms follow the RC ladder datasets (e.g. [`english_zapanese_rc_ladder_relativizer_fix_train_00_22_12_02-frames`](https://huggingface.co/datasets/kylelovesllms/english_zapanese_rc_ladder_relativizer_fix_train_00_22_12_02-frames) and its [`-filled`](https://huggingface.co/datasets/kylelovesllms/english_zapanese_rc_ladder_relativizer_fix_train_00_22_12_02-filled) companion).

- A `frame` is the clause tree of a sentence pair: the matrix clause, the verb class of every clause (`V_in` intransitive, `V_dp` transitive), and where each relative clause attaches (`subj` / `obj`) and what it gaps (`rc_sgap` / `rc_ogap`). A frame fixes structure only; every lexical choice stays open. Example, frame `F012`:
    - `clause_path`: `S:V_dp, S.subj.rc_sgap:V_in, S.obj.rc_sgap:V_in`
    - bare English: *the aardvark which arrives admires the bird which blinks*
    - bare Zapanese: *the arrives which aardvark the blinks which bird admires*
- In SCFG terms a frame is a derivation in which only the structural categories (clauses, verb phrases, relative clauses) have been expanded and the lexical categories (N, V, Det, Adj, Adv, relativizer) are still open slots. A flat list such as [NP V NP] is the frame's bare yield, not the frame itself: two frames can share a yield.
- A frame is `filled` (lexicalized) when every open slot draws a word. Within a frame every filled sentence draws fresh words, number, determiners, adjectives, adverbs and relativizer (`which` / `who`); verbs agree with their subjects. Determiners and modifiers belong to the filling, never to the frame: sentences that differ only in an adjective are fillings of one frame.
- `depth` is embedding depth: how many relative clauses are nested on the deepest path (0 = a single clause). It is not the height of the derivation tree.
- A `cell` `(subject degree, object degree)` groups the transitive frames by how many RCs are nested at each matrix argument. A grammar name such as `00_11_22` lists cells.
- A `frame_id` (`F001`, ...) is stable and shared by every dataset built on the same grammar.

## API
- We treat `scfg.py` as the engine which maps a synchronous CFG (i.e. roughly a set of production rules and terminal symbols) to the set of all possible `frames` of a maximum depth.
- Input
    - Input 1: We give `scfg.py` a folder with the grammar name (e.g. "grammar_00_11_22_depth2", which stands for constructions of shape 00, 11, 22 with a maximum recursive depth of 2) which contains a file called `cfg.py` containing the production rules and terminal symbols
    - Input 2:
- Output
    - Output 1: `scfg.py` writes a csv (e.g. "grammar_00_11_22_depth2-frames.csv") to the folder `src/grammar/out/frames` which contains the frame ids, metadata, and frames to be filled in

      | Column | Meaning |
      |---|---|
      | `frame_id` | `F001` ... (stable, shared across datasets of this grammar) |
      | `clause_path`, `english`, `zapanese` | the clause tree as text; a bare example pair |
      | `spine`, `constructions`, `root_vclass` | structure labels: the RC configuration, the constructions it contains, the matrix verb class |
      | `depth`, `n_clauses`, `n_rc_sgap`, `n_rc_ogap` | embedding depth and clause counts |
      | `n_tokens`, `longest_pair` | bare length; longest possible filled pair |
      | `same_zapanese_as` | gap twins: frames whose bare Zapanese is identical |
      | `cell`, `split`, `training_set`, `buckets` | which cell; whether trained or held out and in which bucket (added when a training set is built on the frames) |

    - Output 2: `scfg.py` writes a csv (e.g. "grammar_00_11_22_depth2-filled.csv") to the folder `src/grammar/out/frames` which contains lexicalizations of the frames

      | Column | Meaning |
      |---|---|
      | `frame_id` | the frame this sentence fills |
      | `source`, `target` | English; Zapanese (a permutation of `source`) |
      | `length` | token count |
      | `frame_split`, `subset` | the frame's split; the file the row belongs to (added when a training set is built) |

Note: We treat the `scfg.py` implementation as a "microservice" or API (that is, we do not look at the implementation and care mostly about its behavior and thus the code that is written in `scfg.py` we do not review closely)
