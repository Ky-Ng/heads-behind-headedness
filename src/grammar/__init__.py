"""The toy grammar and its data: head-initial English, head-final Zapanese (paper Sec 3.1 and 3.2, Tables 1, 3, 4, App. A).

Modules, in the order a sentence is made:

    structure.py      clause trees: the structure of one sentence
    rules.py          Table 4 (and Table 1): the synchronous rules
    lexicon.py        Table 3: the words and the sampling probabilities
    lexicalise.py     drawing words, number and optional modifiers for a tree
    linearise.py      the head-initial and head-final word order of a tree (executes rules.py)
    constructions.py  constructions (s, o), training mixtures, the train / held-out split rule
    frame_ids.py      the 506 frames with their frozen ids
    frames.py         the frame table
    vocab.py          token ids and the sequence template <bos> head-initial <sep> head-final
    unused_words.py   53 vocabulary items that never occur in the data
    datasets.py       the training stream, the frozen evaluation sets, position offsets, CSV files
    run_generate.py   command line: write the CSV files

See README.md in this folder.
"""
