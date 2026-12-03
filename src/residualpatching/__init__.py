"""Activation patching (paper Sec 3.3) for the toy model and for Gemma-3-4b-it, and the head-output writes of Sec 5.

Modules, in the order of the paper:

    model.py            the trained toy model: checkpoint location, Hugging Face model, TransformerLens bridge
    counterfactuals.py  original / counterfactual sentence pairs of one frame with disjoint words
    sites.py            the residual-stream sites and the positions a patch is read at
    patch.py            residual-stream patching at every site and position (Sec 4.1, Fig 4)
    heads.py            patching single attention heads at the prediction position (Sec 4.2, Table 2, Fig 6)
    metrics.py          LogitDif and the summaries the text of Sec 4 relies on
    heatmap.py          the LogitDif heat maps of Figs 4 and 9-11
    hf_patch.py         residual-stream patching with plain forward hooks, for Gemma (Sec 6)
    headoutput.py       reading and overwriting one head's output; greedy decoding under the write (Sec 5)

See README.md in this folder.
"""
