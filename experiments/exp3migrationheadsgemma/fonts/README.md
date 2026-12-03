# Fonts

`NotoSansJP-Regular.ttf` and `NotoSansKR-Regular.ttf` supply the Japanese and Korean glyphs of the column labels of Figs 9, 10, 11 (`figures.use_cjk_fonts`).

Source project: Noto Sans CJK (Noto Sans JP and Noto Sans KR as distributed by Google Fonts), licensed under the SIL Open Font License, Version 1.1 (https://scripts.sil.org/OFL); copyright 2014-2021 Adobe, with Reserved Font Name 'Source'.

Both files are static weight-400 instances: the variable fonts `NotoSansJP[wght].ttf` and `NotoSansKR[wght].ttf` (version 2.004, default weight Thin) pinned to `wght = 400` with `fontTools.varLib.instancer.instantiateVariableFont(font, {"wght": 400})`. The files have no `fvar` table and their weight class is 400. Their internal name table was not changed by the pinning and still reads "Noto Sans JP Thin" / "Noto Sans KR Thin"; matplotlib finds them under the family names "Noto Sans JP" and "Noto Sans KR". The step that pinned the weight was done by hand and has no script.

The figures of the paper were drawn with exactly these two files; with them and `matplotlib` 3.11.2, `run_figures.py` writes the PNGs of the original run byte for byte and PDFs with the same content as the paper's.
