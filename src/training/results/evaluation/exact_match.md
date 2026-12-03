# Exact match of `artifacts/checkpoints/gpt2-4l2h256d-s42/step075000`

Teacher-forced exact match in percent on the frozen evaluation sets of the paper's training mixture, at the
position offsets 0, 50 and 99, and the mean over the offsets (paper Sec 3.2). Every held-out split is scored
on two halves of its sentences; the numbers reported for a model are those of the `_report` halves
(`src/training/README.md`, "Evaluation"). Written by `src/training/run_evaluate.py`.

| Evaluation set | Holds | Sentences | Offset 0 | Offset 50 | Offset 99 | Mean |
|---|---|---|---|---|---|---|
| `dev` | training frames | 2064 | 100.00 | 100.00 | 100.00 | 100.00 |
| `subj1_obj1_select` | (1,1) | 1008 | 100.00 | 100.00 | 100.00 | 100.00 |
| `subj1_obj1_report` | (1,1) | 1008 | 99.90 | 100.00 | 100.00 | 99.97 |
| `subj0_obj1_select` | (0,1) | 1002 | 92.32 | 96.61 | 96.31 | 95.08 |
| `subj0_obj1_report` | (0,1) | 1002 | 92.42 | 97.50 | 97.31 | 95.74 |
| `subj1_obj0_select` | (1,0) | 1002 | 100.00 | 100.00 | 100.00 | 100.00 |
| `subj1_obj0_report` | (1,0) | 1002 | 99.90 | 100.00 | 100.00 | 99.97 |
| `subj2_obj0_select` | (2,0) | 1002 | 97.70 | 96.31 | 92.81 | 95.61 |
| `subj2_obj0_report` | (2,0) | 1002 | 96.51 | 96.41 | 93.51 | 95.48 |
| `intransitive_subj1_select` | intransitive (1) | 1002 | 100.00 | 100.00 | 100.00 | 100.00 |
| `intransitive_subj1_report` | intransitive (1) | 1002 | 100.00 | 100.00 | 100.00 | 100.00 |
| `rc_rc_rc_matrix_subject_select` | depth 3, subject | 1320 | 0.00 | 0.00 | 0.00 | 0.00 |
| `rc_rc_rc_matrix_subject_report` | depth 3, subject | 1320 | 0.00 | 0.00 | 0.00 | 0.00 |
| `rc_rc_rc_matrix_object_select` | depth 3, object | 1200 | 0.00 | 0.25 | 0.00 | 0.08 |
| `rc_rc_rc_matrix_object_report` | depth 3, object | 1200 | 0.17 | 0.42 | 0.08 | 0.22 |
| `rc_rc_rc_matrix_both_select` | depth 3, both | 1440 | 0.00 | 0.00 | 0.00 | 0.00 |
| `rc_rc_rc_matrix_both_report` | depth 3, both | 1440 | 0.00 | 0.00 | 0.00 | 0.00 |
