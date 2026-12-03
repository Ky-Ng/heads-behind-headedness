# Sweep of Sec 3.2: exact match after the last training step

50 runs, last step 75000. Teacher-forced exact match in percent, mean over the position
offsets 0, 50 and 99; `training frames` is the `dev` set, every held-out split is scored on its `_report` half.
Written by `src/training/run_results.py` from `final_step_metrics.csv`.

## Mean over seeds, per training mixture and architecture

| Training mixture | Architecture | Seeds | training frames | (0,0) | (0,1) | (0,2) | (1,0) | (1,1) | (1,2) | (2,0) | (2,1) | (2,2) | intransitive (1) | depth 3, subject | depth 3, object | depth 3, both |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| {(0,0), (2,2)} | gpt2-4l2h256d | 5 | 100.0 | trained | 0.1 | 0.0 | 0.7 | 0.0 | 0.0 | 37.4 | 0.0 | trained | 11.3 | 0.0 | 0.0 | 0.0 |
| {(0,0), (2,2)} | gpt2-4l4h256d | 5 | 100.0 | trained | 1.7 | 0.0 | 0.1 | 0.0 | 0.0 | 25.7 | 0.6 | trained | 13.2 | 0.0 | 0.0 | 0.0 |
| {(0,0), (1,1), (2,2)} | gpt2-4l2h256d | 5 | 100.0 | trained | 22.7 | 0.0 | 86.0 | trained | 0.6 | 27.6 | 5.7 | trained | 98.7 | 0.0 | 0.0 | 0.0 |
| {(0,0), (1,1), (2,2)} | gpt2-4l4h256d | 5 | 100.0 | trained | 12.6 | 0.0 | 76.8 | trained | 0.0 | 15.0 | 0.9 | trained | 100.0 | 0.0 | 0.0 | 0.0 |
| {(0,0), (0,2), (1,2), (2,2)} | gpt2-4l2h256d | 5 | 100.0 | trained | 10.2 | trained | 90.2 | 1.8 | trained | 47.7 | 2.2 | trained | 98.3 | 0.0 | 0.0 | 0.0 |
| {(0,0), (0,2), (1,2), (2,2)} | gpt2-4l4h256d | 5 | 100.0 | trained | 5.2 | trained | 78.3 | 0.2 | trained | 42.4 | 0.2 | trained | 99.4 | 0.0 | 0.0 | 0.0 |
| {(0,0), (0,2), (1,2), (2,1), (2,2)} | gpt2-4l2h256d | 5 | 100.0 | trained | 71.3 | trained | 89.2 | 88.2 | trained | 81.6 | trained | trained | 90.8 | 0.0 | 0.1 | 0.0 |
| {(0,0), (0,2), (1,2), (2,1), (2,2)} | gpt2-4l4h256d | 5 | 100.0 | trained | 85.3 | trained | 96.6 | 100.0 | trained | 86.8 | trained | trained | 97.0 | 0.0 | 0.0 | 0.0 |
| {(0,0), (0,2), (1,2), (2,0), (2,1), (2,2)} | gpt2-4l2h256d | 5 | 100.0 | trained | 83.7 | trained | 100.0 | 95.3 | trained | trained | trained | trained | 99.8 | 0.0 | 0.0 | 0.0 |
| {(0,0), (0,2), (1,2), (2,0), (2,1), (2,2)} | gpt2-4l4h256d | 5 | 100.0 | trained | 76.7 | trained | 99.6 | 100.0 | trained | trained | trained | trained | 96.6 | 0.0 | 0.0 | 0.0 |

## Every run of the paper's mixture, 00_02_12_21_22

Held-out mean and minimum are over the held-out constructions (0,1), (1,0), (1,1) and (2,0).

| Architecture | Seed | training frames | (1,1) | (0,1) | (1,0) | (2,0) | intransitive (1) | depth 3, subject | depth 3, object | depth 3, both | Held-out mean | Held-out minimum |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gpt2-4l2h256d | 42 | 100.00 | 99.97 | 95.74 | 99.97 | 95.48 | 100.00 | 0.00 | 0.22 | 0.00 | 97.79 | 95.48 |
| gpt2-4l2h256d | 43 | 100.00 | 99.80 | 53.06 | 86.13 | 67.50 | 92.58 | 0.00 | 0.08 | 0.00 | 76.62 | 53.06 |
| gpt2-4l2h256d | 44 | 100.00 | 99.93 | 85.50 | 99.30 | 99.60 | 100.00 | 0.00 | 0.00 | 0.00 | 96.08 | 85.50 |
| gpt2-4l2h256d | 45 | 100.00 | 41.10 | 29.51 | 63.87 | 93.55 | 61.84 | 0.00 | 0.00 | 0.00 | 57.01 | 29.51 |
| gpt2-4l2h256d | 46 | 100.00 | 100.00 | 92.78 | 96.64 | 51.76 | 99.60 | 0.00 | 0.00 | 0.00 | 85.30 | 51.76 |
| gpt2-4l4h256d | 42 | 100.00 | 100.00 | 60.78 | 99.97 | 99.83 | 100.00 | 0.00 | 0.00 | 0.00 | 90.14 | 60.78 |
| gpt2-4l4h256d | 43 | 100.00 | 100.00 | 86.33 | 97.17 | 72.92 | 99.93 | 0.00 | 0.00 | 0.00 | 89.11 | 72.92 |
| gpt2-4l4h256d | 44 | 100.00 | 100.00 | 100.00 | 94.34 | 86.29 | 100.00 | 0.00 | 0.00 | 0.00 | 95.16 | 86.29 |
| gpt2-4l4h256d | 45 | 100.00 | 100.00 | 100.00 | 100.00 | 81.64 | 98.60 | 0.00 | 0.00 | 0.00 | 95.41 | 81.64 |
| gpt2-4l4h256d | 46 | 100.00 | 100.00 | 79.17 | 91.55 | 93.11 | 86.66 | 0.00 | 0.00 | 0.00 | 90.96 | 79.17 |

## Mean over the held-out constructions, per seed

Mean over the transitive constructions the mixture holds out, each weighted equally.

| Training mixture | Architecture | Seed 42 | Seed 43 | Seed 44 | Seed 45 | Seed 46 | Best seed |
|---|---|---|---|---|---|---|---|
| {(0,0), (2,2)} | gpt2-4l2h256d | 9.44 | 0.94 | 6.64 | 4.22 | 6.02 | 42 |
| {(0,0), (2,2)} | gpt2-4l4h256d | 6.93 | 7.94 | 2.20 | 1.99 | 1.03 | 43 |
| {(0,0), (1,1), (2,2)} | gpt2-4l2h256d | 18.32 | 29.37 | 22.19 | 22.60 | 26.37 | 43 |
| {(0,0), (1,1), (2,2)} | gpt2-4l4h256d | 20.67 | 24.54 | 7.58 | 15.69 | 19.33 | 43 |
| {(0,0), (0,2), (1,2), (2,2)} | gpt2-4l2h256d | 37.10 | 42.13 | 27.66 | 20.80 | 24.49 | 43 |
| {(0,0), (0,2), (1,2), (2,2)} | gpt2-4l4h256d | 36.44 | 22.00 | 30.56 | 24.02 | 13.23 | 42 |
| {(0,0), (0,2), (1,2), (2,1), (2,2)} | gpt2-4l2h256d | 97.79 | 76.62 | 96.08 | 57.01 | 85.30 | 42 |
| {(0,0), (0,2), (1,2), (2,1), (2,2)} | gpt2-4l4h256d | 90.14 | 89.11 | 95.16 | 95.41 | 90.96 | 45 |
| {(0,0), (0,2), (1,2), (2,0), (2,1), (2,2)} | gpt2-4l2h256d | 97.60 | 99.88 | 98.62 | 73.20 | 95.70 | 43 |
| {(0,0), (0,2), (1,2), (2,0), (2,1), (2,2)} | gpt2-4l4h256d | 95.09 | 75.40 | 98.64 | 99.57 | 91.83 | 45 |

Seed with the highest held-out mean for the paper's mixture and architecture (gpt2-4l2h256d): 42.
