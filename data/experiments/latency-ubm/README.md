# Latency with the UBM + LDA demo model

**Date:** 2026-12-15 · **Code:** `experiments/latency.py --run-dir data/runs/ubm --results-dir data/experiments/latency-ubm` (uni-box) · **Results:** `der.csv`

Setup as in `../latency`, but with the demo model after the team moved PLDA to the backup slides: UBM + LDA, 1.5 s window, cosine similarity (`scripts/train.py --method ubm --window-s 1.5 --enrolment`).

| mode | wait | DER | confusion |
|---|---|---:|---:|
| online | 0 | 0.358 | 0.148 |
| delayed | 0 s | 0.336 | 0.126 |
| delayed | 0.5 s | 0.299 | 0.090 |
| delayed | 1 s | 0.293 | 0.084 |
| delayed | 2 s (demo) | 0.306 | 0.097 |
| delayed | 5 s | 0.306 | 0.098 |
| spectral | session | 0.222 | 0.014 |

Waiting 1 s removes a third of the confusion (0.126 → 0.084); longer waits give nothing more. Same shape as with PLDA, at a higher level (PLDA: 0.084 online, 0.046 delayed).
