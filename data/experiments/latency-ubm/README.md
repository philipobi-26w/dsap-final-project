# Latency with the UBM + LDA demo model

**Date:** 2026-12-15 · **Code:** `experiments/latency.py` (uni-box) · **Results:** `der.csv`

The saved UBM + LDA model (`data/runs/ubm`: 1.5 s window, cosine similarity, Silero VAD; `scripts/train.py --method ubm --window-s 1.5 --enrolment`). Steps of the 10 dev and 10 eval conversations (3 speakers) are embedded once. The delayed mode labels each step `delay_s` later; its threshold, confirmation steps and merging are tuned on dev for every delay, then scored on eval. Online (no wait) and spectral (the whole session) are the model's own settings.

| mode | wait | DER | confusion |
|---|---|---:|---:|
| online | 0 | 0.358 | 0.148 |
| delayed | 0 s | 0.336 | 0.126 |
| delayed | 0.5 s | 0.299 | 0.090 |
| delayed | 1 s | 0.293 | 0.084 |
| delayed | 2 s (demo) | 0.306 | 0.097 |
| delayed | 5 s | 0.306 | 0.098 |
| spectral | session | 0.222 | 0.014 |

Waiting 1 s removes a third of the confusion (0.126 → 0.084); longer waits give nothing more. Same shape as with PLDA, at a higher level (PLDA: 0.084 online, 0.046 delayed; that run is in git history, `data/experiments/latency` at `4a71488`).
