# Latency: how much accuracy does waiting buy?

**Date:** 2026-12-15 · **Code:** `experiments/latency.py` (commit `ff334eb`, uni-box) · **Results:** `der.csv`

## Setup

The pinned saved model (plda, 1.5 s window, 0.25 s step, Silero VAD; final run `data/runs/silero`). Steps of the 10 dev and 10 eval conversations (3 speakers) are embedded once. The delayed mode labels each step `delay_s` later; its threshold, confirmation steps and merging are tuned on dev for every delay, then scored on eval. Online (no wait) and spectral (the whole session) are the model's own settings.

## Results (eval)

| mode | wait | DER | confusion | speaker-count error |
|---|---|---:|---:|---:|
| online | 0 | 0.294 | 0.084 | 0.1 |
| delayed | 0.5 s | 0.256 | 0.047 | 0.1 |
| delayed | 1 / 1.5 / 2 s | 0.255 | 0.046 | 0.1 |
| delayed | 3 / 5 s | 0.295 | 0.086 | 0.4 |
| spectral | whole session | 0.222 | 0.013 | 0.0 |

Missed (~0.18) and false alarm (~0.03) are the VAD's and the same everywhere.

## Findings

- Half a second of waiting removes almost half of the online confusion (0.084 → 0.047); more waiting up to 2 s adds nothing. The live demo's 2 s delay is on the plateau.
- At 3–5 s the delayed mode gets worse and overcounts speakers (0.4). Dev tuning kept the same threshold (−13); why longer delays hurt here was not investigated (the 2026-12-13 run on 3 s windows saw no gain, but no loss, from 5–10 s).
- The rest of the gap to spectral clustering (0.255 vs 0.222, confusion 0.046 vs 0.013) needs the whole session.
