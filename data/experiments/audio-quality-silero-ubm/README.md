# Audio quality under Silero, UBM + LDA

**Date:** 2026-12-15 · **Code:** `experiments/audio_quality.py --methods ubm --windows 1.5 --results-dir data/experiments/audio-quality-silero-ubm` (uni-box) · **Results:** `der.csv`, `eer.csv`

Setup as in `../audio-quality-silero` (Silero VAD; clean vs augmented pretraining; ESC-50 folds 4–5 test noise, rooms, laptop chain), for the UBM + LDA demo setting (1.5 s, cosine) after the team moved PLDA to the backup slides.

Eval DER, delayed mode, thresholds tuned on clean dev:

| condition | clean pretraining | augmented |
|---|---:|---:|
| clean | 0.306 | 0.281 |
| noise 15 dB | 0.381 | 0.351 |
| noise 5 dB | 0.501 | 0.530 |
| reverb | 0.439 | 0.372 |
| laptop | 0.480 | 0.388 |
| all | 0.598 | 0.505 |

Augmented pretraining helps UBM + LDA in every condition except strong noise (5 dB), clearly so on the laptop chain and in reverb, and even on clean audio. (With PLDA it gave no gain on clean audio.)
