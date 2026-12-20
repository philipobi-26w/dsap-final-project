# Audio quality under Silero, UBM + LDA

**Date:** 2026-12-15 · **Code:** `experiments/audio_quality.py` (uni-box) · **Results:** `der.csv`, `eer.csv`

UBM + LDA at a 1.5 s window (cosine similarity, Silero VAD). Two models: pretrained on the 8,400 clean background files, or on those plus one degraded copy each (16,800; random room, ESC-50 folds 1–3, babble or coloured noise, laptop-microphone chain). The conversations are scored clean and through five fixed degradations (other rooms, ESC-50 folds 4–5), with thresholds tuned on clean dev (as deployed) and, for comparison, on the pooled dev conditions.

Eval DER, delayed mode, thresholds tuned on clean dev:

| condition | clean pretraining | augmented |
|---|---:|---:|
| clean | 0.306 | 0.281 |
| noise 15 dB | 0.381 | 0.351 |
| noise 5 dB | 0.501 | 0.530 |
| reverb | 0.439 | 0.372 |
| laptop | 0.480 | 0.388 |
| all | 0.598 | 0.505 |

Augmented pretraining helps UBM + LDA in every condition except strong noise (5 dB), clearly so on the laptop chain and in reverb, and even on clean audio. (With PLDA it gave no gain on clean audio; that run is in git history, `data/experiments/audio-quality-silero` at `4a71488`.)
