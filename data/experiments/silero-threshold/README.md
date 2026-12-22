# Silero speech threshold

**Date:** 2026-12-15 · **Code:** `experiments/silero_threshold.py` (commit `ff334eb`, uni-box) · **Results:** `der.csv`

## Setup

The pinned saved model (plda, 1.5 s). Silero's speech-on probability swept 0.2–0.7, speech-off 0.15 below it (default 0.5 / 0.35). Clustering retuned on clean dev per threshold; scored on eval, clean and with ESC-50 noise at 15 dB (audio_quality's test pool and seed).

## Results (eval, delayed mode; online and spectral move the same way)

| speech-on | clean DER | missed | false alarm | noise-15 DER | missed | false alarm |
|---|---:|---:|---:|---:|---:|---:|
| 0.2 | 0.274 | 0.154 | 0.046 | 0.411 | 0.136 | 0.137 |
| 0.3 | 0.252 | 0.168 | 0.038 | 0.366 | 0.166 | 0.063 |
| 0.4 | 0.254 | 0.174 | 0.034 | 0.352 | 0.177 | 0.043 |
| **0.5** | 0.255 | 0.177 | 0.032 | 0.341 | 0.186 | 0.034 |
| 0.6 | 0.257 | 0.182 | 0.030 | 0.340 | 0.192 | 0.028 |
| 0.7 | 0.259 | 0.185 | 0.028 | 0.341 | 0.200 | 0.024 |

## Findings

- The threshold is not the lever on missed speech: going from 0.5 to 0.2 recovers only 2–3 points of the ~18 % missed, while false alarm in noise quadruples (0.034 → 0.137) and confusion rises. The missed share is mostly near-silence at the edges of the utterances that the truth counts as speech and Silero does not (`data/experiments/vad-reference`).
- On clean audio DER is flat from 0.3 to 0.7; in noise, 0.5–0.7 are best. The default 0.5 / 0.35 stays.
