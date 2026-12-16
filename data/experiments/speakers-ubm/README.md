# Speakers per conversation (2–5), pinned UBM model

**Date:** 2026-12-16 · **Code:** `scripts/evaluate.py` (no new code), run in uni-box · **Results:** `<N>/model-eval.csv`, `<N>/model-delayed-eval.csv`

## Setup

Same as the plda experiment in `../speakers/`, but with the saved UBM + LDA model (`data/runs/ubm`: ubm, 1.5 s, Silero VAD, thresholds tuned on 3-speaker dev conversations), scored on 10 eval conversations with N = 2, 3, 4, 5 speakers each. Nothing is retuned. In this run `model.joblib` and `model-delayed.joblib` are byte-identical (same md5), so the four runs used `model.joblib` only and `model-delayed-eval.csv` is a copy of `model-eval.csv` (the delayed row is the same either way).

```bash
$PY scripts/evaluate.py --model data/runs/ubm/model.joblib --speakers-per-conversation N --output-dir data/experiments/speakers-ubm/N
```

## Results (eval)

| N | DER online / delayed / spectral | confusion online / delayed / spectral | speaker-count error online / delayed / spectral |
|---|---|---|---|
| 2 | 0.374 / 0.275 / 0.261 | 0.157 / 0.059 / 0.045 | 0.4 / 0.3 / 0.1 |
| 3 | 0.358 / 0.306 / 0.222 | 0.148 / 0.097 / 0.014 | 0.5 / 0.5 / 0.0 |
| 4 | 0.372 / 0.305 / 0.330 | 0.156 / 0.091 / 0.116 | 0.5 / 0.3 / 0.8 |
| 5 | 0.408 / 0.314 / 0.323 | 0.197 / 0.106 / 0.115 | 1.2 / 0.8 / 1.0 |

Missed speech (~0.18–0.19) and false alarm (~0.03) are the same for every N (Silero).

## Findings

- N = 3 reproduces `data/runs/ubm/model-eval.csv` exactly (confusion online 0.148, delayed 0.097, spectral 0.014).
- Online confusion is flat from 2 to 4 speakers (~0.15) and rises at N = 5 (0.20, speaker count off by 1.2). The delayed mode stays at 0.06–0.11 throughout.
- Spectral breaks down at N ≥ 4 (confusion 0.12, speaker count off by 0.8–1.0). There it is worse than the delayed mode. The plda spectral run stays at ≤ 0.05 at N = 4–5, so the UBM's affinities give a less reliable eigengap with more speakers.
- Against plda (`../speakers/`): online, ubm has about twice plda's confusion at N ≤ 3 (0.15 vs 0.08), and the gap shrinks at N = 4–5 (0.16 vs 0.14, 0.20 vs 0.16). Delayed, ubm is worse at N ≤ 3 (0.06–0.10 vs 0.05) but slightly better at N = 4–5 (0.09 vs 0.11, 0.11 vs 0.13). With 10 conversations per N, differences of ~0.02 are noise. Spectral, plda is clearly better at N ≠ 3.
