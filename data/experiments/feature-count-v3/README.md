# Number of MFCCs and delta blocks, under the Silero VAD

**Date:** 2026-12-14/15 · **Code:** `experiments/feature_count.py` (commit `541b078`, run in uni-box) · **Results:** `eer.csv`, `der.csv`

13/20/30/40 MFCCs × 0/1/2 delta blocks, sliced from one 40-MFCC extraction. For each setting the models are refitted on the background speakers; reported are the EER of single-speaker windows and the dev-tuned DER on eval conversations. Two earlier versions with the energy VAD are in git history (`data/experiments/feature-count` and `feature-count-v2` at `4a71488`). The first run was OOM-killed at 40 + ΔΔ; leaked loky workers were killed and the run resumed (rows per setting are appended, so nothing was redone).

## Results

Eval EER, 3 s windows:

| MFCCs | blocks | plda | ubm | lda | stats |
|---|---|---:|---:|---:|---:|
| 13 | – / Δ / ΔΔ | 0.056 / 0.049 / **0.041** | 0.060 / 0.072 / 0.069 | 0.119 / 0.128 / 0.131 | 0.197 / 0.195 / 0.196 |
| 20 | – / Δ / ΔΔ | 0.050 / 0.048 / 0.042 | 0.059 / 0.065 / 0.060 | 0.106 / 0.116 / 0.121 | 0.199 / 0.197 / 0.198 |
| 30 | – / Δ / ΔΔ | 0.108 / 0.108 / 0.104 | 0.114 / 0.146 / 0.142 | 0.115 / 0.126 / 0.133 | 0.210 / 0.219 / 0.222 |
| 40 | – / Δ / ΔΔ | 0.132 / 0.152 / 0.158 | 0.122 / 0.170 / 0.176 | 0.121 / 0.145 / 0.148 | 0.218 / 0.227 / 0.232 |

stats at 1.5 s (– / Δ / ΔΔ): 13 MFCCs 0.252 / 0.254 / 0.253, 20: 0.244 / 0.243 / 0.241, 30: 0.261 / 0.269 / 0.273, 40: 0.269 / 0.276 / 0.278. The stats rows were added on 2026-12-16 (`--eer-methods stats`, no UBM or DER, same split and windows).

Eval DER, plda 1.5 s delayed: 0.22–0.30 at 13/20 MFCCs, 0.32–0.35 at 30/40.

## Findings

- As with the energy VAD: 13 ≈ 20 MFCCs; 30/40 MFCCs make ubm and plda 2–3× worse (the background-fitted models degrade with dimension), while lda stays flat.
- Deltas help only plda (3 s: 0.056 → 0.041 with ΔΔ). The default (13 + ΔΔ) stays.
- Plain statistics (no pretraining) are 0.20 at 3 s at best: deltas change nothing (±0.003), 30/40 MFCCs hurt (0.22–0.23), so the gains of plda/ubm over stats (0.20 → 0.04) come from the background-fitted models, not from the extra features.
