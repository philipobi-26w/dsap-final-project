# Number of MFCCs and delta blocks, under the Silero VAD

**Date:** 2026-12-14/15 · **Code:** `experiments/feature_count.py` (commit `541b078`, run in uni-box) · **Results:** `eer.csv`, `der.csv`

Same setup as `../feature-count-v2` (13/20/30/40 MFCCs × 0/1/2 delta blocks sliced from one 40-MFCC extraction, models refitted on the background speakers, EER of single-speaker windows, dev-tuned DER on eval conversations, trimmed truth), but with the default Silero speech VAD instead of the energy VAD. The first run was OOM-killed at 40 + ΔΔ; leaked loky workers were killed and the run resumed (rows per setting are appended, so nothing was redone).

## Results

Eval EER, 3 s windows:

| MFCCs | blocks | plda | ubm | lda |
|---|---|---:|---:|---:|
| 13 | – / Δ / ΔΔ | 0.056 / 0.049 / **0.041** | 0.060 / 0.072 / 0.069 | 0.119 / 0.128 / 0.131 |
| 20 | – / Δ / ΔΔ | 0.050 / 0.048 / 0.042 | 0.059 / 0.065 / 0.060 | 0.106 / 0.116 / 0.121 |
| 30 | – / Δ / ΔΔ | 0.108 / 0.108 / 0.104 | 0.114 / 0.146 / 0.142 | 0.115 / 0.126 / 0.133 |
| 40 | – / Δ / ΔΔ | 0.132 / 0.152 / 0.158 | 0.122 / 0.170 / 0.176 | 0.121 / 0.145 / 0.148 |

Eval DER, plda 1.5 s delayed: 0.22–0.30 at 13/20 MFCCs, 0.32–0.35 at 30/40.

## Findings

- Same picture as v2: 13 ≈ 20 MFCCs; 30/40 MFCCs make ubm and plda 2–3× worse (the background-fitted models degrade with dimension), while lda stays flat.
- Deltas help only plda (3 s: 0.056 → 0.041 with ΔΔ). The default (13 + ΔΔ) stays.
