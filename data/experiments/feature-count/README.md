# Number of MFCCs and delta blocks

**Date:** 2026-12-13 · **Code:** commit `b558bb4` (run on the MacBook Pro) · **Script:** `experiments/feature_count.py` (run from the project root) · **Results:** `eer.csv`, `der.csv`

## Question

The frame features are 20 MFCCs (from 40 mel bands) + Δ + ΔΔ + pitch, its delta and the voicing probability: 63 per frame. Would fewer or more MFCCs, or fewer delta blocks, work better? MathWorks' example uses 13 MFCCs without deltas.

## Setup

- Split, background files (100 per speaker), conversations (10 dev + 10 eval, 3 speakers each) and tuning grid as in the default run.
- **Grid:** 13 / 20 / 30 / 40 MFCCs × no deltas / + Δ / + Δ + ΔΔ, always from 40 mel bands, always with the 3 pitch columns: 16 to 123 dims per frame.
- **One extraction:** `librosa.feature.mfcc` keeps the first `n_mfcc` rows of one DCT, and deltas are per coefficient. So the features were extracted once with 40 MFCCs + Δ + ΔΔ and every setting is a column slice of them. The script checks this on 5 files against a direct extraction with 13 MFCCs + Δ.
- **Per setting:** UBM, scaler, LDA and PLDA are refitted.
  - **EER:** of single-speaker windows from 20 files per dev/eval speaker, with no same-file pairs (as in background-size), for lda / ubm / plda at 1.5 and 3 s.
  - **DER:** of the dev-tuned online / delayed / spectral modes on eval, for ubm and plda at 1.5 and 3 s.
- **Sanity check:** the (20, ΔΔ) row reproduces the default run (eval DER plda 3 s delayed 0.107, ubm 1.5 s online 0.280, plda 1.5 s spectral 0.106).

## Results

EER on eval windows (dev in `eer.csv`, same pattern):

| MFCCs | deltas | dims | lda 1.5 | lda 3 | ubm 1.5 | ubm 3 | plda 1.5 | plda 3 |
|---|---|---|---|---|---|---|---|---|
| 13 | – | 16 | 0.166 | 0.119 | 0.107 | 0.060 | 0.097 | 0.054 |
| 13 | Δ | 29 | 0.182 | 0.128 | 0.117 | 0.074 | 0.087 | 0.048 |
| 13 | Δ ΔΔ | 42 | 0.187 | 0.131 | 0.113 | 0.070 | **0.075** | **0.040** |
| 20 | – | 23 | 0.157 | 0.107 | 0.108 | 0.056 | 0.094 | 0.048 |
| 20 | Δ | 43 | 0.171 | 0.116 | 0.113 | 0.062 | 0.084 | 0.046 |
| 20 | Δ ΔΔ (default) | 63 | 0.172 | 0.121 | 0.104 | 0.056 | 0.081 | 0.042 |
| 30 | – | 33 | 0.163 | 0.115 | 0.174 | 0.105 | 0.166 | 0.097 |
| 30 | Δ ΔΔ | 93 | 0.180 | 0.133 | 0.207 | 0.137 | 0.173 | 0.105 |
| 40 | – | 43 | 0.173 | 0.121 | 0.186 | 0.123 | 0.208 | 0.131 |
| 40 | Δ ΔΔ | 123 | 0.191 | 0.148 | 0.246 | 0.176 | 0.212 | 0.151 |

Eval DER of the two saved settings (dev in brackets):

| MFCCs | deltas | ubm 1.5 s online | plda 3 s delayed | plda 3 s spectral |
|---|---|---|---|---|
| 13 | – | 0.325 (0.236) | 0.136 (0.069) | 0.067 (0.083) |
| 13 | Δ ΔΔ | 0.241 (0.225) | 0.154 (0.079) | 0.088 (0.070) |
| 20 | – | 0.287 (0.252) | 0.132 (0.084) | 0.120 (0.072) |
| 20 | Δ ΔΔ (default) | 0.280 (0.226) | 0.107 (0.081) | 0.069 (0.072) |
| 30 | Δ ΔΔ | 0.341 (0.271) | 0.177 (0.125) | 0.242 (0.141) |
| 40 | Δ ΔΔ | 0.425 (0.294) | 0.244 (0.156) | 0.241 (0.244) |

## Findings

- **13 and 20 MFCCs are equally good.** Their EERs differ by ≤ 0.01 and their DERs within the noise of 10 conversations (~0.03).
- **More than 20 MFCCs clearly hurts the UBM-based embeddings.** With 30 or 40, the ubm and plda EERs roughly double (plda 1.5 s 0.081 → 0.173 / 0.212), and the DER rises in every mode. The lda (mean and std) embedding hardly changes. With 40 mel bands, the top cepstra describe fine ripples of the mel spectrum (harmonics, noise), which change from frame to frame rather than from speaker to speaker. The 64 diagonal UBM components and their MAP-adapted means spend capacity on these noisy dimensions, and the supervector grows from 4,032 to 7,872 dims while the number of background windows stays the same.
- **Deltas help PLDA a little and nothing else.** PLDA at 1.5 s goes 0.097 → 0.087 → 0.075 with 13 MFCCs and 0.094 → 0.084 → 0.081 with 20, about −0.01 per block. UBM-cosine doesn't change, and lda gets slightly worse (the window mean of a delta is ≈ 0, so it adds dimensions without information). Deltas also cancel a fixed channel, which this clean test can't show.
- **Decision:** keep 20 MFCCs + Δ + ΔΔ. 13 + Δ + ΔΔ is as good (2,688 instead of 4,032 supervector dims) and could be used if speed ever matters. Never go above 20 with 40 mel bands.

## Notes

- 13 MFCCs without deltas (MathWorks' features) are close to the default on DER (dev within 0.01, eval 0.03–0.05 worse in online and delayed): the closed-set port's features were not its weak part.
- speechbrain's PLDA fit printed the known `slogdet` overflow warnings, as in background-size.

## Reproduce

From the project root (in the MacBook clone; the loky backend needs an unsandboxed shell):

```bash
PYTHONPATH=src .venv/bin/python experiments/feature_count.py
```
