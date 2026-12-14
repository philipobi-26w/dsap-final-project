# Number of MFCCs and delta blocks, rerun under the trimmed truth

**Date:** 2026-12-14 · **Code:** `integrate-split` (includes `da2fbee`) · **Script:** `experiments/feature_count.py` (default results dir is now this folder) · **Results:** `eer.csv`, `der.csv`

Rerun of `../feature-count` (2026-12-13, old full-file truth) after the truth was trimmed to exclude file-edge silence (`experiments/der_truth.py`, `../der-truth`). Same grid, split, files, tuning, and one 40-MFCC extraction sliced per setting; only the scoring truth changed. 72 EER rows, 288 DER rows.

## Results

EER is essentially unchanged from v1 (max difference ~0.005 per cell) — as expected, since single-speaker window pairs do not involve conversation truth:

| MFCCs | deltas | dims | lda 1.5 | lda 3 | ubm 1.5 | ubm 3 | plda 1.5 | plda 3 |
|---|---|---|---|---|---|---|---|---|
| 13 | – | 16 | 0.166 | 0.119 | 0.109 | 0.060 | 0.095 | 0.056 |
| 13 | Δ | 29 | 0.182 | 0.128 | 0.118 | 0.072 | 0.084 | 0.049 |
| 13 | Δ ΔΔ | 42 | 0.187 | 0.131 | 0.113 | 0.069 | **0.076** | **0.041** |
| 20 | – | 23 | 0.157 | 0.106 | 0.108 | 0.059 | 0.100 | 0.050 |
| 20 | Δ | 43 | 0.171 | 0.116 | 0.114 | 0.065 | 0.085 | 0.048 |
| 20 | Δ ΔΔ | 63 | 0.172 | 0.121 | 0.105 | 0.060 | 0.080 | 0.042 |
| 30 | – | 33 | 0.163 | 0.115 | 0.179 | 0.114 | 0.167 | 0.108 |
| 30 | Δ ΔΔ | 93 | 0.180 | 0.133 | 0.212 | 0.142 | 0.179 | 0.104 |
| 40 | – | 43 | 0.173 | 0.121 | 0.194 | 0.122 | 0.196 | 0.132 |
| 40 | Δ ΔΔ | 123 | 0.191 | 0.148 | 0.244 | 0.176 | 0.219 | 0.158 |

Eval DER of the canonical settings. Every setting has missed ≈ 0.004 and false alarm ≈ 0.484 — the energy-VAD file-edge artifact of `../der-truth`, identical across settings — so the differences below are confusion plus speaker-count only:

| MFCCs | deltas | ubm 1.5 s online | plda 3 s delayed | plda 3 s spectral |
|---|---|---|---|---|
| 13 | – | 0.648 | 0.585 | 0.510 |
| 13 | Δ ΔΔ | 0.612 | 0.571 | 0.530 |
| 20 | – | 0.635 | 0.562 | 0.508 |
| 20 | Δ ΔΔ | 0.648 | 0.547 | 0.508 |
| 30 | Δ ΔΔ | 0.712 | 0.634 | 0.646 |
| 40 | Δ ΔΔ | 0.828 | 0.678 | 0.761 |

Mean eval DER over all methods/windows/modes: 13 MFCCs 0.585–0.609, 20 MFCCs 0.591–0.604, 30 MFCCs 0.684–0.692, 40 MFCCs 0.719–0.763 (v1: 0.185–0.202, 0.190–0.223, 0.285–0.333, 0.300–0.345). The ~+0.40 shift is the constant false-alarm term; the ranking is preserved.

## Findings

- **v1 conclusions stand under the corrected truth.** 13 ≈ 20 MFCCs; 30/40 MFCCs clearly hurt ubm/plda (EER roughly doubles, confusion 0.08–0.09 at 13/20 vs 0.18–0.27 at 30/40); deltas help PLDA EER by ~0.01 per block and are neutral-to-mixed for DER; lda EER is flat across the grid.
- DER differences between 13 and 20 (and between delta orders at fixed MFCC count) are within the noise of 10 conversations; EER, with hundreds of window pairs, is the more reliable signal and slightly favours ΔΔ for PLDA.
- **Decision unchanged:** the pipeline default is already 13 MFCCs + Δ + ΔΔ (42 dims, 2,688-dim supervector instead of 4,032); 20 + Δ + ΔΔ would be equally defensible. Never above 20 with 40 mel bands.
- The absolute DERs here are not comparable to v1 or to the guide's tables: they carry the ~0.48 false-alarm artifact until the energy VAD is replaced (see `../vad`, where Silero cuts mean eval DER from 0.66 to 0.44). Confusion and EER are the comparable quantities.

## Reproduce

From the project root in the MacBook container:

```bash
PYTHONPATH=src /opt/venv/py/bin/python experiments/feature_count.py
```
