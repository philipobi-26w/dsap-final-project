# AMI real-meetings evaluation (VCTK-trained and VCTK-tuned)

One consistent comparison of **synthetic VCTK ("best case")** vs **AMI ("real meetings")** across all four embedding methods (`stats`, `lda`, `ubm`, `plda`) and all three clustering modes (`online`, `delayed`, `spectral`), with **no AMI training or tuning**.

## Setup

- **Models & tuning:** All embedders (`stats`, `lda`, `ubm`, `plda`) are trained on the 84 VCTK background speakers, and all clustering thresholds / confirmation steps / spectral percentiles are tuned on the 10 VCTK dev conversations only (`data/runs/{stats,lda,ubm,default-plda}/model.joblib`).
- **Window & step:** 1.5 s embedding window, 0.25 s step, 2.0 s delay in delayed mode, Silero VAD.
- **VCTK eval ("best case"):** 10 synthetic 3-speaker conversations (12 unseen VCTK eval speakers, `data/runs/default/eval.csv`, 1.5 s rows).
- **AMI eval ("real meetings"):** 16 AMI test meetings × 10-minute excerpts starting at minute 5, evaluated on both the individual headset mix (`ihm`) and the single distant table microphone (`sdm`). Mean true speakers per excerpt: 3.94 (15 meetings with 4 speakers, 1 with 3). Overlap frames are excluded from scoring (the streaming pipeline outputs one speaker per frame).
- **Script:** `experiments/ami_eval.py` (`eval.csv` pooled per channel × method × mode; `eval-excerpts.csv` per excerpt).

## Results

### Speaker confusion (%) — VCTK vs AMI

| Method | Mode | VCTK (best case) | AMI headset (`ihm`) | AMI distant (`sdm`) |
|---|---|---:|---:|---:|
| stats | online | 23.1 | 32.0 | 37.2 |
| stats | delayed | 18.7 | 31.4 | 37.2 |
| stats | spectral | 10.1 | 29.0 | 36.3 |
| lda | online | 17.1 | 31.0 | 35.8 |
| lda | delayed | 14.1 | 30.4 | 35.8 |
| lda | spectral | 5.7 | 35.2 | 37.2 |
| ubm | online | 14.8 | 34.5 | 34.2 |
| ubm | delayed | 9.7 | 25.4 | 36.6 |
| ubm | spectral | 1.4 | 28.4 | 37.6 |
| plda | online | 8.4 | 21.9 | 29.4 |
| plda | delayed | 4.6 | **21.2** | **29.4** |
| plda | spectral | 1.3 | 24.9 | 33.5 |

*Context — one-speaker baseline:* labelling all non-overlap speech as one speaker gives **48.5 %** confusion on AMI eval (both channels). With Silero VAD missing 17.3 % (`ihm`) / 23.3 % (`sdm`) of speech, a system that collapses an excerpt to 1 speaker scores ~37.2 % confusion on `sdm` (since missed speech is counted under missed rather than confusion: `(1 − 0.233) × 48.5 % = 37.2 %`).

### Full AMI metrics (pooled over 16 excerpts)

VAD error is identical across methods:
- **Headset (`ihm`):** missed **17.3 %**, false alarm **1.4 %**.
- **Distant (`sdm`):** missed **23.3 %**, false alarm **1.1 %**.

| Channel | Method | Mode | DER (%) | Confusion (%) | Pred. spk | Count err. |
|---|---|---|---:|---:|---:|---:|
| ihm | stats | online | 50.8 | 32.0 | 2.06 | 1.88 |
| ihm | stats | delayed | 50.1 | 31.4 | 2.00 | 1.94 |
| ihm | stats | spectral | 47.7 | 29.0 | 1.50 | 2.44 |
| ihm | lda | online | 49.7 | 31.0 | 2.38 | 1.81 |
| ihm | lda | delayed | 49.1 | 30.4 | 2.38 | 1.81 |
| ihm | lda | spectral | 53.9 | 35.2 | 1.19 | 2.75 |
| ihm | ubm | online | 53.2 | 34.5 | 1.38 | 2.56 |
| ihm | ubm | delayed | 44.1 | 25.4 | 2.13 | 1.81 |
| ihm | ubm | spectral | 47.1 | 28.4 | 1.56 | 2.38 |
| ihm | plda | online | 40.6 | 21.9 | 2.63 | 1.31 |
| ihm | plda | delayed | **40.0** | **21.2** | **2.63** | **1.31** |
| ihm | plda | spectral | 43.6 | 24.9 | 1.75 | 2.19 |
| sdm | stats | online | 61.6 | 37.2 | 1.00 | 2.94 |
| sdm | stats | delayed | 61.6 | 37.2 | 1.00 | 2.94 |
| sdm | stats | spectral | 60.6 | 36.3 | 1.06 | 2.88 |
| sdm | lda | online | 60.2 | 35.8 | 1.13 | 2.81 |
| sdm | lda | delayed | 60.2 | 35.8 | 1.13 | 2.81 |
| sdm | lda | spectral | 61.6 | 37.2 | 1.00 | 2.94 |
| sdm | ubm | online | 58.6 | 34.2 | 1.75 | 2.19 |
| sdm | ubm | delayed | 60.9 | 36.6 | 1.31 | 2.63 |
| sdm | ubm | spectral | 62.0 | 37.6 | 1.06 | 2.88 |
| sdm | plda | online | 53.8 | 29.4 | 2.25 | 1.69 |
| sdm | plda | delayed | **53.7** | **29.4** | **2.25** | **1.69** |
| sdm | plda | spectral | 57.8 | 33.5 | 1.31 | 2.63 |

## Findings

1. **Pretraining still helps on real headset meetings, and PLDA is the only model that survives the distant mic.**
   - On `ihm` (delayed), confusion drops monotonically with each stage: `stats` 31.4 % → `lda` 30.4 % → `ubm` 25.4 % → `plda` **21.2 %** (well below the 48.5 % one-speaker baseline).
   - On `sdm`, the shared room/reverberation pushes cosine similarities above the VCTK-tuned thresholds, so `stats` (1.00 spk, 37.2 %), `lda` (1.13 spk, 35.8 %), and `ubm` delayed (1.31 spk, 36.6 %) largely collapse to a single speaker. Only `plda` continues to separate speakers (2.25 spk, **29.4 %** confusion).
2. **Delayed mode beats spectral on real meetings.**
   - On synthetic VCTK, spectral clustering is best across all methods (1.3–10.1 % confusion). On AMI, spectral clustering's eigengap severely undercounts speakers (1.00–1.75 predicted vs 3.94 true), making **delayed mode** the strongest mode for `lda`, `ubm` (`ihm`), and `plda` (both channels).
3. **Best case → real meetings gap.**
   - For `ubm` delayed (main-slides model): confusion rises from **9.7 %** (VCTK) → **25.4 %** (AMI headset) → **36.6 %** (AMI distant).
   - For `plda` delayed (demo model): **4.6 %** (VCTK) → **21.2 %** (AMI headset) → **29.4 %** (AMI distant) — a 4.2 pp gain over `ubm` on headset and 7.2 pp on distant mic.
   - Across both channels, the dominant error on AMI is undercounting speakers under VCTK-tuned thresholds (1.0–2.6 predicted vs 3.94 true) rather than over-splitting.
