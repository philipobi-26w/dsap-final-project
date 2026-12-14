# Noise, reverberation, laptop microphone and augmented pretraining, under Silero

**Date:** 2026-12-15 · **Code:** `experiments/audio_quality.py` (commit `ff334eb`, uni-box; defaults: `--vad silero`, plda, 1.5 s) · **Results:** `der.csv`, `eer.csv`

Rerun of `../audio-quality` (same conditions, test rooms/noise/mics, seeds and augmentation recipe) with the deployed Silero VAD and the pinned setting (plda, 1.5 s window). Two models: pretrained on the 8,400 clean background files, or on those plus one degraded copy each (16,800). Thresholds tuned on clean dev (as deployed) and, for comparison, on the pooled dev conditions.

## Results

Eval DER, clean-dev tuning, clean / augmented model:

| condition | online | delayed | spectral |
|---|---|---|---|
| clean | 0.294 / 0.332 | 0.255 / **0.244** | 0.222 / 0.219 |
| noise-15 | 0.372 / 0.360 | 0.341 / 0.339 | 0.314 / 0.343 |
| noise-5 | 0.499 / 0.536 | 0.471 / 0.511 | 0.507 / 0.524 |
| reverb | 0.448 / **0.384** | 0.426 / **0.333** | 0.342 / 0.382 |
| laptop | 0.510 / **0.407** | 0.493 / **0.377** | 0.396 / **0.331** |
| all | 0.602 / **0.526** | 0.592 / **0.492** | 0.530 / 0.542 |

Missed speech is 0.18–0.19 in every condition and identical for both models (Silero); false alarm 0.03–0.04. Everything else is confusion. Within-conversation EER (eval, clean / augmented): clean 0.079 / 0.116, noise-15 0.177 / 0.178, noise-5 0.251 / 0.261, reverb 0.182 / 0.196, laptop 0.192 / 0.201, all 0.260 / 0.262.

## Findings

- **With Silero the VAD no longer hides the embedding:** missed speech barely moves between conditions (0.18 → 0.19), where the energy VAD lost 16–45 %. The DER rise on bad audio is now almost all confusion.
- **Augmentation helps against channel effects, a lot:** laptop mic delayed 0.493 → 0.377, reverb 0.426 → 0.333, all degradations 0.592 → 0.492; online gains similarly. Much larger than under the energy VAD (−0.04…0.05).
- **It does not help against additive noise** (noise-15 equal, noise-5 worse by 0.03–0.04), and it costs on clean audio online (0.294 → 0.332) and in the EER (0.079 → 0.116); the delayed mode on clean is unchanged or slightly better.
- The EER barely improves on degraded audio while the DER does: the gain is in how stable the clusters are across a session (centroids, thresholds), not in separating single window pairs.
- **Implication for real microphones:** the laptop condition is the closest to the live demo. An augmented delayed model is a candidate, but the laptop chain is synthetic; check it on a real labelled recording before switching.
