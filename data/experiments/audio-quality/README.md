# Noise, reverberation, a laptop microphone, and augmented pretraining

**Date:** 2026-12-13 · **Code:** commit `5e41f62` (run on the MacBook Pro) · **Script:** `experiments/audio_quality.py` (run from the project root; degradations in `src/speakerid/augment.py`) · **Results:** `der.csv`, `eer.csv`

## Question

The synthetic conversations are studio audio with digital-silence pauses. How much worse does the pipeline get with background noise, a reverberant room or a laptop microphone? And does pretraining on degraded copies of the background files (the Kaldi MUSAN/RIR recipe) make the models more robust?

## Setup

- **Degradations**, applied in the order sound travels (`augment.py`):
  - **Room:** a pyroomacoustics shoebox (3–8 × 3–6 × 2.4–3.2 m, absorption from Sabine's formula for the target RT60), microphone at table height, and each talker at their own place 1–2.5 m away. The reverberant speech is scaled back to the dry speech level.
  - **Noise:** at a target speech-to-noise ratio, filling the pauses too. Test noise is ESC-50 environmental sounds (folds 4–5; Piczak 2015, CC BY-NC 3.0).
  - **Laptop microphone:** 150–300 Hz high-pass, 5–7.5 kHz low-pass, 2–3 random resonances of ±6 dB, gain control with a tanh limiter, and hiss 35–45 dB below the speech.
- **Test conditions** (the default 10 dev + 10 eval conversations of 3 speakers, fixed seed):

  | condition | room | noise | laptop |
  |---|---|---|---|
  | clean | – | – | – |
  | noise-15 / noise-5 | – | 15 / 5 dB | – |
  | reverb | RT60 0.7 s | – | – |
  | laptop | – | – | yes |
  | all | RT60 0.5 s | 15 dB | yes |

- **Models,** for ubm and plda at 1.5 and 3 s:
  - **clean:** the default background (84 speakers × 100 files).
  - **augmented:** the same files plus one degraded copy each, with the same speaker label (16,800 files). Each copy gets a room (p 0.7, RT60 0.2–0.9 s, 0.5–3 m), noise (p 0.8, 5–20 dB: ESC-50 folds 1–3, babble of 3–6 other background speakers, or 1/f^β noise) and the laptop chain (p 0.7), at least one of them. Training rooms, noise clips and microphones are disjoint from the test ones. UBM, scaler, LDA and PLDA are refitted.
- **Tuning:**
  - **pooled:** one set of thresholds per model and mode, tuned on the dev conversations of all six conditions together, since the condition is unknown live.
  - **clean:** tuned on clean dev only, as `evaluate` does now.
- **Metrics:** eval DER with its parts and the speaker-count error. Also a threshold-free EER: step windows that hold one speaker's talk only, taken without overlap, paired within each conversation (same room and microphone) across different turns.

## Results

Eval DER of the saved delayed setting (plda 3 s, pooled tuning), clean / augmented model:

| condition | DER | missed | false alarm | confusion | speaker-count error |
|---|---|---|---|---|---|
| clean | 0.116 / 0.116 | 0.016 | 0.024 | 0.076 / 0.076 | 0.2 / 0.1 |
| noise-15 | 0.494 / **0.455** | 0.278 | 0.050 | 0.166 / 0.126 | 1.3 / 1.0 |
| noise-5 | 0.627 / **0.575** | 0.275 | 0.063 | 0.288 / 0.237 | 2.0 / 1.3 |
| reverb | 0.427 / **0.389** | 0.163 | 0.043 | 0.222 / 0.183 | 0.4 / 0.5 |
| laptop | 0.652 / **0.599** | 0.446 | 0.000 | 0.206 / 0.153 | 1.2 / 0.5 |
| all | 0.587 / **0.535** | 0.250 | 0.054 | 0.283 / 0.231 | 0.8 / 0.7 |

The saved online setting (ubm 1.5 s) shows the same pattern: augmented is 0.01–0.05 lower except reverb (+0.02). The spectral mode (plda 3 s) gains nothing (noise-15 even 0.463 → 0.522).

Within-conversation EER, eval, clean / augmented model:

| condition | plda 1.5 s | plda 3 s | ubm 1.5 s | ubm 3 s |
|---|---|---|---|---|
| clean | 0.174 / 0.216 | 0.051 / 0.062 | 0.194 / 0.232 | 0.082 / 0.101 |
| noise-15 | 0.281 / 0.279 | 0.189 / 0.160 | 0.300 / 0.294 | 0.209 / 0.214 |
| noise-5 | 0.346 / 0.338 | 0.299 / 0.267 | 0.355 / 0.363 | 0.295 / 0.319 |
| reverb | 0.301 / 0.305 | 0.175 / 0.152 | 0.334 / 0.312 | 0.185 / 0.204 |
| laptop | 0.217 / 0.222 | 0.169 / 0.149 | 0.264 / 0.238 | 0.173 / 0.180 |
| all | 0.310 / 0.306 | 0.262 / 0.251 | 0.315 / 0.319 | 0.267 / 0.287 |

Tuning the clean model on pooled instead of clean dev changes its plda 3 s delayed DER by ≤ 0.02 per condition (clean 0.107 → 0.116, reverb 0.446 → 0.427).

## Findings

- **Bad audio breaks the VAD first.** Every degradation raises the DER to 0.39–0.65, and the largest part is missed speech (16–45 %), identical for both models since the VAD has nothing to learn. A check on 40 s of one eval conversation shows why:

  | condition | talk the energy VAD calls speech | talk with voiced frames (pitch & ZCR < 0.2) | pauses called speech |
  |---|---|---|---|
  | clean | 0.98 | 0.44 | 0.06 |
  | noise-15 | 0.60 | 0.41 | 0.44 |
  | laptop | 0.43 | 0.28 | 0.00 |

  - With noise, the adaptive floor sits at the noise level. Speech that isn't 12 dB above it is lost, and loud noise events count as speech.
  - With the laptop microphone, the floor is the hiss rather than digital silence. The high-pass and hiss also push the zero-crossing rate over 0.2 in two thirds of the talk, so the voiced-frame selection (MathWorks' rule) drops them.
  - On clean audio, the floor is digital silence, so the near-perfect speech detection there is partly an artefact of the synthetic pauses.
- **Augmented pretraining helps PLDA at 3 s, modestly.** The delayed plda 3 s model's confusion falls by 0.04–0.05 in all five degraded conditions, and its within-conversation EER by 0.01–0.03, with clean unchanged (DER 0.116 both). With 10 conversations, each gap alone is near the noise, but all five point the same way.
- **It doesn't help elsewhere.** UBM-cosine EERs don't improve. At 1.5 s, augmentation costs clean accuracy (plda EER 0.174 → 0.216, delayed DER 0.135 → 0.183). The spectral mode gets no gain. PLDA is the one method that models within-speaker variation explicitly, so it is the one that can use the degraded copies.
- **Implication:** the embedding is not the bottleneck on bad audio, the VAD is. Before adopting augmentation, the VAD should be made robust: a voicing rule without the ZCR threshold (e.g. pYIN's voicing probability), and a speech decision that copes with a noise floor. Both can be retested from the cached features without re-extraction. Augmentation is worth adopting for the delayed (plda 3 s) model only if the real recordings confirm the gain.

## Notes

- These conditions are harsh on purpose: one fixed condition per test set, and noise that never stops. Real meetings sit somewhere between clean and "all".
- Example WAVs and spectrograms of every condition (one eval conversation) are written to `data/scratch/audio-quality/` (not tracked).
- `--real DIR` scores labelled real recordings (`*.wav` with an Audacity label file of the same name) as a further condition. It was checked on a rendered conversation, whose labels reproduce the true frame labels exactly.
- speechbrain's PLDA fit printed the known `slogdet` overflow warnings.

## Reproduce

ESC-50 must be in `data/ESC-50/` (unpacked from `https://github.com/karolpiczak/ESC-50/archive/refs/heads/master.zip`). From the project root (in the MacBook clone; the loky backend needs an unsandboxed shell):

```bash
PYTHONPATH=src .venv/bin/python experiments/audio_quality.py [--real DIR]
```
