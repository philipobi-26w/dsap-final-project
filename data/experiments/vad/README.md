# Third-party VAD: Silero against the energy VAD

**Date:** 2026-12-14 · **Code:** `experiments/vad.py` · **Results:** `vad.csv`, `der.csv`

## Question

An earlier experiment (`data/experiments/audio-quality` at `4a71488`) found that noise, reverberation and a laptop microphone break the self-written VAD before the embedding ever runs. Can a pretrained third-party VAD (Silero) do better, especially on noisy input, without costing clean-audio accuracy?

## Setup

- Four variants, all with the clean-pretrained model:
  - `energy`: energy over the adaptive noise floor; voiced = pitch & ZCR (the default at the time);
  - `energy-nozcr`: energy speech; voiced = pitch only;
  - `silero`: Silero speech; voiced = pitch & ZCR & Silero speech;
  - `silero-nozcr`: Silero speech; voiced = pitch & Silero speech.
- Background voiced frames follow the matching ZCR rule (`zcr` or `nozcr`).
- Test conditions, seeds and pooling are those of `audio_quality.py`: clean, noise-15, noise-5, reverb, laptop and all-degradations, on 10 dev + 10 eval conversations. Thresholds are tuned twice: pooled over all degraded dev conditions, and on clean dev only (the deployment-realistic setting).
- Settings: UBM 1.5 s and PLDA 3 s, all three modes (576 DER rows).
- Silero runs causally on 32 ms chunks with its recurrent state, hysteresis 0.5/0.35, on the same audio as the features: 98 CPU-seconds for 4.21 h of audio in the container (~155× real time on one core).
- The truth leaves out the silence at both ends of each file.

## Results

Mask level (eval): Silero's false alarms are 2–6% of pause frames in every condition, against 40–73% for the energy VAD (except laptop, where the energy VAD's floor rides on the mic hiss and it instead misses 23% of talk). Silero misses 17–20% of talk frames everywhere, mostly short pauses between words; at the 0.25 s step size most of those still land in steps that are half speech.

Mean eval DER over all conditions, settings and modes:

| variant | tuned on pooled dev | tuned on clean dev |
|---|---:|---:|
| energy | 0.662 | 0.673 |
| energy-nozcr | 0.672 | 0.681 |
| silero | 0.435 | 0.451 |
| silero-nozcr | 0.433 | 0.455 |

Canonical settings, clean-tuned, eval DER (energy → silero):

| setting | clean | noise-15 | noise-5 | reverb | laptop | all |
|---|---:|---:|---:|---:|---:|---:|
| ubm 1.5 s online | 0.612 → 0.358 | 0.623 → 0.435 | 0.839 → 0.514 | 0.714 → 0.518 | 0.508 → 0.551 | 0.867 → 0.638 |
| plda 3 s delayed | 0.571 → 0.371 | 0.599 → 0.424 | 0.763 → 0.484 | 0.637 → 0.485 | 0.537 → 0.525 | 0.849 → 0.570 |
| plda 3 s spectral | 0.530 → 0.249 | 0.756 → 0.304 | 0.862 → 0.511 | 0.679 → 0.318 | 0.413 → 0.329 | 0.783 → 0.523 |

Dropping the ZCR rule (`-nozcr`) changes DER by at most ~0.03 in either direction and is not consistently better with either speech mask; it only raises the voiced-frame share slightly.

## Findings

- **Silero is better everywhere except the laptop-mic UBM-online cell**, and dramatically better in noise, reverb and on clean synthetic audio. Mean eval DER drops from 0.66 to 0.44 with identical embeddings and clustering; only the speech/voiced masks change.
- Much of the clean-audio gain is the digital-silence artifact of the synthetic conversations (`data/experiments/der-truth` at `4a71488`): the energy VAD's floor collapses to −120 dBFS in the pauses, so file-edge room tone counts as speech. Silero does not have this failure mode, and it also wins where the pauses are filled with noise.
- The remaining Silero errors are mostly missed frames at word boundaries and reduced voiced coverage under noise-5; confusion, not detection, then dominates.
- **Decision:** Silero is the pipeline's speech detector (`speakerid.vad.SileroVad`), with pitch & ZCR kept for the voiced frames, since `-nozcr` does not help. The energy VAD lives on in `experiments/vad.py` as the baseline.

## Notes

- Silero is a neural model, unlike the rest of the pipeline: an explicit exception to the classical-only rule.
- `webrtcvad` has no CPython 3.15 wheel and `onnxruntime` none either; Silero runs on the torch already present via speechbrain, with its model bundled in the package.

## Reproduce

```bash
uv run python experiments/vad.py
```
