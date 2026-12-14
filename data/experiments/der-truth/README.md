# Why the DERs jumped after the truth change

**Date:** 2026-12-14 · **Code:** `experiments/der_truth.py` on `integrate-split` · **Results:** `truth_comparison.csv`, `false_alarm_categories.csv`, `vad_categories.csv`

## Question

After commit `da2fbee` trimmed the near-silence at both ends of each VCTK file out of the conversation truth, eval DERs rose from roughly 0.07–0.45 to 0.52–0.88. Was the model worse, or was the reference labelling silence that the VAD still calls speech?

## Setup

- The saved `container-check` models (PLDA 1.5 s online model, PLDA 3 s delayed model; 13 MFCCs) were loaded in the MacBook container.
- Eval conversations were embedded once per model.
- Identical predicted labels were scored against two truths:
  - `trimmed`: the current truth (speech only within 30 dB of each file's loudest frame);
  - `full_file`: the old truth (the whole VCTK file, edge silence included).
- False alarms under the trimmed truth were split into trimmed file edges and pauses between files. The energy VAD's speech mask was split the same way.

## Results

| model | mode | DER full-file | DER trimmed | false alarm full-file | false alarm trimmed |
|---|---|---:|---:|---:|---:|
| online (plda 1.5 s) | online | 0.218 | 0.593 | 0.024 | 0.478 |
| online (plda 1.5 s) | delayed | 0.130 | 0.530 | 0.024 | 0.482 |
| online (plda 1.5 s) | spectral | 0.112 | 0.527 | 0.024 | 0.482 |
| delayed (plda 3 s) | online | 0.291 | 0.680 | 0.024 | 0.479 |
| delayed (plda 3 s) | delayed | 0.142 | 0.571 | 0.024 | 0.487 |
| delayed (plda 3 s) | spectral | 0.092 | 0.530 | 0.024 | 0.487 |

Missed speech stays at 0.3–0.8% under the trimmed truth, and confusion *falls* when expressed against the smaller trimmed speech denominator. Of the trimmed-truth false alarms, **92.6%** lie in the trimmed file edges and 7.4% in pauses between files, for every model and mode.

The energy VAD calls **99.5%** of trimmed-edge frames speech (35,678 of 35,852) but only 6.3% of pause frames. The synthetic pauses are digital silence, so the VAD floor sits near −120 dBFS and the −50 dBFS edge room tone clears the +12 dB margin easily.

## Findings

- The DER increase is a reference/VAD interaction, not a modelling regression and not an effect of the parallelization or the 13-MFCC change: identical predictions differ only by the truth.
- On these synthetic conversations the energy VAD's adaptive floor is meaningless on clean audio: with true digital silence as the floor estimate, any real room tone is “loud”. Noisy conditions fill the pauses and are less pathological, which is why the VAD comparison must be judged mainly there.
- Any VAD that correctly rejects file-edge near-silence (Silero calls only ~3% of pauses speech) removes most of this artificial false-alarm term.

## Reproduce

From the project root in the MacBook container, with `data/runs/container-check` present:

```bash
PYTHONPATH=src /opt/venv/py/bin/python experiments/der_truth.py
```
