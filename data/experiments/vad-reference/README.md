# DER against a VAD-filtered reference

**Date:** 2026-12-22 · **Code:** `experiments/vad_reference.py`, `experiments/pyannote_masks.py` · **Results:** `der.csv`, `masks.csv`, `segments.csv`

## Question

Missed speech is the largest part of the DER on clean VCTK (~18 %). How much of it is the reference calling silence speech?

## Setup

- Saved model `default-plda` (PLDA, 1.5 s), unchanged, with Silero as its VAD; 10 dev + 10 eval clean conversations.
- `original` reference: each utterance is speech from its first to its last frame within 30 dB of the loudest.
- `pyannote` reference: the same, with labels removed where pyannote.audio (`pyannote/segmentation-3.0`, offline, no gap filling) hears no speech. It can only remove speech.
- Clustering thresholds: the saved ones, and retuned on dev under each reference. Retuning picked the saved values every time, so there is one set of results.

## Results (eval, % of reference speech)

| mode | reference | DER | missed | false alarm | confusion |
|---|---|---:|---:|---:|---:|
| online | original | 29.4 | 17.9 | 3.1 | 8.4 |
| online | pyannote | 19.8 | 3.6 | 6.4 | 9.8 |
| delayed | original | 25.5 | 17.7 | 3.2 | 4.6 |
| delayed | pyannote | 15.2 | 3.3 | 6.5 | 5.4 |
| spectral | original | 22.2 | 17.7 | 3.2 | 1.3 |
| spectral | pyannote | 11.4 | 3.3 | 6.5 | 1.5 |

pyannote removes 17.1 % of the reference speech; Silero misses 16.8 %. The two agree on 97.0 % of all frames, and 90 % of what pyannote removes Silero rejects too.

Where the rejected reference speech lies (eval, % of reference speech; one-off check, not in the script):

| VAD | before the first speech | after the last speech | inside the sentence |
|---|---:|---:|---:|
| pyannote | 8.4 | 6.9 | 1.8 |
| Silero | 8.7 | 5.4 | 2.8 |

The rejected edges are quiet: median 33-34 dB below the loudest frame of their sentence.

## Findings

- Most of the missed speech is the reference, not the VAD: it falls from ~18 % to ~3.5 %, and the DER by 10-11 points in every mode.
- It is **not** mostly gaps between words, as assumed before: over 80 % lies at the edges of the sentences, where the 30 dB trimming keeps near-silence. The median edge is close to 0 s, so the time comes from a part of the utterances.
- False alarm doubles, because the 0.25 s steps run over the now tighter boundaries. Confusion rises slightly, mostly because the same errors are divided by less speech.
- The ranking of the modes and the tuned thresholds do not change.

## Caveats

- These DERs are not comparable with those in the report. The reference now depends on a VAD, and two neural VADs may share errors.
- Only the PLDA system on clean VCTK was scored.

## Reproduce

```bash
uv run experiments/vad_reference.py
```

Needs a Hugging Face login with access to [pyannote/segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0) (Plaquet and Bredin, "Powerset multi-class cross entropy loss for neural speaker diarization", Interspeech 2023; Bredin, "pyannote.audio 2.1 speaker diarization pipeline", Interspeech 2023). Delete `segments.csv` to run pyannote again.
