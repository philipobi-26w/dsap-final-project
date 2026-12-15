# Real recordings: AMI meetings (and the solo MacBook test)

**Date:** 2026-12-15 · **Code:** `experiments/ami_excerpts.py`, `experiments/real_mic.py`, `experiments/ami_summary.py` (AMI runs on uni-box with this Mac's models) · **Results:** `<meeting>-<channel>.csv` per excerpt, `ami.csv` pooled

## Setup

- **Data:** AMI Meeting Corpus (Carletta et al. 2005, CC BY 4.0), Hugging Face copy `diarizers-community/ami`, shard `test-00000-of-00003`: 6 meetings (EN2002b, ES2004b, ES2004c, IS1009a, TS3003a, TS3003b), each with 4 speakers. These are real, spontaneous English meetings in a room.
- **Channels:** `ihm` is the mix of the close-talk headsets; `sdm` is one distant array microphone, closest to the laptop mic of the demo.
- **Excerpts:** 10 min per meeting, from minute 5 (IS1009a: minute 4–14).
- **Reference:** the corpus's speaker segments, which are about utterance-level.
- **Overlap:** frames where 2 or more speakers overlap are left out of the scores (the "ignore overlap" DER), because the pipeline gives one speaker per frame. That is 2–30 % of the speech, most in EN2002b.
- **Models:**
  - `data/runs/default/model.joblib` (plda, 1.5 s, VCTK background)
  - `data/runs/augmented/model.joblib` (same, augmented pretraining)
  - both with their own tuned thresholds; nothing was tuned on AMI.
- **Naming:** every speaker is enrolled with up to 15 s of their own solo speech (segments ≥ 1 s, no overlap) from outside the excerpt, the part after it first. A speaker without enough speech outside the excerpt is not enrolled; this happened in 2 meetings.
- **Pooling:** DER parts are frame-weighted over the 6 excerpts; speaker-count error is the mean over excerpts.

## Results (pooled over 6 excerpts)

| channel | model | mode | DER | missed | FA | confusion | count error (true 4) | naming ID |
|---|---|---|---:|---:|---:|---:|---:|---:|
| headset | default | online | 0.429 | 0.192 | 0.017 | **0.221** | 1.7 | 0.57 |
| headset | default | delayed | 0.425 | 0.191 | 0.017 | **0.217** | 1.7 | 0.58 |
| headset | default | spectral | 0.436 | 0.191 | 0.017 | 0.228 | 2.3 | – |
| headset | augmented | online | 0.529 | 0.192 | 0.017 | 0.321 | 2.8 | 0.51 |
| headset | augmented | delayed | 0.550 | 0.191 | 0.017 | 0.342 | 6.0 | 0.50 |
| distant | default | online | 0.521 | 0.262 | 0.013 | **0.247** | 1.7 | 0.36 |
| distant | default | delayed | 0.523 | 0.262 | 0.013 | **0.248** | 1.7 | 0.37 |
| distant | default | spectral | 0.580 | 0.262 | 0.013 | 0.306 | 2.7 | – |
| distant | augmented | online | 0.591 | 0.262 | 0.013 | 0.316 | 2.7 | 0.36 |
| distant | augmented | delayed | 0.591 | 0.262 | 0.013 | 0.317 | 1.5 | 0.35 |

Labelling all speech as one speaker would give a confusion of 0.422. The speaker shares are skewed: in TS3003a one person says 90 % of the speech, and several speakers have under 5 %.

For comparison, the synthetic VCTK eval (same model, 3 speakers, studio audio) gives an online confusion of 0.084.

## Findings

- **Real meetings are much harder than the synthetic test.** Confusion is about 22 % with headsets and 25 % with the distant mic, against 8 % on VCTK. It is still about half of the one-speaker reference (42 %), so the system separates real voices, only coarsely.
- **It undercounts.** It finds about 2.3 of 4 speakers. Quiet participants with a few short turns are absorbed into the dominant speakers, because the thresholds tuned on VCTK merge too readily for spontaneous speech, short backchannels and a channel shared by everyone.
- **Missed speech rises with distance:** 19 % with headsets, 26 % with the distant mic. Part of it is the same reference effect as on VCTK, where pauses inside a segment are counted as speech.
- **Delayed ≈ online, and spectral doesn't help.** The extra look-ahead mainly fixes late label switches, while here the errors are merged speakers. Spectral picks 1–2 clusters from the eigengap.
- **Augmented pretraining hurts on real audio:** +0.07–0.12 confusion and more erratic speaker counts. Its simulated rooms and laptop chain don't match real room recordings.
- **Naming works only partly:** 57 % of the headset speech and 36 % of the distant-mic speech carries the right name, against 66–94 % on VCTK.
- **Caveats:**
  - only 6 meetings × 10 min;
  - overlap is ignored;
  - the AMI segments are coarse;
  - the thresholds were not retuned. Tuning on AMI dev meetings would be the obvious next step, but it would make AMI part of the setup.

## Threshold sweep (default model, `--thresholds`, results `*-sweep.csv`)

The online/delayed similarity threshold (`live.py --threshold`; tuned value LLR −13) swept on the 6 AMI excerpts and on Philip's solo MacBook recording (`solo1`, 2 min, home with AC noise, labelled in Audacity, enrolled with 15 s read speech).

| threshold | AMI headset: confusion / speakers found (of 4) | AMI distant: confusion / speakers | solo: confusion / speakers (delayed) / named |
|---:|---:|---:|---:|
| −22 | 0.31 / 1.3 | 0.32 / 1.7 | 0.00 / 1 / 92 % |
| −16 | 0.27 / 1.8 | 0.25 / 2.0 | 0.00 / 1 / 92 % |
| **−13** | **0.22 / 2.3** | **0.25 / 2.3** | **0.00 / 1 / 92 %** |
| −10 | 0.22 / 2.8 | 0.25 / 2.5 | 0.00 / 1 / 92 % |
| −7 | 0.20 / 3.0 | 0.27 / 2.8 | 0.04 / 2 / 89 % |
| −4 | 0.21 / 3.3 | 0.26 / 3.3 | 0.04 / 3 / 88 % |
| +2 | 0.23 / 5.3 | 0.24 / 4.2 | 0.24 / 3 / 69 % |
| +8 | 0.25 / 10.3 | 0.27 / 6.2 | 0.32 / 5 / 61 % |

(online and delayed agree within 0.01 on AMI; solo online opens one extra speaker on non-speech frames at every threshold, without confusion.)

- **Solo:** one real voice on the demo laptop's mic stays one speaker up to −10, with 92 % of the speech carrying the right name; false alarm in the AC noise is 6 %, missed 8 %. From −7 on, it starts splitting.
- **AMI:** a stricter threshold finds more speakers but hardly lowers confusion (best 0.20 at −7 with headsets; flat at ~0.25 at a distance). On these meetings the merging is not a threshold problem: the embeddings don't separate these voices well enough in spontaneous, distant speech.
- **For the demo:** keep the tuned −13 (−10 at most). The window between "one voice splits" (−7) and "voices merge" is narrow, and only a rehearsal with the three presenters can show where it lies for them.
