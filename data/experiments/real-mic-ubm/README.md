# Real recordings with the UBM + LDA demo model

**Date:** 2026-12-15 · **Code:** `experiments/real_mic.py --models ubm --thresholds -0.2 -0.1 0 0.2 0.3 0.4 0.5 0.6` (uni-box) · **Results:** `*-sweep.csv`

Same recordings, labels, enrolments and scoring as `../real-mic` (6 AMI meetings × headset / distant mic, 10 min each, overlap ignored; Philip's 2-min solo MacBook recording), now with the demo model `data/runs/ubm` (UBM + LDA, 1.5 s, cosine similarity; tuned thresholds 0.1 online, 0.3 delayed). The team moved PLDA to the backup slides, so the demo runs this model.

## Results (online / delayed share the threshold here)

| threshold | AMI headset: confusion / speakers (of 4) | AMI distant: confusion / speakers | solo online: confusion / speakers / named | solo delayed: confusion / speakers |
|---:|---:|---:|---:|---:|
| 0.0 | 0.35 / 1.2 | 0.33 / 1.2 | 0.00 / 2 / 88 % | 0.00 / 1 |
| **0.1** (online tuned) | 0.33 / 1.3 | 0.31 / 1.7 | 0.00 / 2 / 88 % | – |
| 0.2 | 0.27 / 1.7 | 0.31 / 1.8 | 0.00 / 2 / 88 % | 0.00 / 1 |
| **0.3** (delayed tuned) | 0.26 / 2.5 (delayed 0.30 / 1.7) | 0.29 / 2.7 | 0.13 / 3 / 54 % | 0.00 / 1 |
| 0.4 | 0.22 / 5.0 | 0.29 / 3.5 | 0.15 / 4 / 52 % | 0.03 / 2 |
| 0.5 | 0.25 / 13.2 | 0.28 / 5.5 | 0.28 / 5 / 40 % | 0.03 / 2 |

(AMI columns: online mode unless noted. The solo online run's second "speaker" at ≤ 0.2 covers only non-speech frames.)

## Findings

- With cosine scoring the demo model merges real speakers far more than the PLDA model did: at its tuned threshold it finds 1.3–1.7 of 4 AMI speakers (PLDA: 2.3), confusion 0.31–0.33 (PLDA 0.22–0.25).
- One real voice on the demo laptop stays one speaker up to 0.2 online and 0.3 delayed (88–89 % named correctly); above that it splits.
- Demo fallback for merged speakers: `--threshold 0.2` online (0.35 with `--delay`); for a split speaker `--threshold 0.0`. The window is narrow, so the group rehearsal should decide.
