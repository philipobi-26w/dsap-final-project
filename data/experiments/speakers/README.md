# Speakers per conversation (2–5), pinned model

**Date:** 2026-12-15 · **Code:** `scripts/evaluate.py` (no new code), run in uni-box · **Results:** `<N>/model-eval.csv`, `<N>/model-delayed-eval.csv`

## Setup

The saved models of the final run (`data/runs/default` = box `data/runs/silero`: plda, 1.5 s, Silero VAD, thresholds tuned on 3-speaker dev conversations) scored on 10 eval conversations with N = 2, 3, 4, 5 speakers each. Nothing is retuned, as in the live demo. Online and spectral rows come from `model.joblib`, delayed from `model-delayed.joblib` (both plda 1.5 s).

```bash
$PY scripts/evaluate.py --model data/runs/silero/model.joblib --speakers-per-conversation N --output-dir data/experiments/speakers/N
```

## Results (eval)

| N | DER online / delayed / spectral | confusion online / delayed / spectral | speaker-count error online / delayed / spectral |
|---|---|---|---|
| 2 | 0.301 / 0.269 / 0.301 | 0.084 / 0.052 / 0.084 | 0.0 / 0.0 / 0.2 |
| 3 | 0.294 / 0.255 / 0.222 | 0.084 / 0.046 / 0.013 | 0.1 / 0.1 / 0.0 |
| 4 | 0.360 / 0.319 / 0.263 | 0.144 / 0.105 / 0.049 | 0.5 / 0.5 / 0.3 |
| 5 | 0.372 / 0.335 / 0.245 | 0.161 / 0.126 / 0.036 | 0.9 / 0.9 / 0.2 |

Missed speech (~0.18) and false alarm (~0.03) are the same for every N (Silero).

## Findings

- N = 3 reproduces the final run (online 0.29, delayed 0.26, spectral 0.22), as it should.
- Online and delayed confusion roughly doubles from 3 to 5 speakers, and the speaker count is off by almost one at N = 5: the more voices, the likelier two of them fall within the threshold and merge.
- Spectral clustering barely degrades (confusion ≤ 0.05): seeing the whole session lets it separate voices the online clusterer has already merged.
- N = 2 spectral is worse than N = 3 (0.084 vs 0.013 confusion): its eigengap miscounts the speakers in some conversations (thresholds were tuned on N = 3).
