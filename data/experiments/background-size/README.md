# More background files per speaker

**Date:** 2026-12-13 · **Code:** commit `df1a753` (run on the MacBook Pro) · **Script:** `experiments/background_size.py` (run from the project root) · **Results:** `background_size.csv`

## Question

The default uses 100 utterances per background speaker
(`DataConfig.background_files_per_speaker`), about a quarter of what VCTK
has (~408 per speaker). Would LDA, UBM-cosine or PLDA embeddings improve
with more?

## Setup

- Split as in the default run (seed 0): 84 background speakers, 12 dev, 12 eval (VCTK mic2).
- **Background sizes:** 50, 100, 200 and all files per speaker (4,200 / 8,400 / 16,723 / 34,300 files). The subsets are nested, and the first 100 are exactly the default set (`list_utterances(..., files_per_speaker=100)`).
- **UBM held fixed:** it is fitted on the default 100 files, so only the scaler, LDA and PLDA see the extra data. (The UBM uses at most 200k randomly drawn frames anyway.)
- **Windows:** 1.5 s and 3 s, cut from each file with `embedding._file_windows`, i.e. single-speaker windows, half overlapping.
- **Metric:** equal error rate of same-speaker vs different-speaker window pairs, scored with `Embedder.similarity` (cosine, or LLR for plda). Pairs from the same file are left out. The test windows come from 20 random files per dev and per eval speaker: about 674 / 717 windows at 1.5 s and 281 / 287 at 3 s.

## Results

EER, dev / eval:

| Embedding | 50 | 100 (default) | 200 | all |
|---|---|---|---|---|
| plda 1.5 s | 0.104 / 0.081 | 0.101 / 0.081 | 0.094 / 0.078 | 0.084 / 0.076 |
| plda 3 s (delayed model) | 0.048 / 0.045 | 0.040 / 0.042 | 0.038 / 0.045 | 0.039 / 0.046 |
| ubm 1.5 s (online model) | 0.132 / 0.100 | 0.128 / 0.104 | 0.125 / 0.099 | 0.128 / 0.096 |
| ubm 3 s | 0.095 / 0.065 | 0.094 / 0.056 | 0.096 / 0.058 | 0.093 / 0.058 |
| lda 1.5 s | 0.182 / 0.180 | 0.175 / 0.172 | 0.170 / 0.165 | 0.167 / 0.163 |
| lda 3 s | 0.122 / 0.125 | 0.121 / 0.121 | 0.119 / 0.117 | 0.118 / 0.114 |

Fit time grows roughly linearly with the data: plda 1.5 s took 32 s with 100 files and 137 s with all of them. Extracting the extra ~26k files' features took most of the ~1 h run. They are now cached on the MacBook (`data/cache/`).

## Findings

- **More background files are not worth it for the saved models.** The online model (ubm 1.5 s) changes by ≤ 0.008, which is within noise. The delayed model (plda 3 s) is already flat at 100 files.
- **PLDA at 1.5 s is the only clear gain:** going from 100 files to all of them improves dev by −0.017, but eval by only −0.004. PLDA estimates within-speaker covariance, so it is the method that should benefit most. The modest size of the gain fits the extra files adding no new variation: they come from the same session and mic, with only different sentences.
- **LDA improves steadily but slowly,** about −0.005 per doubling.
- **Why the gains stay small:** the between-speaker side is capped at 84 background speakers (at most 83 discriminant directions), however many files each speaker has.
- **Noise level:** with a few hundred windows per test set, EER differences under about 0.01 are noise.
- **Decision:** keep 100 files per speaker. Extra compute would do more for real recordings if it went into noise/reverb augmentation, which adds variation the corpus lacks.

## Notes

- The EERs are lower than the guide's earlier check (plda 1.5 s eval 0.110). That check used older features and kept same-file pairs, so the protocols differ.
- speechbrain's PLDA fit printed `slogdet` overflow warnings (in its likelihood bookkeeping). They didn't stop the fit, and the scores look sane.

## Reproduce

From the project root (in the MacBook clone; the loky backend needs an unsandboxed shell):

```bash
PYTHONPATH=src .venv/bin/python data/experiments/background-size/background_size.py
```
