# speakerid

Text-independent speaker identification on the VCTK corpus, for the DSAP final project. It is a Python port of MathWorks' [Speaker Identification Using Pitch and MFCC](https://www.mathworks.com/help/audio/ug/speaker-identification-using-pitch-and-mfcc.html). Two classifiers run on the same voiced-frame features (13 MFCCs + pitch):

- **KNN**: classifies single frames (K = 5, 1/d² weights), and a file goes to the speaker with the most frame votes. This is the MathWorks baseline.
- **GMM**: fits one Gaussian mixture per speaker, and a file goes to the speaker with the highest total log-likelihood over its frames.

The same classifiers also label **who speaks when** in synthetic conversations built from held-out utterances (`--task conversations`). Three decoders turn the frame scores into a speaker sequence: per-frame decisions, a sliding-window vote, and an HMM with one state per speaker, decoded with Viterbi.

## Setup

```bash
uv sync
```

## Data: CSTR VCTK Corpus 0.92

Pass `--download` once to fetch the corpus:

```bash
uv run python -m speakerid --download --mic mic2
```

This downloads `VCTK-Corpus-0.92.zip` (11.7 GB) from [Edinburgh DataShare](https://datashare.ed.ac.uk/items/30e7453c-9ea8-48b4-8e18-f96d0dc62928) with [pooch](https://www.fatiando.org/pooch/) and checks its MD5. Only the chosen microphone is unpacked into `data/VCTK-Corpus-0.92/`, and the zip is deleted afterwards. If the corpus is already there, the flag does nothing. From Python, call `speakerid.data.fetch_vctk(DataConfig())`.

To do it by hand instead, unpack the zip (it has no top-level folder) without the other mic:

```bash
mkdir -p data/VCTK-Corpus-0.92
unzip VCTK-Corpus-0.92.zip -x '*_mic1.flac' -d data/VCTK-Corpus-0.92
```

Layout:

```
data/VCTK-Corpus-0.92/
├── speaker-info.txt                        # ID AGE GENDER ACCENTS REGION COMMENTS
├── txt/pXXX/pXXX_NNN.txt                   # transcripts (none for p315)
└── wav48_silence_trimmed/pXXX/pXXX_NNN_mic{1,2}.flac
```

`data/` is git-ignored. Never commit audio.

## Running

```bash
uv run python -m speakerid --help
uv run python -m speakerid --n-speakers 10 --mic mic2 --output-dir data/runs/baseline
```

A run:

1. Draws a seeded, gender-balanced speaker subset.
2. Splits each speaker's files 80/20 and writes the split to `split.csv`.
3. Extracts and caches the frame features in `data/cache/`.
4. Runs 5-fold CV on the training files for each classifier.
5. Refits on all training files and scores the held-out test files.

The results are written to `summary.csv`, plus per-classifier file predictions and confusion matrices.

### Conversations

```bash
uv run python -m speakerid --task conversations --output-dir data/runs/conversations
```

A conversation run:

1. Splits the data and extracts the file features as above.
2. Builds synthetic conversations from each CV fold's validation files. Each conversation has 3 speakers and 16 turns of 1–3 utterances, separated by 0.1–0.8 s of silence. The HMM's self-loop probability is fitted to their turn lengths. The window length and the HMM's acoustic scale are chosen by grid search on them.
3. Refits each classifier on all training files and labels conversations built from the **test** files with the frame, window and HMM decoders.

It writes:

- `conversation_summary.csv`: frame accuracy, turn accuracy (majority label per true turn) and change ratio (predicted speaker changes per true change) for each classifier and decoder.
- `decoder_params.csv`: the tuned decoder parameters.
- `test_conversations.csv`: the layout of each test conversation.
- Frame confusion matrices.

`ConversationConfig` and `SegmentationConfig` hold the knobs.

In notebooks, compose the stages directly and vary configs with `dataclasses.replace`:

```python
from dataclasses import replace
from speakerid.experiment import run_experiment, summary_table
from speakerid.protocol import ExperimentConfig

base = ExperimentConfig()
result = run_experiment(replace(base, gmm=replace(base.gmm, n_components=64)))
summary_table(result)
```

## Package layout (`src/speakerid/`)

| Module | Stage |
|---|---|
| `protocol` | All configs and the data structures passed between stages, with the data flow in its docstring; start here |
| `data` | Reads speaker info, selects speakers, lists utterances (with a shared-text flag), makes the train/test split, loads audio |
| `features` | MFCC, pYIN pitch, ZCR and short-time energy per frame, with a per-file cache |
| `vad` | Calibrates voiced-frame thresholds on the training frames and stacks MFCC + pitch |
| `classifiers` | KNN and per-speaker GMM, each returning per-frame scores and log-posteriors, plus the file decision |
| `conversations` | Builds synthetic conversations from utterances, renders their audio, extracts features and labels frames |
| `segmentation` | Frame, sliding-window and HMM/Viterbi decoders, and their tuning |
| `evaluation` | Frame-, file- and turn-level accuracy and confusion matrices |
| `experiment` | Composes the stages, runs CV and the test evaluation, saves results |

`docs/pipeline.tex` explains the pipeline and its data structures in detail.

## Deviations from the MathWorks example

- **Corpus:** VCTK (mic2 by default) instead of Common Voice. Speakers without transcripts or without audio for the chosen mic are skipped (p315, and p280 for mic2).
- **Sample rate and hop:** 16 kHz with a 10 ms hop instead of 48 kHz with a 5 ms hop, to keep the KNN training set small. The frames are still 30 ms periodic Hamming windows.
- **Features:** librosa MFCCs (32 mel bands, plain log) and pYIN pitch (50–400 Hz) differ numerically from MATLAB's, so compare trends, not digits. Unvoiced frames have NaN pitch and are dropped.
- **VAD:** the energy threshold is a quantile of the training-frame energies, not MATLAB's absolute 0.005, which depends on its scaling. ZCR < 0.2 is kept.
- **Methodology:** hyperparameters are chosen with CV on the training files only, and the test set stays held out. The VAD thresholds and the z-score normaliser are fitted on the training files only.
- **Conversations** (not in MathWorks): they are simulated, so the task is easier than real dialogue. The pauses are digital silence, turns never overlap, and each speaker was recorded in one studio session.
- **Text overlap:** all speakers read the Rainbow Passage and the elicitation paragraph. The `shared_text` column in the prediction tables marks these utterances, so results can also be reported on newspaper sentences only.

## Licence and attribution

The VCTK data comes from Christophe Veaux, Junichi Yamagishi and Kirsten MacDonald, *CSTR VCTK Corpus: English Multi-speaker Corpus for CSTR Voice Cloning Toolkit* (version 0.92), University of Edinburgh, CSTR, 2019, <https://doi.org/10.7488/ds/2645>. It is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
