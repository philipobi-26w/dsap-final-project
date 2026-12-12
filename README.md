# speakerid

Real-time speaker attribution for the DSAP final project: while a recording runs, the system tells **who is speaking now**, even for people it has never heard. Each new voice becomes *Speaker 1*, *Speaker 2*, …, and you name them after the session ends. A live window shows a colored timeline of turns and each speaker's talk time.

It uses only classical DSP and machine learning. The frame features start from MathWorks' [Speaker Identification Using Pitch and MFCC](https://www.mathworks.com/help/audio/ug/speaker-identification-using-pitch-and-mfcc.html), extended to the usual speaker-recognition set: 20 MFCCs with deltas and delta-deltas, pitch in semitones with its delta, and the voicing probability (63 numbers per voiced frame). The data comes from the VCTK corpus, with LibriSpeech as optional extra pretraining data.

## How it works

1. **Pretraining on background speakers.** About 84 VCTK speakers (`--background vctk`, the default), the 251 speakers of LibriSpeech `train-clean-100` (`librispeech`) or both (`both`) are used only to learn how voices differ. Whoever appears in the dev and eval conversations is never among them; those are always VCTK. LibriSpeech speakers read several book chapters, often in different sessions, so they also show how one voice varies with the recording. There are four ways to turn a window of speech into a vector (an "embedding"), compared head to head:
   - `stats`: the mean and standard deviation of the frame features. No speaker-discriminative training, so this answers "do we need pretraining at all?"
   - `lda`: the same statistics, projected by linear discriminant analysis (LDA), which is fitted on the background speakers to separate voices.
   - `ubm`: a 64-component universal background model (UBM), a Gaussian mixture of all background frames. It is MAP-adapted to each window, and the adapted means form a supervector (Reynolds et al. 2000), which is then projected by LDA.
   - `plda`: the `ubm` embedding, length-normalised and scored by probabilistic LDA (PLDA, fitted with [speechbrain](https://speechbrain.github.io/)): the log-likelihood ratio that two windows share a speaker, instead of their cosine similarity.
2. **Streaming.** Audio arrives in blocks of 100 ms.
   - Features come in causal chunks with about 70 ms of look-ahead (the deltas need four frames ahead). The background files go through the same chunks.
   - Every 0.25 s, a step is labelled speech or silence by its energy, measured against a running noise floor so that it works at any microphone gain.
   - In speech, the voiced (pitched) frames of the last 1.5 s are embedded.
   - Optionally (`--change-penalty 1`), a speaker change is detected with the Bayesian information criterion (BIC, via [ruptures](https://centre-borelli.github.io/ruptures-docs/)) on the voiced frames of the last 2 s, and the window then restarts at the change point instead of mixing in the previous speaker. Off by default: on the dev conversations most detections were false and came about 1 s late, and the online DER rose (0.226 to 0.24).
   - Optionally, the channel is normalised: `--cmn-prior-s` subtracts the session's running mean from every frame, and `--warp-s 3` instead applies feature warping (Pelecanos & Sridharan 2001), mapping every feature to a standard normal by its rank among the last 3 s of voiced frames. Warping is applied to the background files too, so pretraining and streaming match. Both are off by default; try them on real recordings.
3. **Clustering unknown speakers** (`diarization`):
   - **Online (leader-follower):** each step joins the most similar speaker (cosine similarity, or the PLDA score for `plda`). It opens a new speaker once a few consecutive steps (2, 4 or 6, tuned) resemble no known one, and merges two speakers whose centroids become similar (also tuned on or off).
   - **Enrolled speakers:** speakers enrolled beforehand (`enrol`, below) are named on the timeline. The clustering itself is unchanged; after every step, each online speaker whose centroid resembles an enrolment closely enough (one to one) takes that name. Everyone else stays *Speaker k*.
   - **Delayed:** the online clusterer, but each step is labelled with the newest decision up to 0.5 s later. The timeline trails the audio by a fixed 0.5 s, and changes of speaker show up with less lag. `live --delay` shows it.
   - **Offline:** agglomerative re-clustering after the session ends. Each label comes from the window centred on its step, i.e. with look-ahead.
   - **Spectral:** like offline, but spectral clustering ([spectralcluster](https://github.com/wq2012/SpectralCluster), Wang et al. 2018), which picks the number of speakers from the eigengap of the affinity matrix.
4. **Evaluation on synthetic conversations.** Utterances of unseen speakers are concatenated into turns with pauses. The diarization error rate (DER) is computed on 10 ms frames, without a collar: missed speech + false alarm + speaker confusion, divided by speech time. Clusters are mapped to true speakers one to one. Thresholds and window lengths are tuned on **dev** speakers' conversations, and the results are reported on **eval** speakers' conversations.

The evaluation feeds the rendered conversations through the same streaming code as the live demo, so the reported online numbers are what the demo does.

## Setup

```bash
uv sync
```

## Data: CSTR VCTK Corpus 0.92

Pass `--download` once to fetch the corpus:

```bash
uv run python -m speakerid evaluate --download
```

This downloads `VCTK-Corpus-0.92.zip` (11.7 GB) from [Edinburgh DataShare](https://datashare.ed.ac.uk/items/30e7453c-9ea8-48b4-8e18-f96d0dc62928) with [pooch](https://www.fatiando.org/pooch/) and checks its MD5. Only the chosen microphone is unpacked into `data/VCTK-Corpus-0.92/`, and the zip is deleted afterwards. If the corpus is already there, the flag does nothing.

To unpack the zip by hand instead (macOS/Linux; it has no top-level folder):

```bash
mkdir -p data/VCTK-Corpus-0.92
unzip VCTK-Corpus-0.92.zip -x '*_mic1.flac' -d data/VCTK-Corpus-0.92
```

### LibriSpeech train-clean-100 (optional background speakers)

```bash
uv run python -m speakerid evaluate --download --background both
```

With `--background librispeech` or `both`, `--download` also fetches `train-clean-100.tar.gz` (6.3 GB) from [OpenSLR](https://www.openslr.org/12), checks its SHA-256 and unpacks it into `data/LibriSpeech/` (`SPEAKERS.TXT`, `train-clean-100/<speaker>/<chapter>/*.flac`). The archive is deleted afterwards. By hand: `tar -xzf train-clean-100.tar.gz -C data` gives the same layout. Each speaker contributes at most `--librispeech-files-per-speaker` utterances (12, about 2.5 minutes), spread over their chapters.

`data/` is git-ignored. Never commit audio.

## Running

### Evaluate and fit the model

```bash
uv run python -m speakerid evaluate --output-dir data/runs/default
```

The run does the following:

1. Draws the speaker groups and writes them to `speakers.csv`.
2. Extracts and caches the background features in `data/cache/`.
3. Builds 10 dev and 10 eval conversations, each with 3 speakers and 16 turns.
4. For every method (`--methods`) and window length:
   - fits the embedding
   - tunes the online, delayed, offline and spectral settings on dev (thresholds, plus confirmation steps and merging for online and delayed)
   - scores eval

It writes these files:

- `dev.csv`, `eval.csv`: DER, missed / false alarm / confusion rates and the mean speaker-count error, per method, window length and mode.
- `model.joblib`: the setting with the lowest online dev DER, which `live` loads.
- `conversations.csv`: the layout of every conversation.
- `demo_conversation.wav` + `.csv`: one eval conversation and its true turns, for trying `live --replay`.

Use `--speakers-per-conversation` and `--n-conversations` to vary the task.

### Measure what enrolment brings

```bash
uv run python -m speakerid evaluate-enrolment --output-dir data/runs/default
```

For `ubm` and `plda` at 1.5 s (`--methods`, `--window-s`), this enrols 0, 4, 8 or all 12 speakers of each group (`--n-enrolled`) from 10 of their utterances that no conversation uses (`--enrolment-utterances`). Conversations then mix enrolled and unknown voices. The naming threshold is tuned on dev, pooled over the numbers of enrolled speakers: the lowest DER among the thresholds that name at most 5 % of unknown speech wrongly. It is also stored in the run's `model.joblib` for `live`. The eval results go to `enrolment.csv`:

- the DER, with enrolled labels fixed to their speakers (a wrong name counts as confusion);
- `identification_accuracy`: the share of enrolled speakers' speech that carries their own name;
- `false_acceptance`: the share of unknown speakers' speech wrongly given an enrolled name.

First result (ubm, delayed mode): 86 % of enrolled speakers' speech gets the right name, but the threshold tuned on the 12 dev speakers names 16–28 % of the eval unknowns' speech wrongly, and the DER does not improve (0.222 → 0.23). With PLDA scores almost nobody is named. See the guide's enrolment section.

### Enrol yourself

```bash
uv run python -m speakerid enrol Alice --record 30                 # 30 s from the microphone
uv run python -m speakerid enrol Bob --files bob1.wav bob2.wav     # recordings of Bob alone
```

The audio is stored in `<run-dir>/enrolled/<name>/`, so enrolling again adds to it. It is embedded with the run's model when `live` starts, so enrolments survive a new `evaluate`. Read or talk for at least 10–30 s, with the microphone you will use for the session. `live` recognises enrolled speakers by name (`--no-enrolled` to ignore them); the naming prompt at the end only asks about the others.

### Live demo

```bash
uv run python -m speakerid live --run-dir data/runs/default            # microphone
uv run python -m speakerid live --replay data/runs/default/demo_conversation.wav
```

The window shows a timeline per speaker, who is speaking now, and talk time, share and turn counts.

With `--delay`, labels appear 0.5 s late but switch sooner after a change of speaker (the delayed mode, with its own tuned settings).

When you close the window:

1. With `--recluster`, the whole session is re-clustered offline first.
2. The terminal asks for each speaker's name.
3. `segments.csv`, `stats.csv` and `timeline.png` are written to `<run-dir>/sessions/<timestamp>/`.

Use `--device` to pick another input device (see `python -m sounddevice`).

### From Python

```python
from dataclasses import replace
from speakerid.experiment import run_diarization
from speakerid.protocol import ExperimentConfig

base = ExperimentConfig()
result = run_diarization(replace(base, tuning=replace(base.tuning, methods=("lda",))))
result.eval
```

## Package layout (`src/speakerid/`)

| Module | Stage |
|---|---|
| `protocol` | All configs and the data structures passed between stages, with the data flow in its docstring; start here |
| `data` | Downloads VCTK and LibriSpeech, reads speaker info, draws the background / dev / eval speaker groups, lists utterances, loads audio |
| `features` | MFCCs with deltas, pYIN pitch and voicing, ZCR and short-time energy per frame: whole files (cached) and `StreamingFeatures` |
| `vad` | Streaming voiced-frame selection with an adaptive noise floor |
| `embedding` | Background normalisation, UBM, window statistics / supervectors, LDA, PLDA |
| `change` | BIC speaker-change detection on the recent voiced frames |
| `streaming` | `StepEmbedder` (frames to one embedding per step, with channel normalisation and optional change detection) and `Diarizer` (audio to timeline) |
| `diarization` | Online leader-follower (optionally seeded with enrolled speakers), offline agglomerative and spectral clustering, spans and talk-time statistics |
| `enrolment` | Enrolled speakers: held-out utterances, centroids from recordings, the `enrolled/` folder of a run |
| `conversations` | Synthetic conversations: building, rendering, streamed features, frame ground truth |
| `evaluation` | DER with the optimal speaker mapping; identification accuracy and false acceptance of enrolled names |
| `experiment` | Composes the stages, tunes on dev, scores eval, saves results and the model; the enrolment experiment |
| `live` | Microphone / replay input, the live matplotlib window, naming and export |

`docs/guide.tex` is a guide to the code, from the big picture to the details of every stage. It includes the figures in `proposal/figures/`. Build it from the project root with Docker (no local TeX needed):

```bash
docker run --rm -v "$PWD:/w" -w /w/docs texlive/texlive:latest latexmk -interaction=nonstopmode -auxdir=aux -pdf
```

## Deviations from the MathWorks example

- **Task:** open-set speaker attribution in a stream, instead of identifying the single, enrolled speaker of a file. No classifier is trained on the test speakers.
- **Corpus:** VCTK (mic2 by default) instead of Common Voice. p280 and p315 have no mic2 audio and are skipped.
- **Sample rate and hop:** 16 kHz with a 10 ms hop instead of 48 kHz with a 5 ms hop. The frames are still 30 ms periodic Hamming windows.
- **Features:** 20 MFCCs from 40 mel bands (plain log) instead of 13, plus their deltas and delta-deltas (`librosa.feature.delta`, width 9); pitch in semitones instead of Hz (voices differ by ratios), its delta, and pYIN's voicing probability. librosa's MFCCs and pYIN pitch (50–400 Hz) differ numerically from MATLAB's. In the stream, pYIN runs on 0.1 s chunks with 0.25 s of left context.
- **VAD:** split in two. Speech vs silence uses an energy threshold 12 dB above a running noise floor, instead of MATLAB's absolute 0.005. The embedded frames are the voiced ones: ZCR < 0.2 and a valid pitch, with no energy condition.
- **Conversations are simulated:** the pauses are digital silence, turns never overlap, and each speaker was recorded in one studio session. Real recordings are harder; record and label some to check.

## Licence and attribution

The VCTK data comes from Christophe Veaux, Junichi Yamagishi and Kirsten MacDonald, *CSTR VCTK Corpus: English Multi-speaker Corpus for CSTR Voice Cloning Toolkit* (version 0.92), University of Edinburgh, CSTR, 2019, <https://doi.org/10.7488/ds/2645>. It is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

LibriSpeech comes from Vassil Panayotov, Guoguo Chen, Daniel Povey and Sanjeev Khudanpur, "LibriSpeech: an ASR corpus based on public domain audio books", ICASSP 2015, <https://www.openslr.org/12>. It is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
