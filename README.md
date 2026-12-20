# speakerid

Real-time speaker attribution for the DSAP final project: while a recording runs, the system tells **who is speaking now**, even for people it has never heard. Each new voice becomes *Speaker 1*, *Speaker 2*, …, and you name them after the session ends. A live window shows a colored timeline of turns and each speaker's talk time.

It uses classical DSP and machine learning throughout, with one exception: speech detection is the pretrained [Silero VAD](https://github.com/snakers4/silero-vad) (a small neural network), adopted because it beats the classical energy threshold by a wide margin on noisy audio (`data/experiments/vad`). The frame features start from MathWorks' [Speaker Identification Using Pitch and MFCC](https://www.mathworks.com/help/audio/ug/speaker-identification-using-pitch-and-mfcc.html), extended to the usual speaker-recognition set: 13 MFCCs with deltas and delta-deltas, pitch in semitones with its delta, and the voicing probability (42 numbers per voiced frame). The data comes from the VCTK corpus.

## How it works

1. **Pretraining on background speakers.** About 84 VCTK speakers are used only to learn how voices differ. Whoever appears in the dev and eval conversations is never among them. There are four ways to turn a window of speech into a vector (an "embedding"), compared head to head:
   - `stats`: the mean and standard deviation of the frame features. No speaker-discriminative training, so this answers "do we need pretraining at all?"
   - `lda`: the same statistics, projected by linear discriminant analysis (LDA), which is fitted on the background speakers to separate voices.
   - `ubm`: a 64-component universal background model (UBM), a Gaussian mixture of all background frames. It is MAP-adapted to each window, and the adapted means form a supervector (Reynolds et al. 2000), which is then projected by LDA.
   - `plda`: the `ubm` embedding, length-normalised and scored by probabilistic LDA (PLDA, fitted with [speechbrain](https://speechbrain.github.io/)): the log-likelihood ratio that two windows share a speaker, instead of their cosine similarity.
2. **Streaming.** Audio arrives in blocks of 100 ms.
   - Features come in causal chunks with about 70 ms of look-ahead (the deltas need four frames ahead). The background files go through the same chunks.
   - Every 0.25 s, a step is labelled speech or silence by the Silero VAD, which decides causally on 32 ms audio chunks.
   - In speech, the voiced (pitched) frames of the last 1.5 s are embedded.
3. **Clustering unknown speakers** (`diarization`):
   - **Online (leader-follower):** each step joins the most similar speaker (cosine similarity, or the PLDA score for `plda`). It opens a new speaker once a few consecutive steps (2, 4 or 6, tuned) resemble no known one, and merges two speakers whose centroids become similar (also tuned on or off).
   - **Enrolled speakers:** speakers enrolled beforehand (`enrol.py`, below) are named on the timeline. The clustering itself is unchanged; after every step, each online speaker whose centroid has a cosine similarity of at least the tuned threshold with an enrolment (one to one) takes that name, for all of its steps. Everyone else stays *Speaker k*.
   - **Delayed:** the online clusterer runs as above, but each step is labelled 2 s later (`delay_s`), by the speaker whose centroid by then is most similar to the window centred on the step. The timeline trails the audio by a fixed 2 s; in return, changes of speaker show up without the window's lag and early, shaky decisions are corrected. Delays beyond 2 s did not help further. `live.py --delay [SECONDS]` shows it.
   - **Spectral:** re-clustering after the session ends with spectral clustering ([spectralcluster](https://github.com/wq2012/SpectralCluster), Wang et al. 2018), which picks the number of speakers from the eigengap of the affinity matrix. Each label comes from the window centred on its step, i.e. with look-ahead.
4. **Evaluation on synthetic conversations.** Utterances of unseen speakers are concatenated into turns with pauses. The diarization error rate (DER) is computed on 10 ms frames, without a collar: missed speech + false alarm + speaker confusion, divided by speech time. Clusters are mapped to true speakers one to one. Thresholds and window lengths are tuned on **dev** speakers' conversations, and the results are reported on **eval** speakers' conversations.

The evaluation feeds the rendered conversations through the same streaming code as the live demo, so the reported online numbers are what the demo does.

## Setup

```bash
uv sync
```

## Data: CSTR VCTK Corpus 0.92

Pass `--download` once to fetch the corpus:

```bash
uv run python scripts/compare.py --download
```

This downloads `VCTK-Corpus-0.92.zip` (11.7 GB) from [Edinburgh DataShare](https://datashare.ed.ac.uk/items/30e7453c-9ea8-48b4-8e18-f96d0dc62928) with [pooch](https://www.fatiando.org/pooch/) and checks its MD5. Only the chosen microphone is unpacked into `data/VCTK-Corpus-0.92/`, and the zip is deleted afterwards. If the corpus is already there, the flag does nothing.

To unpack the zip by hand instead (macOS/Linux; it has no top-level folder):

```bash
mkdir -p data/VCTK-Corpus-0.92
unzip VCTK-Corpus-0.92.zip -x '*_mic1.flac' -d data/VCTK-Corpus-0.92
```

`data/` is git-ignored. Never commit audio.

## Running

Three scripts separate learning from testing: `train.py` trains one model, `evaluate.py` tests one model, and `compare.py` does both for a grid of methods and window lengths.

### Train one model

```bash
uv run python scripts/train.py --method plda --window-s 3 --enrolment --output-dir data/runs/plda-3s
```

It draws the speaker groups (`speakers.csv`), extracts and caches the background features in `data/cache/`, fits the embedding on the background speakers, builds 10 dev conversations of 3 speakers and 16 turns (`conversations.csv`), and tunes the online, delayed and spectral settings on them (thresholds, plus confirmation steps and merging for online and delayed). With `--enrolment` it also tunes the naming thresholds of enrolled speakers on dev (see below). The model goes to `model.joblib` (`--model-file model-delayed.joblib` for the one `live.py --delay` loads). Nothing here looks at the eval speakers. The tuning candidates are scored in parallel on all cores.

### Test a model

```bash
uv run python scripts/evaluate.py --model data/runs/plda-3s/model.joblib --enrolment
```

It builds conversations of the model's own eval speakers (stored in the model, so they can't overlap its training speakers; `--group dev` for its dev speakers) and writes `model-eval.csv` next to the model: DER, missed / false alarm / confusion rates and the mean speaker-count error per mode. `--enrolment` adds `model-eval-enrolment.csv` (naming, see below), and the eval group also gets `demo_conversation.wav` + `.csv`, one conversation and its true turns, for trying `live.py --replay`. Nothing is tuned here.

### Compare methods and windows

```bash
uv run python scripts/compare.py --output-dir data/runs/default
```

For every method (`--methods`) and window length (`--window-s`), it trains a model as `train.py` does (sharing the background features and the UBM) and tests it on dev and eval as `evaluate.py` does. It writes:

- `dev.csv`, `eval.csv`: one row per method, window length and mode.
- `model.joblib`: the model with the lowest online dev DER, which `live.py` loads.
- `model-delayed.joblib`: the one with the lowest delayed dev DER (it may use another method and window), which `live.py --delay` loads.
- `speakers.csv`, `conversations.csv`, `demo_conversation.wav` + `.csv` as above.

Use `--speakers-per-conversation` and `--n-conversations` to vary the task.

### Measure what enrolment brings

```bash
uv run python scripts/compare.py --enrolment --output-dir data/runs/default
```

With `--enrolment`, this enrols 4, 8 or all 12 speakers of each group (`--n-enrolled`, drawn from 5 random orders) from 10 of their utterances that no conversation uses (`--enrolment-utterances`). Conversations then mix enrolled and unknown voices. Enrolment does not change the clustering or the DER. Training tunes the naming threshold on dev, pooled over all enrolled sets: the one naming the most enrolled speech correctly among those that name at most 5 % of unknown speech wrongly. It is stored in every model, so the saved ones name enrolled speakers in `live.py`. Results for both groups go to `enrolment.csv`:

- `identification_accuracy`: the share of enrolled speakers' speech that carries their own name;
- `false_acceptance`: the share of unknown speakers' speech wrongly given an enrolled name.

Result (eval, 4 enrolled): with the delayed model (`plda`, 3 s) 94 % of enrolled speech gets the right name, while 4.5 % of unknown speech gets a wrong one (`ubm` at 1.5 s: 89 % / 6 %). With 8 enrolled the wrong names rise to 12 % (18 %): the threshold tuned on 12 dev speakers does not always transfer. Online, names come later (about 54 % right with the online model). See the guide's enrolment section.

### Enrol yourself

```bash
uv run python scripts/enrol.py Alice --record 30                 # 30 s from the microphone
uv run python scripts/enrol.py Bob --files bob1.wav bob2.wav     # recordings of Bob alone
```

The audio is stored in `<run-dir>/enrolled/<name>/`, so enrolling again adds to it. It is embedded with the run's model when `live.py` starts, so enrolments survive a new `compare.py` or `train.py`. Read or talk for at least 10–30 s, with the microphone you will use for the session. `live.py` recognises enrolled speakers by name (`--no-enrolled` to ignore them); the naming prompt at the end only asks about the others.

### Live demo

```bash
uv run python scripts/live.py --run-dir data/runs/default            # microphone
uv run python scripts/live.py --replay data/runs/default/demo_conversation.wav
```

The window shows a timeline per speaker, who is speaking now, and talk time, share and turn counts.

With `--delay`, labels appear 2 s late (or `--delay 5` for 5 s) but are assigned with the speakers as known by then, so they switch at the right moment after a change of speaker (the delayed mode, with its own tuned settings).

`--record session.wav` also saves what the microphone hears, so a session can be replayed (`--replay`) or labelled and scored later. `--threshold X` overrides the tuned new-speaker threshold (higher: more speakers; for plda it is a log-likelihood ratio, around −13), in case a real microphone splits or merges speakers.

When you close the window:

1. With `--recluster`, the whole session is re-clustered (spectral) first.
2. The terminal asks for each speaker's name.
3. `segments.csv`, `stats.csv` and `timeline.png` are written to `<run-dir>/sessions/<timestamp>/`.

Use `--device` to pick another input device (see `python -m sounddevice`).

### From Python

```python
from dataclasses import replace
from speakerid.data import split_speakers
from speakerid.protocol import ExperimentConfig
from speakerid.testing import evaluate, load_recordings
from speakerid.training import load_background, train

base = ExperimentConfig()
config = replace(base, embedding=replace(base.embedding, method="ubm", window_s=1.5))
groups = split_speakers(config.data)
model = train(
    config,
    groups,
    background=load_background(config, groups),
    dev=load_recordings(groups.dev, config),
)
evaluate(model, load_recordings(groups.eval, config))  # one row per mode
```

## Project layout

- `src/speakerid/`: the pipeline only, i.e. its stages and helpers that compose them. No command-line code.
- `scripts/`: what runs the system: `train.py`, `evaluate.py`, `compare.py`, `enrol.py`, `live.py` (each with `--help`). Their output goes to a run folder, `data/runs/<run>/`.
- `experiments/`: one script per side experiment, run from the project root (`uv run python experiments/<name>.py`). Its results, and a `README.md` with setup and findings, go to `data/experiments/<name>/`, which is tracked.
- `notebooks/`: figures for the guide.
- `docs/guide.tex`, `presentation/`, `report/`, `proposal/`: the guide to the code, the final talk, the report and the initial proposal. `experiments/slide_data.py` and `slide_timeline.py` write the numbers and tables of the talk and the report to `presentation/data/`.

## Package layout (`src/speakerid/`)

| Module | Stage |
|---|---|
| `protocol` | All configs and the data structures passed between stages, with the data flow in its docstring; start here |
| `data` | Downloads VCTK, reads speaker info, draws the background / dev / eval speaker groups, lists utterances, loads audio |
| `features` | MFCCs with deltas, pYIN pitch and voicing, and ZCR per frame: whole files (cached) and `StreamingFeatures` |
| `vad` | Streaming speech detection (Silero) and voiced-frame selection |
| `embedding` | Background normalisation, UBM, window statistics / supervectors, LDA, PLDA |
| `streaming` | `StepEmbedder` (frames to one embedding per step) and `Diarizer` (audio to timeline) |
| `diarization` | Online, delayed and spectral clustering, naming of enrolled speakers, spans and talk-time statistics |
| `enrolment` | Enrolled speakers: held-out utterances, centroids from recordings, the `enrolled/` folder of a run |
| `conversations` | Synthetic conversations: building, rendering, streamed features, frame ground truth |
| `evaluation` | DER with the optimal speaker mapping; identification accuracy and false acceptance of enrolled names |
| `training` | Trains one model: fits the embedding on background speakers, tunes its clustering and naming thresholds on dev; saves and loads models |
| `testing` | Tests a trained model on a group's conversations: DER per mode, naming of enrolled speakers |
| `live` | Microphone / replay input, the live matplotlib window, re-clustering and export |

`docs/guide.tex` is a guide to the code, from the big picture to the details of every stage. Its figures are in `docs/figures/`. Build it from the project root with Docker (no local TeX needed):

```bash
docker run --rm -v "$PWD:/w" -w /w/docs texlive/texlive:latest latexmk -interaction=nonstopmode -auxdir=aux -pdf
```

## Deviations from the MathWorks example

- **Task:** open-set speaker attribution in a stream, instead of identifying the single, enrolled speaker of a file. No classifier is trained on the test speakers.
- **Corpus:** VCTK (mic2 by default) instead of Common Voice. p280 and p315 have no mic2 audio and are skipped.
- **Sample rate and hop:** 16 kHz with a 10 ms hop instead of 48 kHz with a 5 ms hop. The frames are still 30 ms periodic Hamming windows.
- **Features:** 13 MFCCs from 40 mel bands (plain log) as MathWorks uses — a sweep found 20 equally good and 30 or 40 clearly worse for the UBM embeddings (`data/experiments/feature-count-v3`) — plus their deltas and delta-deltas (`librosa.feature.delta`, width 9); pitch in semitones instead of Hz (voices differ by ratios), its delta, and pYIN's voicing probability. librosa's MFCCs and pYIN pitch (50–400 Hz) differ numerically from MATLAB's. In the stream, pYIN runs on 0.1 s chunks with 0.25 s of left context.
- **VAD:** split in two, as MathWorks does. Speech vs silence is the pretrained Silero VAD on 32 ms chunks (the one neural model in the pipeline): on degraded audio it cut mean DER from 0.66 to 0.44 against an energy threshold over a running noise floor (`data/experiments/vad`). The embedded frames are the voiced ones: ZCR < 0.2, a valid pitch, and (in the stream) Silero speech, with no energy condition.
- **Conversations are simulated:** the pauses are digital silence, turns never overlap, and each speaker was recorded in one studio session. Real recordings are harder; record and label some to check.

## Licence and attribution

The VCTK data comes from Christophe Veaux, Junichi Yamagishi and Kirsten MacDonald, *CSTR VCTK Corpus: English Multi-speaker Corpus for CSTR Voice Cloning Toolkit* (version 0.92), University of Edinburgh, CSTR, 2019, <https://doi.org/10.7488/ds/2645>. It is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
