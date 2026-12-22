"""How much of the DER comes from the reference calling gaps speech?

The reference marks every trimmed utterance as speech throughout, gaps between
words included. Here its labels are also zeroed wherever a second, independent
VAD (pyannote, see ``pyannote_masks.py``) hears no speech, and the saved
``default-plda`` model, unchanged, is scored against both references, with its
saved clustering thresholds and with thresholds retuned on dev.
"""

import subprocess
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from numpy.typing import NDArray

from speakerid.protocol import MODES, ExperimentConfig, Recordings, VadConfig
from speakerid.testing import embed_recordings, load_recordings, score_mode
from speakerid.training import load_model, tune_clustering
from speakerid.vad import SileroVad

RUN_DIR = Path("data/runs/default-plda")
RESULTS_DIR = Path("data/experiments/vad-reference")
WAV_DIR = Path("data/cache/vad-reference")
GROUPS = ("dev", "eval")


def pyannote_speech(
    segments: pd.DataFrame, name: str, n_frames: int, hop_s: float
) -> NDArray[np.bool_]:
    centres = np.arange(n_frames) * hop_s
    speech = np.zeros(n_frames, dtype=bool)
    for row in segments[segments["file"] == name].itertuples():
        speech |= (centres >= row.start_s) & (centres < row.end_s)
    return speech


def silero_speech(
    recordings: Recordings, index: int, vad: VadConfig, config: ExperimentConfig
) -> NDArray[np.bool_]:
    silero = SileroVad(vad, config.features)
    silero.push_audio(recordings.audio[index])
    silero.finish()
    return silero.masks(recordings.frames[index]).speech


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    WAV_DIR.mkdir(parents=True, exist_ok=True)
    model = load_model(RUN_DIR)
    config = replace(
        ExperimentConfig(),
        features=model.features,
        vad=model.vad,
        clustering=model.clustering,
    )
    hop_s = model.features.hop_s

    recordings = {g: load_recordings(getattr(model.groups, g), config) for g in GROUPS}
    for group, r in recordings.items():
        for i, audio in enumerate(r.audio):
            sf.write(
                WAV_DIR / f"{group}-{i:02d}.wav",
                audio,
                model.features.sample_rate,
                subtype="FLOAT",
            )
    segments_csv = RESULTS_DIR / "segments.csv"
    if not segments_csv.exists():
        subprocess.run(
            [
                *("uv", "run", "--with", "pyannote.audio>=4"),
                *("experiments/pyannote_masks.py", WAV_DIR, segments_csv),
            ],
            check=True,
        )
    segments = pd.read_csv(segments_csv)

    references = {"original": recordings, "pyannote": {}}
    mask_rows = []
    for group, r in recordings.items():
        masks = [
            pyannote_speech(segments, f"{group}-{i:02d}", len(t), hop_s)
            for i, t in enumerate(r.truth)
        ]
        references["pyannote"][group] = replace(
            r,
            truth=tuple(
                np.where(m, t, "") for m, t in zip(masks, r.truth, strict=True)
            ),
        )
        talk = np.concatenate(r.truth) != ""
        pyannote = np.concatenate(masks)
        silero = np.concatenate(
            [silero_speech(r, i, model.vad, config) for i in range(len(masks))]
        )
        mask_rows.append(
            {
                "group": group,
                "talk_removed_by_pyannote": float(np.mean(~pyannote[talk])),
                "talk_missed_by_silero": float(np.mean(~silero[talk])),
                "frame_agreement": float(np.mean(pyannote == silero)),
            }
        )
    pd.DataFrame(mask_rows).to_csv(RESULTS_DIR / "masks.csv", index=False)
    print(pd.DataFrame(mask_rows).to_string(index=False), flush=True)

    steps = {
        g: embed_recordings(r, model.embedder, features=model.features, vad=model.vad)
        for g, r in recordings.items()
    }
    rows = []
    for reference, scored in references.items():
        clusterings = {
            "saved": model.clustering,
            "retuned": tune_clustering(
                model.embedder, steps["dev"], scored["dev"], config
            ),
        }
        for (thresholds, clustering), mode in product(clusterings.items(), MODES):
            rows.append(
                {"reference": reference, "thresholds": thresholds, "mode": mode}
                | score_mode(
                    mode,
                    model.embedder,
                    steps["eval"],
                    scored["eval"],
                    clustering,
                    hop_s=hop_s,
                )
            )
        pd.DataFrame(rows).to_csv(RESULTS_DIR / "der.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False, float_format="{:.3f}".format))


if __name__ == "__main__":
    main()
