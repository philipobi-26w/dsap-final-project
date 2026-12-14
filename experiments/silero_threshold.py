"""What does the Silero speech threshold trade?

The pinned model (``--run-dir``'s ``model.joblib``: plda, 1.5 s) with Silero's
speech-on probability swept (speech ends ``HYSTERESIS`` below it). Missed
speech is the largest DER part on clean audio, so a lower threshold might buy
recall for a little false alarm. For each threshold the clustering is tuned
on clean dev conversations (as the saved model was) and scored on eval, clean
and with ESC-50 noise at 15 dB (audio_quality's test condition).
"""

import argparse
from dataclasses import replace
from itertools import product
from pathlib import Path

import pandas as pd
from audio_quality import CONDITIONS, TEST_FOLDS, degraded

from speakerid.augment import esc50_clips
from speakerid.protocol import MODES, AugmentConfig, ExperimentConfig, NoisePool
from speakerid.testing import embed_recordings, load_recordings, score_mode
from speakerid.training import load_model, tune_clustering

RESULTS_DIR = Path("data/experiments/silero-threshold")
SPEECH_ON = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7)
HYSTERESIS = 0.15
TEST_CONDITIONS = ("clean", "noise-15")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=ExperimentConfig().output_dir)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    args.results_dir.mkdir(parents=True, exist_ok=True)

    model = load_model(args.run_dir)
    config = replace(ExperimentConfig(), features=model.features, vad=model.vad)
    hop_s = model.features.hop_s
    pool = NoisePool(esc50_clips(AugmentConfig().esc50_root, TEST_FOLDS))
    recordings = {}
    for group in ("dev", "eval"):
        clean = load_recordings(getattr(model.groups, group), config)
        for condition in TEST_CONDITIONS:
            recordings[group, condition] = degraded(
                clean, CONDITIONS[condition], pool, config, with_audio=True
            )

    rows = []
    for speech_on in SPEECH_ON:
        vad = replace(model.vad, speech_on=speech_on, speech_off=speech_on - HYSTERESIS)
        steps = {
            key: embed_recordings(r, model.embedder, features=model.features, vad=vad)
            for key, r in recordings.items()
        }
        clustering = tune_clustering(
            model.embedder, steps["dev", "clean"], recordings["dev", "clean"], config
        )
        for (group, condition), mode in product(recordings, MODES):
            rows.append(
                {
                    "speech_on": speech_on,
                    "speech_off": vad.speech_off,
                    "group": group,
                    "condition": condition,
                    "mode": mode,
                }
                | score_mode(
                    mode,
                    model.embedder,
                    steps[group, condition],
                    recordings[group, condition],
                    clustering,
                    hop_s=hop_s,
                )
            )
        table = pd.DataFrame(rows)
        table.to_csv(args.results_dir / "der.csv", index=False)
        now = table[(table["speech_on"] == speech_on) & (table["group"] == "eval")]
        print(
            f"speech_on {speech_on:g}, eval:\n"
            + now.pivot_table(
                index="condition",
                columns="mode",
                values=["der", "missed", "false_alarm"],
                sort=False,
            ).to_string(float_format="{:.3f}".format),
            flush=True,
        )


if __name__ == "__main__":
    main()
