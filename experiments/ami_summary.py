"""Pool ``real_mic.py``'s per-excerpt AMI results into ``ami.csv``: DER parts
frame-weighted per channel x model x mode, the mean speaker-count error and
naming accuracy, and as a reference the confusion of labelling all speech as
one speaker (one minus the dominant speaker's share)."""

from pathlib import Path

import numpy as np
import pandas as pd
from real_mic import RESULTS_DIR, label_truth, read_labels

EXCERPTS_DIR = Path("data/real/ami")
FRAMES = ["speech_frames", "missed_frames", "false_alarm_frames", "confusion_frames"]


def one_speaker_confusion(labels: Path) -> tuple[int, int]:
    """(scored speech frames, frames of the dominant speaker)."""
    truth, overlap = label_truth(read_labels(labels), 100 * 60 * 60, hop_s=0.01)
    speech = truth[~overlap & (truth != "")]
    counts = pd.Series(speech).value_counts()
    return int(counts.sum()), int(counts.iloc[0])


def main() -> None:
    results = pd.concat(
        pd.read_csv(p)
        for c in ("ihm", "sdm")
        for p in sorted(RESULTS_DIR.glob(f"*-{c}.csv"))
    )
    results["channel"] = results["recording"].str.rsplit("-", n=1).str[1]
    groups = results.groupby(["channel", "model", "mode"])
    frames = groups[FRAMES].sum()
    pooled = pd.DataFrame(
        {
            "excerpts": groups.size(),
            "der": frames[FRAMES[1:]].sum(axis=1) / frames["speech_frames"],
            "missed": frames["missed_frames"] / frames["speech_frames"],
            "false_alarm": frames["false_alarm_frames"] / frames["speech_frames"],
            "confusion": frames["confusion_frames"] / frames["speech_frames"],
            "speaker_count_error": groups["speaker_count_error"].mean(),
            "predicted_speakers": groups["predicted_speakers"].mean(),
        }
    )
    named = groups[["enrolled_frames", "enrolled_correct_frames"]].sum()
    pooled["identification_accuracy"] = named["enrolled_correct_frames"] / named[
        "enrolled_frames"
    ].replace(0, np.nan)

    speech, dominant = np.sum(
        [one_speaker_confusion(p) for p in sorted(EXCERPTS_DIR.glob("*-ihm.txt"))],
        axis=0,
    )
    pooled["one_speaker_confusion"] = 1 - dominant / speech
    pooled.reset_index().to_csv(RESULTS_DIR / "ami.csv", index=False)
    print(pooled.round(3).to_string())


if __name__ == "__main__":
    main()
