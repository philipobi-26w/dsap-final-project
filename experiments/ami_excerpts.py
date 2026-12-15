"""Excerpts of real AMI meetings for ``real_mic.py``.

Reads a shard of the Hugging Face copy of the AMI Meeting Corpus
(``diarizers-community/ami``, CC BY 4.0; configs ``ihm`` = headset mix and
``sdm`` = one distant array mic), whole meetings at 16 kHz with speaker
segments. Per meeting it writes a WAV excerpt, its segments as Audacity labels,
and an enrolment recording per speaker taken from outside the excerpt (after
it, or before it if too little is left), so naming is tested on unseen speech
of the same people.

Needs pyarrow, which the project does not depend on:
``uv run --with pyarrow python experiments/ami_excerpts.py data/ami/sdm-test-0.parquet``
"""

import argparse
import io
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf
from numpy.typing import NDArray

OUTPUT_DIR = Path("data/real/ami")
ENROL_S = 15.0
# Solo segments shorter than this are mostly backchannels ("yeah", "mm").
MIN_ENROL_SEGMENT_S = 1.0


def solo_segments(segments: pd.DataFrame) -> pd.DataFrame:
    """Segments no other speaker's segment overlaps."""
    starts = segments["start_s"].to_numpy()
    ends = segments["end_s"].to_numpy()
    speakers = segments["speaker"].to_numpy()
    solo = [
        not np.any((starts < e) & (ends > s) & (speakers != who))
        for s, e, who in zip(starts, ends, speakers, strict=True)
    ]
    return segments[solo]


def enrolment_audio(
    audio: NDArray[np.float32],
    rate: int,
    segments: pd.DataFrame,
    excerpt: tuple[float, float],
) -> dict[str, NDArray[np.float32]]:
    """Up to ENROL_S of each speaker's solo speech outside the excerpt, the
    segments after it first."""
    start, end = excerpt
    solo = solo_segments(segments)
    solo = solo[solo["end_s"] - solo["start_s"] >= MIN_ENROL_SEGMENT_S]
    outside = solo[(solo["start_s"] >= end) | (solo["end_s"] <= start)]
    after_first = outside.assign(before=outside["start_s"] < start).sort_values(
        ["before", "start_s"]
    )
    enrolment = {}
    for speaker, rows in after_first.groupby("speaker", sort=True):
        parts, total = [], 0.0
        for s, e in zip(rows["start_s"], rows["end_s"], strict=True):
            parts.append(audio[round(s * rate) : round(e * rate)])
            total += e - s
            if total >= ENROL_S:
                break
        enrolment[str(speaker)] = np.concatenate(parts)
    return enrolment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shard", type=Path, help="an ihm/ or sdm/ parquet shard")
    parser.add_argument("--start-min", type=float, default=5.0)
    parser.add_argument("--minutes", type=float, default=10.0)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    channel = args.shard.name.split("-")[0]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    shard = pq.ParquetFile(args.shard)
    for group in range(shard.num_row_groups):
        table = shard.read_row_group(group).to_pylist()
        for row in table:
            meeting = Path(row["audio"]["path"]).name.split(".")[0]
            audio, rate = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
            segments = pd.DataFrame(
                {
                    "start_s": row["timestamps_start"],
                    "end_s": row["timestamps_end"],
                    "speaker": row["speakers"],
                }
            )
            duration = len(audio) / rate
            start = min(args.start_min * 60, max(0.0, duration - args.minutes * 60))
            end = min(duration, start + args.minutes * 60)

            name = f"{meeting}-{channel}"
            sf.write(
                args.output_dir / f"{name}.wav",
                audio[round(start * rate) : round(end * rate)],
                rate,
            )
            inside = segments[(segments["end_s"] > start) & (segments["start_s"] < end)]
            labels = pd.DataFrame(
                {
                    "start_s": inside["start_s"].clip(lower=start) - start,
                    "end_s": inside["end_s"].clip(upper=end) - start,
                    "speaker": inside["speaker"],
                }
            )
            labels.to_csv(
                args.output_dir / f"{name}.txt",
                sep="\t",
                header=False,
                index=False,
                float_format="%.3f",
            )
            for speaker, clip in enrolment_audio(
                audio, rate, segments, (start, end)
            ).items():
                folder = args.output_dir / name / "enrolled" / speaker
                folder.mkdir(parents=True, exist_ok=True)
                sf.write(folder / "enrolment.wav", clip, rate)
            print(
                f"{name}: {start / 60:.1f}-{end / 60:.1f} min of {duration / 60:.1f}, "
                f"{inside['speaker'].nunique()} speakers, {len(inside)} segments"
            )


if __name__ == "__main__":
    main()
