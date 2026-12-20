"""Excerpts of real AMI meetings for ``ami_eval.py``.

Reads a shard of the Hugging Face copy of the AMI Meeting Corpus
(``diarizers-community/ami``, CC BY 4.0; configs ``ihm`` = headset mix and
``sdm`` = one distant array mic), whole meetings at 16 kHz with speaker
segments. Per meeting it writes a WAV excerpt and its segments as Audacity labels.

Needs pyarrow, which the project does not depend on:
``uv run --with pyarrow python experiments/ami_excerpts.py data/ami/sdm-test-0.parquet``
"""

import argparse
import io
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf

OUTPUT_DIR = Path("data/real/ami")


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
            print(
                f"{name}: {start / 60:.1f}-{end / 60:.1f} min of {duration / 60:.1f}, "
                f"{inside['speaker'].nunique()} speakers, {len(inside)} segments"
            )


if __name__ == "__main__":
    main()
