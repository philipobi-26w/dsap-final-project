"""Speech segments of every wav in a folder, from pyannote's segmentation model.

pyannote.audio is not a project dependency, so run it on top of the project's
environment (``vad_reference.py`` does):

    uv run --with "pyannote.audio>=4" experiments/pyannote_masks.py WAV_DIR CSV

It needs a Hugging Face login with access to pyannote/segmentation-3.0.
"""

import argparse
from pathlib import Path

import pandas as pd
import soundfile as sf
import torch
from pyannote.audio import Model
from pyannote.audio.pipelines import VoiceActivityDetection


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav_dir", type=Path)
    parser.add_argument("segments", type=Path)
    args = parser.parse_args()

    model = Model.from_pretrained("pyannote/segmentation-3.0")
    if model is None:
        raise SystemExit("no access to pyannote/segmentation-3.0")
    pipeline = VoiceActivityDetection(segmentation=model)
    # No gap filling and no minimum length: the gaps between words are the point.
    pipeline.instantiate({"min_duration_on": 0.0, "min_duration_off": 0.0})

    rows = []
    for path in sorted(args.wav_dir.glob("*.wav")):
        audio, sample_rate = sf.read(path, dtype="float32")
        speech = pipeline(
            {"waveform": torch.from_numpy(audio)[None], "sample_rate": sample_rate}
        )
        rows += [
            {"file": path.stem, "start_s": s.start, "end_s": s.end}
            for s in speech.get_timeline().support()
        ]
        print(path.stem, flush=True)
    pd.DataFrame(rows).to_csv(args.segments, index=False)


if __name__ == "__main__":
    main()
