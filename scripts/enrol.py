"""Enrol a known speaker for live.py: record them from the microphone or take
recordings of them alone, stored in the run's enrolled/ folder."""

import argparse
from pathlib import Path

from common import device

from speakerid.data import load_audio
from speakerid.enrolment import load_enrolled, save_enrolment
from speakerid.protocol import ExperimentConfig
from speakerid.training import load_model

# Less enrolled speech than this gives a noisy centroid.
MIN_ENROLMENT_S = 10.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", help="the speaker's name, shown on the timeline")
    parser.add_argument("--run-dir", type=Path, default=ExperimentConfig().output_dir)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--record", type=float, metavar="SECONDS", help="record from the microphone"
    )
    source.add_argument(
        "--files", nargs="+", type=Path, help="audio files of the speaker alone"
    )
    parser.add_argument("--device", help="input device name or index (default mic)")
    args = parser.parse_args()

    model = load_model(args.run_dir)
    rate = model.features.sample_rate
    if args.record is not None:
        import sounddevice as sd  # only recording needs PortAudio

        input(f"Press Enter, then speak for {args.record:.0f} s ...")
        audio = sd.rec(
            round(args.record * rate),
            samplerate=rate,
            channels=1,
            dtype="float32",
            device=device(args.device),
        )
        sd.wait()
        recordings = [audio[:, 0]]
    else:
        recordings = [load_audio(path, sample_rate=rate) for path in args.files]
    paths = [save_enrolment(args.run_dir, args.name, a, rate) for a in recordings]
    speaker = next(s for s in load_enrolled(args.run_dir, model) if s.name == args.name)
    speech_s = speaker.n_steps * model.embedder.config.step_s
    print(f"Enrolled {args.name}: {speech_s:.0f} s of speech in total")
    print("\n".join(f"  {p}" for p in paths))
    if speech_s < MIN_ENROLMENT_S:
        print(f"Less than {MIN_ENROLMENT_S:.0f} s of speech; enrol some more.")


if __name__ == "__main__":
    main()
