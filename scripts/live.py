"""Run a saved model on the microphone or on a WAV file replayed in real time.
Close the window to stop; then name the speakers in the terminal, and the
session is exported to the run's sessions/ folder."""

import argparse
import sys
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from common import device

from speakerid.diarization import speaker_stats
from speakerid.enrolment import load_enrolled
from speakerid.live import export, recluster, run_live
from speakerid.protocol import ExperimentConfig
from speakerid.streaming import Diarizer
from speakerid.training import load_model


def ask_names(diarizer: Diarizer) -> dict[int, str]:
    """Names for the speakers that were not enrolled."""
    names = diarizer.names
    if not sys.stdin.isatty():
        return names
    named = diarizer.named()
    for label, default in names.items():
        if label not in named:
            answer = input(f"Name for {default} (Enter keeps it): ").strip()
            names[label] = answer or default
    return names


def main() -> None:
    defaults = ExperimentConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=defaults.output_dir)
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--replay", type=Path, help="replay a WAV file in real time instead of the mic"
    )
    source.add_argument("--device", help="input device name or index (default mic)")
    parser.add_argument(
        "--delay",
        type=float,
        nargs="?",
        const=defaults.clustering.delay_s,
        metavar="SECONDS",
        help="delayed mode: show each label this late (default "
        f"{defaults.clustering.delay_s:g} s), assigned with the speakers as known "
        "by then, which removes much of the lag after a change of speaker",
    )
    parser.add_argument(
        "--no-enrolled",
        action="store_true",
        help="ignore the speakers enrolled with enrol.py in --run-dir",
    )
    parser.add_argument(
        "--recluster",
        action="store_true",
        help="re-cluster the whole session (spectral clustering) before naming "
        "and export",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        help="override the tuned similarity threshold for a new speaker (higher: "
        "more speakers; for plda a log-likelihood ratio, e.g. -13)",
    )
    parser.add_argument(
        "--record", type=Path, metavar="WAV", help="also save the audio to this WAV"
    )
    args = parser.parse_args()

    # The delayed mode has its own model (method and window tuned for it).
    model = load_model(args.run_dir, delayed=args.delay is not None)
    if args.threshold is not None:
        clustering = replace(
            model.clustering,
            online_threshold=args.threshold,
            delayed_threshold=args.threshold,
        )
        model = replace(model, clustering=clustering)
    print(
        f"Model: {model.embedder.config.method} {model.embedder.config.window_s:g} s,"
        f" threshold {model.clustering.online_threshold:g} (online) /"
        f" {model.clustering.delayed_threshold:g} (delayed)"
    )
    enrolled = () if args.no_enrolled else load_enrolled(args.run_dir, model)
    if enrolled:
        print("Enrolled: " + ", ".join(e.name for e in enrolled))
    diarizer = run_live(
        model,
        replay=args.replay,
        delay_s=args.delay,
        enrolled=enrolled,
        device=device(args.device),
        record=args.record,
    )
    if args.recluster:
        recluster(diarizer, model)
    names = ask_names(diarizer)
    session_dir = args.run_dir / "sessions" / datetime.now().strftime("%Y%m%d-%H%M%S")
    export(diarizer, names, session_dir)
    print(f"Session written to {session_dir}")
    print(speaker_stats(diarizer.spans(names)).to_string())


if __name__ == "__main__":
    main()
