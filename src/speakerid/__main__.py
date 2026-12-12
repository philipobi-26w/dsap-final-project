"""Speaker attribution for unknown speakers: ``python -m speakerid --help``.

``evaluate`` pretrains on background speakers, tunes on dev conversations,
reports the DER on eval conversations and saves the best model; ``live`` runs
that model on the microphone or on a WAV file replayed in real time.
``enrol`` adds a known speaker for ``live``; ``evaluate-enrolment`` measures
how much enrolment helps."""

import argparse
import os
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import pandas as pd

from speakerid.data import fetch_librispeech, fetch_vctk, load_audio
from speakerid.enrolment import load_enrolled, save_enrolment
from speakerid.experiment import (
    ENROLMENT_FILE,
    load_model,
    run_diarization,
    run_enrolment,
    save_enrolment_result,
    save_result,
)
from speakerid.protocol import EMBEDDING_METHODS, ExperimentConfig

# Less enrolled speech than this gives a noisy centroid.
MIN_ENROLMENT_S = 10.0


def _config(args: argparse.Namespace) -> ExperimentConfig:
    defaults = ExperimentConfig()
    config = replace(
        defaults,
        data=replace(
            defaults.data,
            root=args.root,
            mic=args.mic,
            background_files_per_speaker=args.background_files_per_speaker,
            background=args.background,
            librispeech_root=args.librispeech_root,
            librispeech_files_per_speaker=args.librispeech_files_per_speaker,
            seed=args.seed,
        ),
        conversations=replace(
            defaults.conversations,
            n_conversations=args.n_conversations,
            speakers_per_conversation=args.speakers_per_conversation,
            seed=args.seed,
        ),
        embedding=replace(
            defaults.embedding,
            cmn_prior_s=args.cmn_prior_s,
            warp_s=args.warp_s,
            change_penalty=args.change_penalty,
        ),
        tuning=replace(
            defaults.tuning,
            methods=tuple(args.methods),
            window_s=tuple(args.window_s),
        ),
        output_dir=args.output_dir,
        cache_dir=args.cache_dir,
    )
    if args.download:
        fetch_vctk(config.data)
        if config.data.background != "vctk":
            fetch_librispeech(config.data)
    return config


def _evaluate(args: argparse.Namespace) -> None:
    config = _config(args)
    result = run_diarization(config)
    save_result(result, config.output_dir)
    with pd.option_context("display.float_format", "{:.3f}".format):
        print("\nEval conversations (thresholds tuned on dev):")
        print(result.eval.to_string(index=False))
    print(f"\nResults and model written to {config.output_dir}")


def _evaluate_enrolment(args: argparse.Namespace) -> None:
    config = _config(args)
    config = replace(
        config,
        enrolment=replace(
            config.enrolment,
            n_enrolled=tuple(args.n_enrolled),
            utterances_per_speaker=args.enrolment_utterances,
        ),
    )
    table, tuned = run_enrolment(config)
    save_enrolment_result(table, tuned, config)
    with pd.option_context("display.float_format", "{:.3f}".format):
        print("\nEval conversations (settings tuned on dev):")
        print(table[table["group"] == "eval"].to_string(index=False))
    print(f"\nResults written to {config.output_dir / ENROLMENT_FILE}")


def _enrol(args: argparse.Namespace) -> None:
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
            device=_device(args.device),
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


def _device(device: str | None) -> int | str | None:
    # sounddevice takes an index as int and a name (substring) as str.
    return int(device) if device and device.isdigit() else device


def _live(args: argparse.Namespace) -> None:
    # Imported here: evaluate needs neither matplotlib's GUI nor PortAudio.
    from speakerid.live import run_live

    model = load_model(args.run_dir)
    enrolled = () if args.no_enrolled else load_enrolled(args.run_dir, model)
    if enrolled:
        print("Enrolled: " + ", ".join(e.name for e in enrolled))
    run_live(
        model,
        replay=args.replay,
        output_dir=args.run_dir / "sessions",
        recluster=args.recluster,
        delayed=args.delay,
        enrolled=enrolled,
        device=_device(args.device),
    )


def _add_experiment_arguments(
    parser: argparse.ArgumentParser,
    defaults: ExperimentConfig,
    *,
    methods: Sequence[str],
    window_s: Sequence[float],
) -> None:
    parser.add_argument("--root", type=Path, default=defaults.data.root)
    parser.add_argument(
        "--download",
        action="store_true",
        help="download and unpack VCTK 0.92 (11.7 GB) into --root and, unless "
        "--background is vctk, LibriSpeech train-clean-100 (6.3 GB) into "
        "--librispeech-root, if missing",
    )
    parser.add_argument("--mic", choices=["mic1", "mic2"], default=defaults.data.mic)
    parser.add_argument("--seed", type=int, default=defaults.data.seed)
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=EMBEDDING_METHODS,
        default=list(methods),
    )
    parser.add_argument(
        "--window-s",
        nargs="+",
        type=float,
        default=list(window_s),
        help="embedding window lengths in seconds to search on dev",
    )
    parser.add_argument(
        "--background-files-per-speaker",
        type=int,
        default=defaults.data.background_files_per_speaker,
        help="max utterances per VCTK background speaker for pretraining",
    )
    parser.add_argument(
        "--background",
        choices=["vctk", "librispeech", "both"],
        default=defaults.data.background,
        help="corpus of the background speakers (dev and eval are always VCTK)",
    )
    parser.add_argument(
        "--librispeech-root", type=Path, default=defaults.data.librispeech_root
    )
    parser.add_argument(
        "--librispeech-files-per-speaker",
        type=int,
        default=defaults.data.librispeech_files_per_speaker,
        help="max utterances per LibriSpeech background speaker (spread over chapters)",
    )
    parser.add_argument(
        "--n-conversations", type=int, default=defaults.conversations.n_conversations
    )
    parser.add_argument(
        "--speakers-per-conversation",
        type=int,
        default=defaults.conversations.speakers_per_conversation,
    )
    parser.add_argument(
        "--cmn-prior-s",
        type=float,
        default=defaults.embedding.cmn_prior_s,
        help="subtract the running session mean (channel normalisation) with a "
        "prior worth this many seconds of speech; off by default",
    )
    parser.add_argument(
        "--warp-s",
        type=float,
        default=defaults.embedding.warp_s,
        help="feature warping over this many seconds of voiced frames, instead "
        "of --cmn-prior-s; off by default",
    )
    parser.add_argument(
        "--change-penalty",
        type=float,
        default=defaults.embedding.change_penalty,
        help="detect speaker changes with this BIC penalty (around 1) and restart "
        "the embedding window there; off by default",
    )
    parser.add_argument("--output-dir", type=Path, default=defaults.output_dir)
    parser.add_argument("--cache-dir", type=Path, default=defaults.cache_dir)


def _restart_with_jit() -> None:
    """Restarts the interpreter once with CPython's experimental JIT switched
    on, if it is built in: it can only be enabled at start-up, through the
    PYTHON_JIT environment variable. Set PYTHON_JIT=0 to run without it."""
    jit = getattr(sys, "_jit", None)
    if jit is None or not jit.is_available() or "PYTHON_JIT" in os.environ:
        return
    os.execve(
        sys.executable,
        [sys.executable, *sys.orig_argv[1:]],
        os.environ | {"PYTHON_JIT": "1"},
    )


def main() -> None:
    _restart_with_jit()
    defaults = ExperimentConfig()
    parser = argparse.ArgumentParser(prog="speakerid", description=__doc__)
    commands = parser.add_subparsers(required=True)

    evaluate = commands.add_parser("evaluate", help="pretrain, tune and evaluate")
    evaluate.set_defaults(run=_evaluate)
    _add_experiment_arguments(
        evaluate,
        defaults,
        methods=defaults.tuning.methods,
        window_s=defaults.tuning.window_s,
    )

    enrolment = commands.add_parser(
        "evaluate-enrolment",
        help="measure how much enrolling known speakers helps online",
    )
    enrolment.set_defaults(run=_evaluate_enrolment)
    _add_experiment_arguments(
        enrolment, defaults, methods=("ubm", "plda"), window_s=(1.5,)
    )
    enrolment.add_argument(
        "--n-enrolled",
        nargs="+",
        type=int,
        default=list(defaults.enrolment.n_enrolled),
        help="numbers of each group's speakers to enrol (nested sets)",
    )
    enrolment.add_argument(
        "--enrolment-utterances",
        type=int,
        default=defaults.enrolment.utterances_per_speaker,
        help="held-out utterances (about 3 s each) per enrolled speaker",
    )

    enrol = commands.add_parser(
        "enrol", help="enrol a known speaker for the live demo of a run"
    )
    enrol.set_defaults(run=_enrol)
    enrol.add_argument("name", help="the speaker's name, shown on the timeline")
    enrol.add_argument("--run-dir", type=Path, default=defaults.output_dir)
    source = enrol.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--record", type=float, metavar="SECONDS", help="record from the microphone"
    )
    source.add_argument(
        "--files", nargs="+", type=Path, help="audio files of the speaker alone"
    )
    enrol.add_argument("--device", help="input device name or index (default mic)")

    live = commands.add_parser("live", help="run the saved model on live audio")
    live.set_defaults(run=_live)
    live.add_argument("--run-dir", type=Path, default=defaults.output_dir)
    source = live.add_mutually_exclusive_group()
    source.add_argument(
        "--replay", type=Path, help="replay a WAV file in real time instead of the mic"
    )
    source.add_argument("--device", help="input device name or index (default mic)")
    live.add_argument(
        "--delay",
        action="store_true",
        help="delayed mode: show each label about 0.5 s late, which removes much "
        "of the lag after a change of speaker",
    )
    live.add_argument(
        "--no-enrolled",
        action="store_true",
        help="ignore the speakers enrolled with `enrol` in --run-dir",
    )
    live.add_argument(
        "--recluster",
        action="store_true",
        help="re-cluster the whole session offline before naming and export",
    )

    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
