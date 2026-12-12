"""Speaker attribution for unknown speakers: ``python -m speakerid --help``.

``evaluate`` pretrains on background speakers, tunes on dev conversations,
reports the DER on eval conversations and saves the best model; ``live`` runs
that model on the microphone or on a WAV file replayed in real time."""

import argparse
import os
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd

from speakerid.data import fetch_librispeech, fetch_vctk
from speakerid.experiment import load_model, run_diarization, save_result
from speakerid.protocol import EMBEDDING_METHODS, ExperimentConfig


def _evaluate(args: argparse.Namespace) -> None:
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
    result = run_diarization(config)
    save_result(result, config.output_dir)
    with pd.option_context("display.float_format", "{:.3f}".format):
        print("\nEval conversations (thresholds tuned on dev):")
        print(result.eval.to_string(index=False))
    print(f"\nResults and model written to {config.output_dir}")


def _live(args: argparse.Namespace) -> None:
    # Imported here: evaluate needs neither matplotlib's GUI nor PortAudio.
    from speakerid.live import run_live

    run_live(
        load_model(args.run_dir),
        replay=args.replay,
        output_dir=args.run_dir / "sessions",
        recluster=args.recluster,
        delayed=args.delay,
        # sounddevice takes an index as int and a name (substring) as str.
        device=int(args.device)
        if args.device and args.device.isdigit()
        else args.device,
    )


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
    evaluate.add_argument("--root", type=Path, default=defaults.data.root)
    evaluate.add_argument(
        "--download",
        action="store_true",
        help="download and unpack VCTK 0.92 (11.7 GB) into --root and, unless "
        "--background is vctk, LibriSpeech train-clean-100 (6.3 GB) into "
        "--librispeech-root, if missing",
    )
    evaluate.add_argument("--mic", choices=["mic1", "mic2"], default=defaults.data.mic)
    evaluate.add_argument("--seed", type=int, default=defaults.data.seed)
    evaluate.add_argument(
        "--methods",
        nargs="+",
        choices=EMBEDDING_METHODS,
        default=list(defaults.tuning.methods),
    )
    evaluate.add_argument(
        "--window-s",
        nargs="+",
        type=float,
        default=list(defaults.tuning.window_s),
        help="embedding window lengths in seconds to search on dev",
    )
    evaluate.add_argument(
        "--background-files-per-speaker",
        type=int,
        default=defaults.data.background_files_per_speaker,
        help="max utterances per VCTK background speaker for pretraining",
    )
    evaluate.add_argument(
        "--background",
        choices=["vctk", "librispeech", "both"],
        default=defaults.data.background,
        help="corpus of the background speakers (dev and eval are always VCTK)",
    )
    evaluate.add_argument(
        "--librispeech-root", type=Path, default=defaults.data.librispeech_root
    )
    evaluate.add_argument(
        "--librispeech-files-per-speaker",
        type=int,
        default=defaults.data.librispeech_files_per_speaker,
        help="max utterances per LibriSpeech background speaker (spread over chapters)",
    )
    evaluate.add_argument(
        "--n-conversations", type=int, default=defaults.conversations.n_conversations
    )
    evaluate.add_argument(
        "--speakers-per-conversation",
        type=int,
        default=defaults.conversations.speakers_per_conversation,
    )
    evaluate.add_argument(
        "--cmn-prior-s",
        type=float,
        default=defaults.embedding.cmn_prior_s,
        help="subtract the running session mean (channel normalisation) with a "
        "prior worth this many seconds of speech; off by default",
    )
    evaluate.add_argument(
        "--warp-s",
        type=float,
        default=defaults.embedding.warp_s,
        help="feature warping over this many seconds of voiced frames, instead "
        "of --cmn-prior-s; off by default",
    )
    evaluate.add_argument(
        "--change-penalty",
        type=float,
        default=defaults.embedding.change_penalty,
        help="detect speaker changes with this BIC penalty (around 1) and restart "
        "the embedding window there; off by default",
    )
    evaluate.add_argument("--output-dir", type=Path, default=defaults.output_dir)
    evaluate.add_argument("--cache-dir", type=Path, default=defaults.cache_dir)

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
        "--recluster",
        action="store_true",
        help="re-cluster the whole session offline before naming and export",
    )

    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
