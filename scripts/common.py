"""Command-line options shared by the scripts."""

import argparse
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from speakerid.data import fetch_vctk
from speakerid.protocol import EMBEDDING_METHODS, ExperimentConfig


def add_experiment_arguments(
    parser: argparse.ArgumentParser,
    *,
    methods: Sequence[str],
    window_s: Sequence[float],
) -> None:
    defaults = ExperimentConfig()
    parser.add_argument("--root", type=Path, default=defaults.data.root)
    parser.add_argument(
        "--download",
        action="store_true",
        help="download and unpack VCTK 0.92 (11.7 GB) into --root if missing",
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
        help="max utterances per background speaker for pretraining",
    )
    parser.add_argument(
        "--n-conversations", type=int, default=defaults.conversations.n_conversations
    )
    parser.add_argument(
        "--speakers-per-conversation",
        type=int,
        default=defaults.conversations.speakers_per_conversation,
    )
    parser.add_argument("--output-dir", type=Path, default=defaults.output_dir)
    parser.add_argument("--cache-dir", type=Path, default=defaults.cache_dir)


def experiment_config(args: argparse.Namespace) -> ExperimentConfig:
    """The config of ``add_experiment_arguments``' options; downloads VCTK
    first with ``--download``."""
    defaults = ExperimentConfig()
    config = replace(
        defaults,
        data=replace(
            defaults.data,
            root=args.root,
            mic=args.mic,
            background_files_per_speaker=args.background_files_per_speaker,
            seed=args.seed,
        ),
        conversations=replace(
            defaults.conversations,
            n_conversations=args.n_conversations,
            speakers_per_conversation=args.speakers_per_conversation,
            seed=args.seed,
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
    return config


def device(name: str | None) -> int | str | None:
    # sounddevice takes an index as int and a name (substring) as str.
    return int(name) if name and name.isdigit() else name
