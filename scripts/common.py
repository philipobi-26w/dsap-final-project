"""Command-line options and outputs shared by the scripts."""

import argparse
from dataclasses import replace
from pathlib import Path

import pandas as pd
import soundfile as sf

from speakerid.conversations import conversation_table, render
from speakerid.data import fetch_vctk
from speakerid.protocol import EMBEDDING_METHODS, ExperimentConfig, Recordings


def add_data_arguments(parser: argparse.ArgumentParser) -> None:
    """The corpus, the speaker draw and the conversations."""
    defaults = ExperimentConfig()
    parser.add_argument("--root", type=Path, default=defaults.data.root)
    parser.add_argument(
        "--download",
        action="store_true",
        help="download and unpack VCTK 0.92 (11.7 GB) into --root if missing",
    )
    parser.add_argument("--mic", choices=["mic1", "mic2"], default=defaults.data.mic)
    parser.add_argument(
        "--seed",
        type=int,
        default=defaults.data.seed,
        help="seed of the speaker draw, the file subsample and the conversations",
    )
    parser.add_argument(
        "--n-conversations", type=int, default=defaults.conversations.n_conversations
    )
    parser.add_argument(
        "--speakers-per-conversation",
        type=int,
        default=defaults.conversations.speakers_per_conversation,
    )
    parser.add_argument("--cache-dir", type=Path, default=defaults.cache_dir)


def add_training_arguments(parser: argparse.ArgumentParser) -> None:
    """Pretraining data and the run folder (train.py, compare.py)."""
    defaults = ExperimentConfig()
    parser.add_argument(
        "--background-files-per-speaker",
        type=int,
        default=defaults.data.background_files_per_speaker,
        help="max utterances per background speaker for pretraining",
    )
    parser.add_argument("--output-dir", type=Path, default=defaults.output_dir)


def add_grid_arguments(parser: argparse.ArgumentParser) -> None:
    """The methods and window lengths compare.py trains a model for."""
    defaults = ExperimentConfig().tuning
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=EMBEDDING_METHODS,
        default=list(defaults.methods),
    )
    parser.add_argument(
        "--window-s",
        nargs="+",
        type=float,
        default=list(defaults.window_s),
        help="embedding window lengths in seconds",
    )


def add_enrolment_arguments(parser: argparse.ArgumentParser, *, tune: bool) -> None:
    """``--enrolment``: naming enrolled speakers, tuned on dev (``tune``) or
    scored."""
    defaults = ExperimentConfig().enrolment
    parser.add_argument(
        "--enrolment",
        action="store_true",
        help=(
            "also tune the naming thresholds of enrolled speakers on dev"
            if tune
            else "also score how well enrolled speakers are named"
        ),
    )
    parser.add_argument(
        "--n-enrolled",
        nargs="+",
        type=int,
        default=list(defaults.n_enrolled),
        help="numbers of each group's speakers to enrol (nested sets)",
    )
    parser.add_argument(
        "--enrolment-utterances",
        type=int,
        default=defaults.utterances_per_speaker,
        help="held-out utterances (about 3 s each) per enrolled speaker",
    )


def experiment_config(args: argparse.Namespace) -> ExperimentConfig:
    """The config of the options above (those the parser has); downloads VCTK
    first with ``--download``."""
    defaults = ExperimentConfig()
    config = replace(
        defaults,
        data=replace(
            defaults.data,
            root=args.root,
            mic=args.mic,
            background_files_per_speaker=getattr(
                args,
                "background_files_per_speaker",
                defaults.data.background_files_per_speaker,
            ),
            seed=args.seed,
        ),
        conversations=replace(
            defaults.conversations,
            n_conversations=args.n_conversations,
            speakers_per_conversation=args.speakers_per_conversation,
            seed=args.seed,
        ),
        output_dir=getattr(args, "output_dir", defaults.output_dir),
        cache_dir=args.cache_dir,
    )
    if hasattr(args, "methods"):
        config = replace(
            config,
            tuning=replace(
                config.tuning,
                methods=tuple(args.methods),
                window_s=tuple(args.window_s),
            ),
        )
    if hasattr(args, "n_enrolled"):
        config = replace(
            config,
            enrolment=replace(
                config.enrolment,
                n_enrolled=tuple(args.n_enrolled),
                utterances_per_speaker=args.enrolment_utterances,
            ),
        )
    if args.download:
        fetch_vctk(config.data)
    return config


def save_conversations(groups: dict[str, Recordings], path: Path) -> None:
    """The layout of every group's conversations, in one table."""
    tables = [
        conversation_table(r.conversations).assign(group=g) for g, r in groups.items()
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(tables).to_csv(path, index=False)


def save_demo(recordings: Recordings, output_dir: Path, sample_rate: int) -> None:
    """The first conversation rendered, with its true turns, to try
    ``live.py --replay``."""
    demo = recordings.conversations[0]
    output_dir.mkdir(parents=True, exist_ok=True)
    sf.write(
        output_dir / "demo_conversation.wav", render(demo, sample_rate), sample_rate
    )
    conversation_table([demo]).to_csv(output_dir / "demo_conversation.csv", index=False)


def first(table: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """``table`` with ``columns`` moved to the front."""
    return table[[*columns, *(c for c in table.columns if c not in columns)]]


def print_table(title: str, table: pd.DataFrame) -> None:
    with pd.option_context("display.float_format", "{:.3f}".format):
        print(f"\n{title}")
        print(table.to_string(index=False))


def device(name: str | None) -> int | str | None:
    # sounddevice takes an index as int and a name (substring) as str.
    return int(name) if name and name.isdigit() else name
