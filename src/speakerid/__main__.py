"""Run one experiment from the command line: ``python -m speakerid --help``."""

import argparse
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

import pandas as pd

from speakerid.data import fetch_vctk
from speakerid.experiment import (
    conversation_summary_table,
    decoder_params_table,
    run_conversation_experiment,
    run_experiment,
    save_conversation_result,
    save_result,
    summary_table,
)
from speakerid.protocol import CLASSIFIERS, ClassifierName, DataConfig, ExperimentConfig

type Task = Literal["files", "conversations"]


@dataclass(frozen=True)
class Invocation:
    config: ExperimentConfig
    classifiers: list[ClassifierName]
    task: Task
    download: bool


def parse_args() -> Invocation:
    defaults = ExperimentConfig()
    parser = argparse.ArgumentParser(prog="speakerid", description=__doc__)
    parser.add_argument(
        "--task",
        choices=["files", "conversations"],
        default="files",
        help="identify single files, or label who speaks when in synthetic "
        "conversations built from the test files",
    )
    parser.add_argument("--root", type=Path, default=defaults.data.root)
    parser.add_argument(
        "--download",
        action="store_true",
        help="download and unpack VCTK 0.92 (11.7 GB) into --root if missing",
    )
    parser.add_argument("--mic", choices=["mic1", "mic2"], default=defaults.data.mic)
    parser.add_argument("--n-speakers", type=int, default=defaults.data.n_speakers)
    parser.add_argument("--files-per-speaker", type=int, default=None)
    parser.add_argument("--seed", type=int, default=defaults.data.seed)
    parser.add_argument("--cv-folds", type=int, default=defaults.cv_folds)
    parser.add_argument("--output-dir", type=Path, default=defaults.output_dir)
    parser.add_argument("--cache-dir", type=Path, default=defaults.cache_dir)
    parser.add_argument(
        "--classifiers", nargs="+", choices=CLASSIFIERS, default=list(CLASSIFIERS)
    )
    args = parser.parse_args()

    data = DataConfig(
        root=args.root,
        mic=args.mic,
        n_speakers=args.n_speakers,
        files_per_speaker=args.files_per_speaker,
        seed=args.seed,
    )
    config = replace(
        defaults,
        data=data,
        gmm=replace(defaults.gmm, seed=args.seed),
        conversations=replace(defaults.conversations, seed=args.seed),
        cv_folds=args.cv_folds,
        output_dir=args.output_dir,
        cache_dir=args.cache_dir,
    )
    # Narrow argparse's strings back to the literal type, in canonical order.
    classifiers = [name for name in CLASSIFIERS if name in args.classifiers]
    task: Task = "conversations" if args.task == "conversations" else "files"
    return Invocation(
        config=config, classifiers=classifiers, task=task, download=args.download
    )


def report_files(config: ExperimentConfig, classifiers: list[ClassifierName]) -> None:
    result = run_experiment(config, classifiers=classifiers)
    save_result(result, config.output_dir)

    subset = result.subset
    print(
        f"{subset.n_speakers} speakers, {subset.n_train_files} train / "
        f"{subset.n_test_files} test files, {subset.files_per_speaker:.1f} files "
        f"per speaker, {subset.seconds_per_file:.2f} s per file"
    )
    with pd.option_context("display.float_format", "{:.4f}".format):
        print(summary_table(result).to_string())
    for name, scores in result.test.items():
        print(f"\nTest file confusion ({name}):\n{scores.file_confusion.to_string()}")


def report_conversations(
    config: ExperimentConfig, classifiers: list[ClassifierName]
) -> None:
    result = run_conversation_experiment(config, classifiers=classifiers)
    save_conversation_result(result, config.output_dir)
    with pd.option_context("display.float_format", "{:.4f}".format):
        print("Decoder parameters (CV on training conversations):")
        print(decoder_params_table(result).to_string())
        print("\nTest conversations:")
        print(conversation_summary_table(result).to_string())


def main() -> None:
    invocation = parse_args()
    config = invocation.config
    if invocation.download:
        fetch_vctk(config.data)
    match invocation.task:
        case "files":
            report_files(config, invocation.classifiers)
        case "conversations":
            report_conversations(config, invocation.classifiers)
    print(f"\nResults written to {config.output_dir}")


if __name__ == "__main__":
    main()
