"""Run one experiment from the command line: ``python -m speakerid --help``."""

import argparse
from dataclasses import replace
from pathlib import Path

import pandas as pd

from speakerid.data import DataConfig, fetch_vctk
from speakerid.experiment import (
    CLASSIFIERS,
    ClassifierName,
    ExperimentConfig,
    run_experiment,
    save_result,
    summary_table,
)


def parse_config() -> tuple[ExperimentConfig, list[ClassifierName], bool]:
    defaults = ExperimentConfig()
    parser = argparse.ArgumentParser(prog="speakerid", description=__doc__)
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
        cv_folds=args.cv_folds,
        output_dir=args.output_dir,
        cache_dir=args.cache_dir,
    )
    # Narrow argparse's strings back to the literal type, in canonical order.
    classifiers = [name for name in CLASSIFIERS if name in args.classifiers]
    return config, classifiers, args.download


def main() -> None:
    config, classifiers, download = parse_config()
    if download:
        fetch_vctk(config.data)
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
    print(f"\nResults written to {config.output_dir}")


if __name__ == "__main__":
    main()
