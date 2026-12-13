"""Measure how well enrolled speakers are named in the online and delayed
modes, tune the naming thresholds on dev and store them in the run's models."""

import argparse
from dataclasses import replace

import pandas as pd
from common import add_experiment_arguments, experiment_config

from speakerid.protocol import ExperimentConfig
from speakerid.training import ENROLMENT_FILE, run_enrolment, save_enrolment_result


def main() -> None:
    defaults = ExperimentConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    add_experiment_arguments(parser, methods=("ubm", "plda"), window_s=(1.5, 3.0))
    parser.add_argument(
        "--n-enrolled",
        nargs="+",
        type=int,
        default=list(defaults.enrolment.n_enrolled),
        help="numbers of each group's speakers to enrol (nested sets)",
    )
    parser.add_argument(
        "--enrolment-utterances",
        type=int,
        default=defaults.enrolment.utterances_per_speaker,
        help="held-out utterances (about 3 s each) per enrolled speaker",
    )
    args = parser.parse_args()
    config = experiment_config(args)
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


if __name__ == "__main__":
    main()
