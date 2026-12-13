"""Pretrain on background speakers, tune on dev conversations, report the DER
on eval conversations and save the best models for live.py."""

import argparse

import pandas as pd
from common import add_experiment_arguments, experiment_config

from speakerid.protocol import ExperimentConfig
from speakerid.training import run_diarization, save_result


def main() -> None:
    defaults = ExperimentConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    add_experiment_arguments(
        parser, methods=defaults.tuning.methods, window_s=defaults.tuning.window_s
    )
    config = experiment_config(parser.parse_args())
    result = run_diarization(config)
    save_result(result, config.output_dir)
    with pd.option_context("display.float_format", "{:.3f}".format):
        print("\nEval conversations (thresholds tuned on dev):")
        print(result.eval.to_string(index=False))
    print(f"\nResults and models written to {config.output_dir}")


if __name__ == "__main__":
    main()
