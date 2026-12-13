"""Train one model: pretrain the embedder of one method and window on the
background speakers, tune its clustering (and with --enrolment its naming
thresholds) on dev conversations, and save it for evaluate.py and live.py."""

import argparse
from dataclasses import replace

from common import (
    add_data_arguments,
    add_enrolment_arguments,
    add_training_arguments,
    experiment_config,
    save_conversations,
)

from speakerid.data import save_groups, split_speakers
from speakerid.protocol import EMBEDDING_METHODS, ExperimentConfig
from speakerid.testing import load_recordings
from speakerid.training import MODEL_FILE, load_background, save_model, train


def main() -> None:
    defaults = ExperimentConfig().embedding
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    add_training_arguments(parser)
    parser.add_argument("--method", choices=EMBEDDING_METHODS, default=defaults.method)
    parser.add_argument(
        "--window-s",
        type=float,
        default=defaults.window_s,
        help="embedding window length in seconds",
    )
    parser.add_argument(
        "--model-file",
        default=MODEL_FILE,
        help="file name in --output-dir (live.py --delay loads model-delayed.joblib)",
    )
    add_enrolment_arguments(parser, tune=True)
    args = parser.parse_args()
    config = experiment_config(args)
    config = replace(
        config,
        embedding=replace(config.embedding, method=args.method, window_s=args.window_s),
    )

    groups = split_speakers(config.data)
    background = load_background(config, groups)
    dev = load_recordings(groups.dev, config)
    model = train(
        config, groups, background=background, dev=dev, enrolment=args.enrolment
    )

    path = config.output_dir / args.model_file
    save_model(model, path)
    save_groups(groups, config.output_dir / "speakers.csv")
    save_conversations({"dev": dev}, config.output_dir / "conversations.csv")
    print(f"{model.clustering}\nModel written to {path}")


if __name__ == "__main__":
    main()
