"""Test a trained model on conversations of its eval (or dev) speakers: the
DER of every mode and, with --enrolment, how well it names enrolled speakers.
Nothing is tuned here."""

import argparse
from dataclasses import replace
from pathlib import Path

from common import (
    add_data_arguments,
    add_enrolment_arguments,
    experiment_config,
    first,
    print_table,
    save_demo,
)

from speakerid.protocol import ExperimentConfig
from speakerid.testing import evaluate, evaluate_enrolment, load_recordings
from speakerid.training import MODEL_FILE, read_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", type=Path, default=ExperimentConfig().output_dir / MODEL_FILE
    )
    parser.add_argument(
        "--group",
        choices=["eval", "dev"],
        default="eval",
        help="whose conversations: eval (reported) or dev (the model was tuned on)",
    )
    add_data_arguments(parser)
    add_enrolment_arguments(parser, tune=False)
    parser.add_argument(
        "--output-dir", type=Path, help="where the tables go (default: the model's)"
    )
    args = parser.parse_args()
    model = read_model(args.model)
    # The features and VAD must be the model's own.
    config = replace(experiment_config(args), features=model.features, vad=model.vad)
    output_dir = args.output_dir or args.model.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    speakers = getattr(model.groups, args.group)
    recordings = load_recordings(speakers, config)
    embedding = model.embedder.config
    setting = {"method": embedding.method, "window_s": embedding.window_s}
    stem = f"{args.model.stem}-{args.group}"

    table = first(
        evaluate(model, recordings).assign(**setting),
        list(setting),
    )
    table.to_csv(output_dir / f"{stem}.csv", index=False)
    print_table(f"{args.group} conversations, {args.model}:", table)
    if args.enrolment:
        named = evaluate_enrolment(model, speakers, recordings, config)
        named.to_csv(output_dir / f"{stem}-enrolment.csv", index=False)
        print_table("Naming of enrolled speakers:", named)
    if args.group == "eval":
        save_demo(recordings, output_dir, model.features.sample_rate)
    print(f"\nResults written to {output_dir / stem}*.csv")


if __name__ == "__main__":
    main()
