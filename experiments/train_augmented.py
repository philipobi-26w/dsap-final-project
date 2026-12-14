"""Train the pinned model (plda, 1.5 s, Silero) on the background files plus
one degraded copy each (audio_quality's augmentation), tune it on clean dev
conversations like scripts/train.py, and save it as both model files of
``--output-dir``, so ``live.py --run-dir DIR [--delay]`` can load it.
"""

import argparse
import shutil
from dataclasses import replace
from pathlib import Path

from audio_quality import augmented_copies

from speakerid.data import save_groups, split_speakers
from speakerid.protocol import ExperimentConfig
from speakerid.testing import load_recordings
from speakerid.training import (
    DELAYED_MODEL_FILE,
    MODEL_FILE,
    load_background,
    save_model,
    train,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/runs/augmented"))
    args = parser.parse_args()
    defaults = ExperimentConfig()
    # The pinned setting (the default embedding method is lda).
    config = replace(
        defaults,
        output_dir=args.output_dir,
        embedding=replace(defaults.embedding, method="plda", window_s=1.5),
    )

    groups = split_speakers(config.data)
    background = list(load_background(config, groups)) + augmented_copies(
        config, groups
    )
    dev = load_recordings(groups.dev, config)
    model = train(config, groups, background=background, dev=dev, enrolment=True)

    path = args.output_dir / MODEL_FILE
    save_model(model, path)
    shutil.copyfile(path, args.output_dir / DELAYED_MODEL_FILE)
    save_groups(groups, args.output_dir / "speakers.csv")
    print(f"{model.clustering}\nModel written to {path}")


if __name__ == "__main__":
    main()
