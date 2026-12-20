"""How much accuracy does waiting buy?

The saved ubm model (1.5 s window, ``scripts/train.py --method ubm``) labels each
step ``delay_s`` after it in the delayed mode. For each delay the delayed
settings are tuned on the dev conversations and scored on eval; the online
mode (no wait) and spectral clustering (the whole session) bracket it. Steps
are embedded once, since the delay only changes the clustering.
"""

import argparse
from dataclasses import replace
from pathlib import Path

import pandas as pd

from speakerid.protocol import ExperimentConfig
from speakerid.testing import embed_recordings, load_recordings, score_mode
from speakerid.training import load_model, tune_clustering

RUN_DIR = Path("data/runs/ubm")
RESULTS_DIR = Path("data/experiments/latency-ubm")
DELAYS_S = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    args.results_dir.mkdir(parents=True, exist_ok=True)

    model = load_model(args.run_dir)
    config = replace(ExperimentConfig(), features=model.features, vad=model.vad)
    hop_s = model.features.hop_s
    embedding = model.embedder.config
    setting = {"method": embedding.method, "window_s": embedding.window_s}

    recordings = {
        group: load_recordings(getattr(model.groups, group), config)
        for group in ("dev", "eval")
    }
    steps = {
        group: embed_recordings(
            r, model.embedder, features=model.features, vad=model.vad
        )
        for group, r in recordings.items()
    }

    rows = []
    for mode in ("online", "spectral"):
        rows.append(
            setting
            | {"mode": mode, "delay_s": None}
            | score_mode(
                mode,
                model.embedder,
                steps["eval"],
                recordings["eval"],
                model.clustering,
                hop_s=hop_s,
            )
        )
    for delay_s in DELAYS_S:
        delayed = replace(config, clustering=replace(model.clustering, delay_s=delay_s))
        clustering = tune_clustering(
            model.embedder,
            steps["dev"],
            recordings["dev"],
            delayed,
            modes=("delayed",),
        )
        row = (
            setting
            | {"mode": "delayed", "delay_s": delay_s}
            | score_mode(
                "delayed",
                model.embedder,
                steps["eval"],
                recordings["eval"],
                clustering,
                hop_s=hop_s,
            )
        )
        rows.append(row)
        print(f"delay {delay_s:g} s: eval DER {row['der']:.3f}", flush=True)
        pd.DataFrame(rows).to_csv(args.results_dir / "der.csv", index=False)
    table = pd.DataFrame(rows)
    table.to_csv(args.results_dir / "der.csv", index=False)
    print(table.to_string(float_format="{:.3f}".format))


if __name__ == "__main__":
    main()
