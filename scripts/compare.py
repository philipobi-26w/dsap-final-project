"""Compare embedding methods and window lengths: train a model for each (as
train.py), test it on dev and eval conversations (as evaluate.py), and save the
two with the lowest online and delayed dev DER for live.py."""

import argparse
from dataclasses import replace
from itertools import product

import pandas as pd
from common import (
    add_data_arguments,
    add_enrolment_arguments,
    add_grid_arguments,
    add_training_arguments,
    experiment_config,
    first,
    print_table,
    save_conversations,
    save_demo,
)

from speakerid.data import save_groups, split_speakers
from speakerid.embedding import fit_ubm
from speakerid.protocol import DiarizerModel, Mode
from speakerid.testing import evaluate, evaluate_enrolment, load_recordings
from speakerid.training import (
    DELAYED_MODEL_FILE,
    MODEL_FILE,
    load_background,
    needs_ubm,
    save_model,
    train,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    add_training_arguments(parser)
    add_grid_arguments(parser)
    add_enrolment_arguments(parser, tune=True)
    args = parser.parse_args()
    config = experiment_config(args)
    output_dir = config.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    groups = split_speakers(config.data)
    print(
        f"{len(groups.background)} background, {len(groups.dev)} dev, "
        f"{len(groups.eval)} eval speakers",
        flush=True,
    )
    background = load_background(config, groups)
    recordings = {
        "dev": load_recordings(groups.dev, config),
        "eval": load_recordings(groups.eval, config),
    }
    # One UBM for every method that needs one.
    ubm = None
    if any(needs_ubm(m) for m in config.tuning.methods):
        print("fitting the UBM", flush=True)
        ubm = fit_ubm(background, config.embedding)

    tables: dict[str, list[pd.DataFrame]] = {"dev": [], "eval": [], "enrolment": []}
    # Per mode that the live demo runs: (dev DER, model) of the best setting.
    best: dict[Mode, tuple[float, DiarizerModel]] = {}
    for method, window_s in product(config.tuning.methods, config.tuning.window_s):
        run = replace(
            config,
            embedding=replace(config.embedding, method=method, window_s=window_s),
        )
        model = train(
            run,
            groups,
            background=background,
            dev=recordings["dev"],
            ubm=ubm,
            enrolment=args.enrolment,
        )
        setting = {"method": method, "window_s": window_s}
        scored = {
            group: evaluate(model, r).assign(**setting)
            for group, r in recordings.items()
        }
        for group, table in scored.items():
            tables[group].append(table)
        for (_, dev), (_, eval_) in zip(
            scored["dev"].iterrows(), scored["eval"].iterrows(), strict=True
        ):
            print(
                f"{method:5s} {window_s:4.2f} s {dev['mode']:8s} threshold "
                f"{dev['threshold']}: dev DER {dev['der']:.3f}, "
                f"eval DER {eval_['der']:.3f}",
                flush=True,
            )
        for mode in ("online", "delayed"):
            der = scored["dev"].set_index("mode").loc[mode, "der"]
            if mode not in best or der < best[mode][0]:
                best[mode] = (der, model)
        if args.enrolment:
            for group, r in recordings.items():
                speakers = getattr(groups, group)
                named = evaluate_enrolment(model, speakers, r, run)
                tables["enrolment"].append(named.assign(group=group, **setting))

    if not best:
        msg = "--methods and --window-s leave nothing to train"
        raise ValueError(msg)
    for name, parts in tables.items():
        if parts:
            front = ["group", "method", "window_s"] if name == "enrolment" else []
            first(pd.concat(parts), front or ["method", "window_s"]).to_csv(
                output_dir / f"{name}.csv", index=False
            )
    save_model(best["online"][1], output_dir / MODEL_FILE)
    save_model(best["delayed"][1], output_dir / DELAYED_MODEL_FILE)
    save_groups(groups, output_dir / "speakers.csv")
    save_conversations(recordings, output_dir / "conversations.csv")
    save_demo(recordings["eval"], output_dir, config.features.sample_rate)

    print_table(
        "Eval conversations (settings tuned on dev):",
        first(pd.concat(tables["eval"]), ["method", "window_s"]),
    )
    print(f"\nResults and models written to {output_dir}")


if __name__ == "__main__":
    main()
