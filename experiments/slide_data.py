"""Tables for the evaluation slides, read from the result CSVs.

pgfplots reads the ``.dat`` files (whitespace-separated, values in percent),
and ``values.tex`` defines one macro per number quoted in slide text, so no
number on a slide is typed by hand. Run from the project root after the
experiments; writes ``presentation/data/``.
"""

from pathlib import Path

import pandas as pd

RUN_DIR = Path("data/runs/default")
# The demo model (ubm, 1.5 s), trained alone with scripts/train.py.
DEMO_DIR = Path("data/runs/ubm")
AUGMENTED_DIR = Path("data/runs/augmented")
EXPERIMENTS = Path("data/experiments")
OUT_DIR = Path("presentation/data")

# The main slides show these; plda (the same ubm embedding, scored by PLDA)
# is only in the backup.
METHODS = ("stats", "lda", "ubm")
MODES = ("online", "delayed", "spectral")
CONDITIONS = {
    "clean": "Clean",
    "noise-15": "Noise15",
    "noise-5": "Noise5",
    "reverb": "Reverb",
    "laptop": "Laptop",
    "all": "All",
}
# The demo setting: ubm at a 1.5 s window.
WINDOW_S = 1.5


def percent(value: float) -> float:
    return round(100 * value, 1)


def write_table(frame: pd.DataFrame, name: str) -> None:
    (OUT_DIR / name).write_text(frame.to_string(index=False) + "\n")


def pretraining(macros: dict[str, float]) -> None:
    runs = pd.read_csv(RUN_DIR / "eval.csv")
    runs = runs[runs.window_s == WINDOW_S].set_index(["method", "mode"])
    rows = [
        {"method": m}
        | {mode: percent(runs.loc[(m, mode), "confusion"]) for mode in MODES}
        for m in METHODS
    ]
    write_table(pd.DataFrame(rows), "pretraining.dat")
    # Backup: the same ubm embedding compared by cosine or by PLDA.
    scoring = [
        {"mode": mode}
        | {m: percent(runs.loc[(m, mode), "confusion"]) for m in ("ubm", "plda")}
        for mode in MODES
    ]
    write_table(pd.DataFrame(scoring), "scoring.dat")
    for m in (*METHODS, "plda"):
        for mode in MODES:
            macros[f"conf{m}{mode}"] = percent(runs.loc[(m, mode), "confusion"])
            macros[f"der{m}{mode}"] = percent(runs.loc[(m, mode), "der"])
            macros[f"count{m}{mode}"] = runs.loc[(m, mode), "speaker_count_error"]
    demo = runs.loc[("ubm", "online")]
    macros["missed"] = percent(demo.missed)
    macros["falsealarm"] = percent(demo.false_alarm)


def latency(macros: dict[str, float]) -> None:
    runs = pd.read_csv(EXPERIMENTS / "latency-ubm/der.csv")
    delayed = runs[runs["mode"] == "delayed"].sort_values("delay_s")
    table = pd.DataFrame(
        {
            "delay": delayed.delay_s,
            "der": delayed.der.map(percent),
            "confusion": delayed.confusion.map(percent),
            "count": delayed.speaker_count_error,
        }
    )
    write_table(table, "latency.dat")
    spectral = runs[runs["mode"] == "spectral"].iloc[0]
    macros["latspectralder"] = percent(spectral.der)
    macros["latspectralconf"] = percent(spectral.confusion)
    online = runs[runs["mode"] == "online"].iloc[0]
    macros["latonlineconf"] = percent(online.confusion)
    macros["latonlineder"] = percent(online.der)
    for delay, name in (
        (0.0, "zero"),
        (0.5, "half"),
        (1.0, "one"),
        (2.0, "two"),
        (5.0, "five"),
    ):
        row = delayed[delayed.delay_s == delay].iloc[0]
        macros[f"latder{name}"] = percent(row.der)
        macros[f"latconf{name}"] = percent(row.confusion)


def by_condition(runs: pd.DataFrame, column: str) -> pd.DataFrame:
    """Delayed eval DER per condition, thresholds tuned on clean dev (as in
    the demo, where nothing is tuned on the room)."""
    runs = runs[
        (runs.group == "eval")
        & (runs.tuned_on == "clean")
        & (runs["mode"] == "delayed")
    ]
    table = runs.pivot_table(index="condition", columns=column, values="der")
    table = table.loc[list(CONDITIONS)].map(percent)
    table.index = [CONDITIONS[c] for c in table.index]
    return table.rename_axis("condition").reset_index()


def noise(macros: dict[str, float]) -> None:
    vad = pd.read_csv(EXPERIMENTS / "vad/der.csv")
    vad = vad[
        (vad.method == "ubm")
        & (vad.window_s == WINDOW_S)
        & vad.variant.isin(["energy", "silero"])
    ]
    vad_table = by_condition(vad, "variant")
    write_table(vad_table, "vad.dat")
    augment = pd.read_csv(EXPERIMENTS / "audio-quality-silero-ubm/der.csv")
    augment_table = by_condition(augment[augment.window_s == WINDOW_S], "model")
    write_table(augment_table[["condition", "clean", "augmented"]], "augment.dat")
    for table, columns in (
        (vad_table, ("energy", "silero")),
        (augment_table, ("clean", "augmented")),
    ):
        for _, row in table.iterrows():
            for column in columns:
                macros[f"{column}{row.condition.lower()}"] = row[column]


def features(macros: dict[str, float]) -> None:
    eer = pd.read_csv(EXPERIMENTS / "feature-count-v3/eer.csv")
    eer = eer[(eer.window_s == WINDOW_S) & (eer.method != "stats")]
    table = eer.pivot_table(
        index=["n_mfcc", "delta_order"], columns="method", values="eer_eval"
    )
    table = table.map(percent)
    full = table.xs(2, level="delta_order").reset_index()
    write_table(full[["n_mfcc", "lda", "ubm"]], "mfcc.dat")
    deltas = table.xs(13, level="n_mfcc")
    for order, row in deltas.iterrows():
        for method in ("lda", "ubm", "plda"):
            macros[f"eer{method}d{order}"] = row[method]
    for n, row in table.xs(2, level="delta_order").iterrows():
        for method in ("lda", "ubm", "plda"):
            macros[f"eer{method}m{n}"] = row[method]


def speakers(macros: dict[str, float]) -> None:
    rows = []
    for n in (2, 3, 4, 5):
        runs = pd.read_csv(EXPERIMENTS / f"speakers-ubm/{n}/model-eval.csv").set_index(
            "mode"
        )
        row: dict[str, float] = {"n": n}
        for mode in MODES:
            row[mode] = percent(runs.loc[mode, "confusion"])
            row[f"{mode}count"] = runs.loc[mode, "speaker_count_error"]
            macros[f"spk{mode}count{n}"] = runs.loc[mode, "speaker_count_error"]
        rows.append(row)
    write_table(pd.DataFrame(rows), "speakers.dat")


def silero_threshold(macros: dict[str, float]) -> None:
    runs = pd.read_csv(EXPERIMENTS / "silero-threshold/der.csv")
    runs = runs[(runs.group == "eval") & (runs["mode"] == "delayed")]
    table = runs.pivot_table(
        index="speech_on", columns="condition", values=["missed", "false_alarm", "der"]
    )
    table.columns = [
        f"{value}{condition.replace('-', '')}" for value, condition in table.columns
    ]
    table = table.map(percent).reset_index()
    write_table(table, "silero.dat")
    for _, row in table.iterrows():
        key = f"{int(round(row.speech_on * 10))}"
        macros[f"silmissed{key}"] = row.missedclean
        macros[f"silfa{key}"] = row.false_alarmnoise15


def naming(macros: dict[str, float]) -> None:
    """The demo model's naming of enrolled speakers (eval)."""
    runs = pd.read_csv(DEMO_DIR / "model-eval-enrolment.csv")
    runs = runs.set_index(["mode", "n_enrolled"])
    for mode in ("online", "delayed"):
        for n in (4, 8, 12):
            row = runs.loc[(mode, n)]
            macros[f"demoid{mode}{n}"] = percent(row.identification_accuracy)
            macros[f"demofa{mode}{n}"] = percent(row.false_acceptance)
        macros[f"demotheta{mode}"] = runs.loc[(mode, 4), "enrolled_threshold"]


def augmented_model(macros: dict[str, float]) -> None:
    """Backup: the plda models, clean vs augmented pretraining."""
    for name, run_dir in (("cur", RUN_DIR), ("aug", AUGMENTED_DIR)):
        if name == "cur":
            runs = pd.read_csv(run_dir / "eval.csv")
            runs = runs[(runs.method == "plda") & (runs.window_s == WINDOW_S)]
            naming = pd.read_csv(run_dir / "enrolment.csv")
            naming = naming[
                (naming.group == "eval")
                & (naming.method == "plda")
                & (naming.window_s == WINDOW_S)
            ]
        else:
            runs = pd.read_csv(run_dir / "model-eval.csv")
            naming = pd.read_csv(run_dir / "model-eval-enrolment.csv")
        runs = runs.set_index("mode")
        for mode in MODES:
            macros[f"{name}der{mode}"] = percent(runs.loc[mode, "der"])
            macros[f"{name}count{mode}"] = runs.loc[mode, "speaker_count_error"]
        naming = naming.set_index(["mode", "n_enrolled"])
        for mode in ("online", "delayed"):
            for n in (4, 8, 12):
                row = naming.loc[(mode, n)]
                macros[f"{name}id{mode}{n}"] = percent(row.identification_accuracy)
                macros[f"{name}fa{mode}{n}"] = percent(row.false_acceptance)
            macros[f"{name}theta{mode}"] = naming.loc[(mode, 4), "enrolled_threshold"]


def ami(macros: dict[str, float]) -> None:
    """Synthetic VCTK (best case) vs AMI (real meetings), 1.5 s window."""
    vctk = pd.read_csv(RUN_DIR / "eval.csv")
    vctk = vctk[vctk.window_s == WINDOW_S].set_index(["method", "mode"])
    real = pd.read_csv(EXPERIMENTS / "ami-eval/eval.csv").set_index(
        ["channel", "method", "mode"]
    )
    all_methods = (*METHODS, "plda")
    rows = [
        {
            "method": m,
            "vctk": percent(vctk.loc[(m, "delayed"), "confusion"]),
            "ihm": percent(real.loc[("ihm", m, "delayed"), "confusion"]),
            "sdm": percent(real.loc[("sdm", m, "delayed"), "confusion"]),
        }
        for m in all_methods
    ]
    write_table(pd.DataFrame(rows), "ami.dat")
    for ch in ("ihm", "sdm"):
        for m in all_methods:
            for mode in MODES:
                row = real.loc[(ch, m, mode)]
                macros[f"ami{m}{mode}{ch}"] = percent(row.confusion)
                macros[f"amider{m}{mode}{ch}"] = percent(row.der)
                macros[f"amicount{m}{mode}{ch}"] = round(
                    float(row.speaker_count_error), 1
                )
        ref = real.loc[(ch, "ubm", "delayed")]
        macros[f"amimissed{ch}"] = percent(ref.missed)
        macros[f"amifa{ch}"] = percent(ref.false_alarm)
    macros["amibaseline"] = percent(
        real.loc[("ihm", "ubm", "delayed"), "one_speaker_confusion"]
    )
    macros["amimeetings"] = int(real.loc[("ihm", "ubm", "delayed"), "excerpts"])


def latex_name(key: str) -> str:
    digits = [
        "zero",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
    ]
    return "".join(digits[int(c)] if c.isdigit() else c for c in key if c.isalnum())


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    macros: dict[str, float] = {}
    pretraining(macros)
    latency(macros)
    noise(macros)
    features(macros)
    speakers(macros)
    silero_threshold(macros)
    augmented_model(macros)
    naming(macros)
    ami(macros)
    lines = [
        f"\\newcommand{{\\v{latex_name(key)}}}{{{value:g}}}"
        for key, value in sorted(macros.items())
    ]
    (OUT_DIR / "values.tex").write_text(
        "% Written by experiments/slide_data.py; do not edit.\n"
        + "\n".join(lines)
        + "\n"
    )
    print(f"wrote {len(macros)} values and the tables to {OUT_DIR}")


if __name__ == "__main__":
    main()
