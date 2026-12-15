"""The timeline figure of the backup slides: one eval conversation, labelled by
the demo model online, delayed and with spectral clustering, as
``scripts/live.py --replay`` would.

Each row's speakers are matched to the true speakers by overlap (Hungarian
algorithm), so a colour means the same voice in every row; speakers without a
match are grey. Writes ``presentation/data/timeline.tex`` (TikZ ``\\fill``
commands, x in seconds, one row per unit of y).
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from speakerid.data import load_audio
from speakerid.diarization import centre_shift, cluster_spectral, to_spans
from speakerid.protocol import Span
from speakerid.streaming import Diarizer
from speakerid.training import load_model

RUN_DIR = Path("data/runs/default")
OUT = Path("presentation/data/timeline.tex")
COLOURS = ("cPrimary", "cWarn", "cPurple")
UNMATCHED = "black!30"
ROW_HEIGHT = 0.6


def overlap(a: Span, b: Span) -> float:
    return max(0.0, min(a.end_s, b.end_s) - max(a.start_s, b.start_s))


def colours(spans: list[Span], truth: list[Span], order: list[str]) -> list[str]:
    """The colour of each span: that of the true speaker it overlaps most,
    one to one."""
    speakers = sorted({s.speaker for s in spans})
    time = np.zeros((len(speakers), len(order)))
    for s in spans:
        for t in truth:
            time[speakers.index(s.speaker), order.index(t.speaker)] += overlap(s, t)
    rows, columns = linear_sum_assignment(time, maximize=True)
    colour = {speakers[r]: COLOURS[c] for r, c in zip(rows, columns, strict=True)}
    return [colour.get(s.speaker, UNMATCHED) for s in spans]


def main() -> None:
    model = load_model(RUN_DIR)
    audio = load_audio(RUN_DIR / "demo_conversation.wav", model.features.sample_rate)
    online = Diarizer(model)
    delayed = Diarizer(model, delay_s=model.clustering.delay_s)
    for diarizer in (online, delayed):
        diarizer.push(audio)
        diarizer.finish()
    spectral = cluster_spectral(
        online.steps,
        model.clustering,
        similarity=model.embedder.similarity,
        centre_shift=centre_shift(model.embedder.config),
    )

    table = pd.read_csv(RUN_DIR / "demo_conversation.csv")
    truth = [
        Span(start, end, speaker)
        for start, end, speaker in zip(
            table.start_s, table.end_s, table.speaker, strict=True
        )
    ]
    order = list(dict.fromkeys(table.speaker))
    rows = {
        "truth": truth,
        "online": online.spans(),
        "delayed": delayed.spans(),
        "spectral": to_spans(online.steps, spectral),
    }
    lines = ["% Written by experiments/slide_timeline.py; do not edit."]
    for y, (name, spans) in enumerate(rows.items()):
        fill = (
            [COLOURS[order.index(s.speaker)] for s in spans]
            if name == "truth"
            else colours(spans, truth, order)
        )
        lines += [
            f"\\fill[{c}] ({s.start_s:.2f},{-y - ROW_HEIGHT / 2:.2f}) "
            f"rectangle ({s.end_s:.2f},{-y + ROW_HEIGHT / 2:.2f});"
            for s, c in zip(spans, fill, strict=True)
        ]
    lines.append(f"\\def\\timelineend{{{table.end_s.max():.0f}}}")
    OUT.write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT}: " + ", ".join(f"{k} {len(v)}" for k, v in rows.items()))


if __name__ == "__main__":
    # loky's worker start fails in the Claude Code sandbox (os.sysconf).
    joblib.parallel_config(backend="multiprocessing")
    main()
