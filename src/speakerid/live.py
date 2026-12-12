"""Live demo: who speaks when, from the microphone or a WAV file replayed in
real time. Close the window to stop; then name the speakers and export."""

import queue
import sys
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from numpy.typing import NDArray

from speakerid.data import load_audio
from speakerid.diarization import cluster_spectral, speaker_stats
from speakerid.protocol import DiarizerModel, EnrolledSpeaker, Span
from speakerid.streaming import Diarizer

BLOCK_S = 0.1
REFRESH_MS = 200
# The timeline always shows at least this much, then grows with the session.
MIN_TIMELINE_S = 30.0


@dataclass(frozen=True)
class View:
    spans: list[Span]
    speakers: list[str]
    now_speaking: str | None
    elapsed_s: float


def _snapshot(diarizer: Diarizer, names: dict[int, str] | None = None) -> View:
    names = diarizer.names | (names or {})
    present = sorted({label for label in diarizer.labels if label is not None})
    last = diarizer.labels[-1] if diarizer.labels else None
    return View(
        spans=diarizer.spans(names),
        speakers=[names[label] for label in present],
        now_speaking=None if last is None else names[last],
        elapsed_s=diarizer.elapsed_s,
    )


def draw(timeline: Axes, bars: Axes, view: View) -> None:
    timeline.clear()
    bars.clear()
    colors = {s: f"C{i % 10}" for i, s in enumerate(view.speakers)}
    rows = {s: i for i, s in enumerate(view.speakers)}
    for span in view.spans:
        timeline.broken_barh(
            [(span.start_s, span.end_s - span.start_s)],
            (rows[span.speaker] - 0.4, 0.8),
            color=colors[span.speaker],
        )
    timeline.set_yticks(range(len(view.speakers)), view.speakers)
    timeline.set_ylim(len(view.speakers) - 0.5, -0.5)
    timeline.set_xlim(0, max(MIN_TIMELINE_S, view.elapsed_s))
    timeline.set_xlabel("time (s)")
    now = view.now_speaking or "nobody"
    timeline.set_title(f"Now speaking: {now}    ({view.elapsed_s:.0f} s)", loc="left")

    if view.spans:
        stats = speaker_stats(view.spans).set_index("speaker").reindex(view.speakers)
        stats = stats.fillna(0.0)
        bars.barh(
            view.speakers,
            stats["seconds"],
            color=[colors[s] for s in view.speakers],
        )
        for i, (seconds, share, turns) in enumerate(
            stats[["seconds", "share", "turns"]].itertuples(index=False)
        ):
            bars.text(
                seconds,
                i,
                f" {seconds:.1f} s, {share:.0%}, {int(turns)} turns",
                va="center",
            )
        bars.set_xlim(0, max(float(stats["seconds"].max()), 1.0) * 1.4)
    bars.set_ylim(len(view.speakers) - 0.5, -0.5)
    bars.set_xlabel("talk time (s)")


def _figure() -> tuple[Figure, Axes, Axes]:
    figure, (timeline, bars) = plt.subplots(
        2, 1, figsize=(11, 6), height_ratios=(2, 1), layout="constrained"
    )
    return figure, timeline, bars


def _replay(
    path: Path,
    sample_rate: int,
    blocks: queue.Queue[NDArray[np.float32] | None],
    stop: threading.Event,
) -> None:
    signal = load_audio(path, sample_rate=sample_rate)
    size = round(BLOCK_S * sample_rate)
    started = time.monotonic()
    for i, start in enumerate(range(0, len(signal), size)):
        if stop.is_set():
            break
        # Pace the blocks like a microphone would deliver them.
        time.sleep(max(0.0, started + i * BLOCK_S - time.monotonic()))
        blocks.put(signal[start : start + size])
    blocks.put(None)


def _process(
    diarizer: Diarizer,
    blocks: queue.Queue[NDArray[np.float32] | None],
    lock: threading.Lock,
) -> None:
    while (block := blocks.get()) is not None:
        with lock:
            diarizer.push(block)


def _ask_names(diarizer: Diarizer) -> dict[int, str]:
    """Names for the speakers that were not enrolled."""
    names = diarizer.names
    if not sys.stdin.isatty():
        return names
    enrolled = len(diarizer.enrolled_names)
    for label in sorted({x for x in diarizer.labels if x is not None}):
        if label >= enrolled:
            default = names[label]
            answer = input(f"Name for {default} (Enter keeps it): ").strip()
            names[label] = answer or default
    return names


def export(diarizer: Diarizer, names: dict[int, str], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    spans = diarizer.spans(names)
    pd.DataFrame(
        [{"start_s": s.start_s, "end_s": s.end_s, "speaker": s.speaker} for s in spans]
    ).to_csv(output_dir / "segments.csv", index=False)
    speaker_stats(spans).to_csv(output_dir / "stats.csv", index=False)
    figure, timeline, bars = _figure()
    draw(timeline, bars, _snapshot(diarizer, names))
    figure.savefig(output_dir / "timeline.png", dpi=150)
    plt.close(figure)


def run_live(
    model: DiarizerModel,
    *,
    replay: Path | None,
    output_dir: Path,
    recluster: bool,
    delayed: bool = False,
    enrolled: Sequence[EnrolledSpeaker] = (),
    device: int | str | None = None,
) -> None:
    diarizer = Diarizer(model, delayed=delayed, enrolled=enrolled)
    blocks: queue.Queue[NDArray[np.float32] | None] = queue.Queue()
    lock = threading.Lock()
    stop = threading.Event()
    worker = threading.Thread(target=_process, args=(diarizer, blocks, lock))
    worker.start()

    sample_rate = model.features.sample_rate
    stream = None
    if replay is not None:
        threading.Thread(
            target=_replay, args=(replay, sample_rate, blocks, stop), daemon=True
        ).start()
    else:
        import sounddevice as sd  # only the microphone mode needs PortAudio

        stream = sd.InputStream(
            samplerate=sample_rate,
            channels=1,
            dtype="float32",
            blocksize=round(BLOCK_S * sample_rate),
            device=device,
            callback=lambda data, *_: blocks.put(data[:, 0].copy()),
        )
        stream.start()

    figure, timeline, bars = _figure()

    def update(_frame: int) -> None:
        with lock:
            view = _snapshot(diarizer)
        draw(timeline, bars, view)

    animation = FuncAnimation(
        figure, update, interval=REFRESH_MS, cache_frame_data=False
    )
    plt.show()
    del animation

    stop.set()
    if stream is not None:
        stream.stop()
        stream.close()
        blocks.put(None)
    worker.join()
    diarizer.finish()
    if recluster:
        config = model.embedder.config
        shift = round((config.window_s - config.step_s) / (2 * config.step_s))
        diarizer.labels = cluster_spectral(
            diarizer.steps,
            model.clustering,
            similarity=model.embedder.similarity,
            centre_shift=shift,
        )
        # The new labels no longer match the enrolled speakers.
        diarizer.enrolled_names = ()
    names = _ask_names(diarizer)
    session_dir = output_dir / datetime.now().strftime("%Y%m%d-%H%M%S")
    export(diarizer, names, session_dir)
    print(f"Session written to {session_dir}")
    print(speaker_stats(diarizer.spans(names)).to_string())
