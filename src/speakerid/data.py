"""VCTK 0.92: download, indexing and the speaker-disjoint groups."""

import zipfile
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import pooch
import soundfile as sf
from numpy.typing import NDArray

from speakerid.protocol import DataConfig, Mic, Speaker, SpeakerGroups, Utterance

# VCTK-Corpus-0.92.zip on Edinburgh DataShare (11.7 GB); the MD5 is the one the
# DataShare API reports for this bitstream.
VCTK_URL = (
    "https://datashare.ed.ac.uk/server/api/core/bitstreams/"
    "535f4286-e54c-4038-838c-a02285e32cb2/content"
)
VCTK_MD5 = "8a6ba2946b36fcbef0212cad601f4bfa"


def read_speaker_info(root: Path) -> tuple[Speaker, ...]:
    lines = (root / "speaker-info.txt").read_text(encoding="utf-8").splitlines()[1:]
    speakers = []
    for line in lines:
        fields = line.split()
        if len(fields) < 3:
            continue
        speaker_id = fields[0] if fields[0][0].isalpha() else f"p{fields[0]}"
        accent = fields[3] if len(fields) > 3 else ""
        speakers.append(Speaker(speaker_id=speaker_id, gender=fields[2], accent=accent))
    return tuple(speakers)


def _audio_dir(root: Path, speaker: str) -> Path:
    return root / "wav48_silence_trimmed" / speaker


def _audio_paths(root: Path, speaker: str, mic: Mic) -> list[Path]:
    return sorted(_audio_dir(root, speaker).glob(f"*_{mic}.flac"))


def _is_downloaded(root: Path, mic: Mic) -> bool:
    audio = root / "wav48_silence_trimmed"
    return (root / "speaker-info.txt").is_file() and any(audio.glob(f"*/*_{mic}.flac"))


def extract_vctk(archive: Path, root: Path, mic: Mic) -> None:
    """Unpack the corpus zip into ``root``, leaving out the other microphone."""
    other_mic = "mic1" if mic == "mic2" else "mic2"
    with zipfile.ZipFile(archive) as zipped:
        members = [
            name
            for name in zipped.namelist()
            if not name.endswith(f"_{other_mic}.flac")
        ]
        zipped.extractall(root, members=members)


def fetch_vctk(config: DataConfig) -> Path:
    """Download and unpack VCTK 0.92 into ``config.root`` unless it is there."""
    if _is_downloaded(config.root, config.mic):
        return config.root
    archive = Path(
        pooch.retrieve(
            VCTK_URL,
            known_hash=f"md5:{VCTK_MD5}",
            fname="VCTK-Corpus-0.92.zip",
            path=config.root.parent / "downloads",
            progressbar=True,
        )
    )
    extract_vctk(archive, config.root, config.mic)
    # The unpacked tree is what the check above looks for, so keeping 11 GB of
    # zip around would only matter for switching mics, which we never do.
    archive.unlink()
    return config.root


def _is_usable(root: Path, speaker: str, mic: Mic) -> bool:
    # p280 has no mic2 recordings.
    return len(_audio_paths(root, speaker, mic)) > 0


def _draw_balanced(
    candidates: list[Speaker], count: int, rng: np.random.Generator
) -> list[str]:
    n_female = (count + 1) // 2
    chosen: list[str] = []
    for gender, n in (("F", n_female), ("M", count - n_female)):
        pool = sorted(s.speaker_id for s in candidates if s.gender == gender)
        if n > len(pool):
            msg = f"need {n} {gender} speakers, only {len(pool)} usable"
            raise ValueError(msg)
        chosen.extend(rng.choice(pool, size=n, replace=False).tolist())
    return sorted(chosen)


def split_speakers(config: DataConfig) -> SpeakerGroups:
    """Disjoint speaker groups: the conversations used for tuning (dev) and for
    the reported results (eval) only contain voices never seen in pretraining."""
    rng = np.random.default_rng(config.seed)
    usable = [
        s
        for s in read_speaker_info(config.root)
        if _is_usable(config.root, s.speaker_id, config.mic)
    ]
    dev = _draw_balanced(usable, config.n_dev_speakers, rng)
    rest = [s for s in usable if s.speaker_id not in dev]
    eval_ = _draw_balanced(rest, config.n_eval_speakers, rng)
    background = sorted(s.speaker_id for s in rest if s.speaker_id not in eval_)
    return SpeakerGroups(
        background=tuple(background), dev=tuple(dev), eval=tuple(eval_)
    )


def list_utterances(
    speakers: tuple[str, ...],
    config: DataConfig,
    *,
    files_per_speaker: int | None = None,
) -> tuple[Utterance, ...]:
    rng = np.random.default_rng(config.seed)
    utterances: list[Utterance] = []
    for speaker in speakers:
        paths = _audio_paths(config.root, speaker, config.mic)
        if files_per_speaker is not None and files_per_speaker < len(paths):
            keep = rng.choice(len(paths), size=files_per_speaker, replace=False)
            paths = [paths[i] for i in sorted(keep)]
        utterances.extend(
            Utterance(
                speaker=speaker,
                utterance_id=path.stem.removesuffix(f"_{config.mic}"),
                path=path,
            )
            for path in paths
        )
    return tuple(utterances)


def save_groups(groups: SpeakerGroups, path: Path) -> None:
    rows = [
        {"group": group, "speaker": speaker}
        for group in ("background", "dev", "eval")
        for speaker in getattr(groups, group)
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def load_audio(path: Path, sample_rate: int) -> NDArray[np.float32]:
    signal, file_rate = sf.read(path, dtype="float32", always_2d=True)
    mono = signal.mean(axis=1)
    if file_rate != sample_rate:
        mono = librosa.resample(mono, orig_sr=file_rate, target_sr=sample_rate)
    return mono.astype(np.float32)
