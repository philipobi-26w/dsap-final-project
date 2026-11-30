"""VCTK 0.92 corpus indexing, speaker selection and the train/test split."""

import re
import zipfile
from collections import Counter
from dataclasses import dataclass
from operator import attrgetter
from pathlib import Path
from typing import Literal

import librosa
import numpy as np
import pandas as pd
import pooch
import soundfile as sf
from numpy.typing import NDArray
from sklearn.model_selection import train_test_split

type Mic = Literal["mic1", "mic2"]

# VCTK-Corpus-0.92.zip on Edinburgh DataShare (11.7 GB); the MD5 is the one the
# DataShare API reports for this bitstream.
VCTK_URL = (
    "https://datashare.ed.ac.uk/server/api/core/bitstreams/"
    "535f4286-e54c-4038-838c-a02285e32cb2/content"
)
VCTK_MD5 = "8a6ba2946b36fcbef0212cad601f4bfa"


@dataclass(frozen=True)
class DataConfig:
    root: Path = Path("data/VCTK-Corpus-0.92")
    mic: Mic = "mic2"
    n_speakers: int = 10
    # Explicit speaker IDs override the seeded gender-balanced draw.
    speakers: tuple[str, ...] | None = None
    files_per_speaker: int | None = None
    test_fraction: float = 0.2
    seed: int = 0


@dataclass(frozen=True)
class Speaker:
    speaker_id: str
    gender: str
    accent: str


@dataclass(frozen=True)
class Utterance:
    speaker: str
    utterance_id: str
    path: Path
    # Read by several speakers (Rainbow Passage, elicitation paragraph).
    shared_text: bool


@dataclass(frozen=True)
class Split:
    train: tuple[Utterance, ...]
    test: tuple[Utterance, ...]


def read_speaker_info(root: Path) -> tuple[Speaker, ...]:
    lines = (root / "speaker-info.txt").read_text().splitlines()[1:]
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


def _transcript_path(root: Path, speaker: str, utterance_id: str) -> Path:
    return root / "txt" / speaker / f"{utterance_id}.txt"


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
    # Transcripts are needed to tag shared text; p315 has none, p280 lacks mic2.
    has_text = (root / "txt" / speaker).is_dir()
    return has_text and len(_audio_paths(root, speaker, mic)) > 0


def select_speakers(
    speakers: tuple[Speaker, ...], config: DataConfig
) -> tuple[str, ...]:
    if config.speakers is not None:
        return tuple(sorted(config.speakers))
    rng = np.random.default_rng(config.seed)
    n_female = (config.n_speakers + 1) // 2
    chosen: list[str] = []
    for gender, count in (("F", n_female), ("M", config.n_speakers - n_female)):
        candidates = sorted(
            s.speaker_id
            for s in speakers
            if s.gender == gender and _is_usable(config.root, s.speaker_id, config.mic)
        )
        if count > len(candidates):
            msg = f"need {count} {gender} speakers, only {len(candidates)} usable"
            raise ValueError(msg)
        chosen.extend(rng.choice(candidates, size=count, replace=False).tolist())
    return tuple(sorted(chosen))


def _normalise_text(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9']+", " ", text.lower()).split())


def _read_transcript(root: Path, speaker: str, utterance_id: str) -> str | None:
    path = _transcript_path(root, speaker, utterance_id)
    return _normalise_text(path.read_text()) if path.is_file() else None


def list_utterances(
    speakers: tuple[str, ...], config: DataConfig
) -> tuple[Utterance, ...]:
    entries: list[tuple[str, str, Path, str | None]] = []
    for speaker in speakers:
        for path in _audio_paths(config.root, speaker, config.mic):
            utterance_id = path.stem.removesuffix(f"_{config.mic}")
            text = _read_transcript(config.root, speaker, utterance_id)
            entries.append((speaker, utterance_id, path, text))

    speaker_texts = {(speaker, text) for speaker, _, _, text in entries}
    readers = Counter(text for _, text in speaker_texts if text is not None)
    utterances = [
        Utterance(
            speaker=speaker,
            utterance_id=utterance_id,
            path=path,
            shared_text=text is not None and readers[text] >= 2,
        )
        for speaker, utterance_id, path, text in entries
    ]
    if config.files_per_speaker is not None:
        utterances = _subsample(utterances, config.files_per_speaker, seed=config.seed)
    return tuple(utterances)


def _subsample(
    utterances: list[Utterance], files_per_speaker: int, *, seed: int
) -> list[Utterance]:
    rng = np.random.default_rng(seed)
    kept: list[Utterance] = []
    for speaker in sorted({u.speaker for u in utterances}):
        own = [u for u in utterances if u.speaker == speaker]
        indices = rng.choice(
            len(own), size=min(files_per_speaker, len(own)), replace=False
        )
        kept.extend(own[i] for i in sorted(indices))
    return kept


def split_utterances(utterances: tuple[Utterance, ...], config: DataConfig) -> Split:
    # Split whole files, stratified per speaker: frames of one utterance are
    # strongly correlated and must never end up on both sides.
    train, test = train_test_split(
        list(utterances),
        test_size=config.test_fraction,
        stratify=[u.speaker for u in utterances],
        random_state=config.seed,
    )
    by_id = attrgetter("utterance_id")
    return Split(
        train=tuple(sorted(train, key=by_id)), test=tuple(sorted(test, key=by_id))
    )


def build_split(config: DataConfig) -> Split:
    speakers = select_speakers(read_speaker_info(config.root), config)
    return split_utterances(list_utterances(speakers, config), config)


def save_split(split: Split, path: Path) -> None:
    rows = [
        {
            "subset": subset,
            "speaker": u.speaker,
            "utterance_id": u.utterance_id,
            "path": str(u.path),
            "shared_text": u.shared_text,
        }
        for subset, utterances in (("train", split.train), ("test", split.test))
        for u in utterances
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def load_split(path: Path) -> Split:
    table = pd.read_csv(path)

    def subset(name: str) -> tuple[Utterance, ...]:
        rows = table[table["subset"] == name]
        return tuple(
            Utterance(
                speaker=str(row.speaker),
                utterance_id=str(row.utterance_id),
                path=Path(str(row.path)),
                shared_text=bool(row.shared_text),
            )
            for row in rows.itertuples()
        )

    return Split(train=subset("train"), test=subset("test"))


def load_audio(path: Path, sample_rate: int) -> NDArray[np.float32]:
    signal, file_rate = sf.read(path, dtype="float32", always_2d=True)
    mono = signal.mean(axis=1)
    if file_rate != sample_rate:
        mono = librosa.resample(mono, orig_sr=file_rate, target_sr=sample_rate)
    return mono.astype(np.float32)
