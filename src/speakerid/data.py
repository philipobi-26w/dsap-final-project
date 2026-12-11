"""VCTK 0.92 and LibriSpeech: download, indexing and the speaker-disjoint
groups. Dev and eval conversations are VCTK; LibriSpeech only adds background
speakers for pretraining."""

import tarfile
import zipfile
from collections import defaultdict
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

# LibriSpeech train-clean-100 (6.3 GB) on OpenSLR; the checksum is torchaudio's.
LIBRISPEECH_URL = "https://www.openslr.org/resources/12/train-clean-100.tar.gz"
LIBRISPEECH_SHA256 = "d4ddd1d5a6ab303066f14971d768ee43278a5f2a0aa43dc716b0e64ecbbbf6e2"
LIBRISPEECH_SUBSET = "train-clean-100"
# LibriSpeech speaker ids are numbers; the prefix keeps them apart from VCTK's.
LIBRISPEECH_PREFIX = "ls"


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


def read_librispeech_speakers(root: Path) -> tuple[Speaker, ...]:
    """The speakers of the train-clean-100 subset, from SPEAKERS.TXT
    (``ID | SEX | SUBSET | MINUTES | NAME``, ``;`` starts a comment)."""
    speakers = []
    for line in (root / "SPEAKERS.TXT").read_text(encoding="utf-8").splitlines():
        if line.startswith(";"):
            continue
        # maxsplit: a few names contain "|".
        fields = [field.strip() for field in line.split("|", maxsplit=4)]
        if len(fields) >= 3 and fields[2] == LIBRISPEECH_SUBSET:
            speakers.append(
                Speaker(
                    speaker_id=f"{LIBRISPEECH_PREFIX}{fields[0]}",
                    gender=fields[1],
                    accent="",
                )
            )
    return tuple(speakers)


def _is_librispeech(speaker: str) -> bool:
    return speaker.startswith(LIBRISPEECH_PREFIX)


def _audio_dir(root: Path, speaker: str) -> Path:
    return root / "wav48_silence_trimmed" / speaker


def _audio_paths(speaker: str, config: DataConfig) -> list[Path]:
    if _is_librispeech(speaker):
        folder = config.librispeech_root / LIBRISPEECH_SUBSET
        # <speaker>/<chapter>/<speaker>-<chapter>-<utterance>.flac
        return sorted(
            (folder / speaker.removeprefix(LIBRISPEECH_PREFIX)).glob("*/*.flac")
        )
    return sorted(_audio_dir(config.root, speaker).glob(f"*_{config.mic}.flac"))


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


def _is_librispeech_downloaded(root: Path) -> bool:
    audio = root / LIBRISPEECH_SUBSET
    return (root / "SPEAKERS.TXT").is_file() and any(audio.glob("*/*/*.flac"))


def _strip_top_folder(member: tarfile.TarInfo, dest: str) -> tarfile.TarInfo | None:
    # The archive holds LibriSpeech/...; unpack its contents into the root
    # itself, whatever the root is called.
    member = tarfile.data_filter(member, dest)
    _, _, rest = member.name.partition("/")
    return member.replace(name=rest) if rest else None


def fetch_librispeech(config: DataConfig) -> Path:
    """Download and unpack LibriSpeech train-clean-100 into
    ``config.librispeech_root`` unless it is there."""
    root = config.librispeech_root
    if _is_librispeech_downloaded(root):
        return root
    archive = Path(
        pooch.retrieve(
            LIBRISPEECH_URL,
            known_hash=f"sha256:{LIBRISPEECH_SHA256}",
            fname=f"{LIBRISPEECH_SUBSET}.tar.gz",
            path=root.parent / "downloads",
            progressbar=True,
        )
    )
    with tarfile.open(archive) as tar:
        tar.extractall(root, filter=_strip_top_folder)
    archive.unlink()
    return root


def _is_usable(speaker: str, config: DataConfig) -> bool:
    # p280 has no mic2 recordings.
    return len(_audio_paths(speaker, config)) > 0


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
        s for s in read_speaker_info(config.root) if _is_usable(s.speaker_id, config)
    ]
    dev = _draw_balanced(usable, config.n_dev_speakers, rng)
    rest = [s for s in usable if s.speaker_id not in dev]
    eval_ = _draw_balanced(rest, config.n_eval_speakers, rng)
    background: list[str] = []
    if config.background in ("vctk", "both"):
        background += [s.speaker_id for s in rest if s.speaker_id not in eval_]
    if config.background in ("librispeech", "both"):
        background += [
            s.speaker_id
            for s in read_librispeech_speakers(config.librispeech_root)
            if _is_usable(s.speaker_id, config)
        ]
    return SpeakerGroups(
        background=tuple(sorted(background)), dev=tuple(dev), eval=tuple(eval_)
    )


def _draw_files(paths: list[Path], count: int, rng: np.random.Generator) -> list[Path]:
    """``count`` files spread evenly over the speaker's recording sessions
    (folders: LibriSpeech chapters; VCTK has one), drawn at random within each."""
    sessions: defaultdict[Path, list[Path]] = defaultdict(list)
    for path in paths:
        sessions[path.parent].append(path)
    quota = dict.fromkeys(sessions, 0)
    while sum(quota.values()) < count:
        for session, files in sessions.items():
            if quota[session] < len(files) and sum(quota.values()) < count:
                quota[session] += 1
    drawn = []
    for session, files in sessions.items():
        keep = rng.choice(len(files), size=quota[session], replace=False)
        drawn.extend(files[i] for i in sorted(keep))
    return drawn


def list_utterances(
    speakers: tuple[str, ...],
    config: DataConfig,
    *,
    files_per_speaker: int | None = None,
) -> tuple[Utterance, ...]:
    rng = np.random.default_rng(config.seed)
    utterances: list[Utterance] = []
    for speaker in speakers:
        paths = _audio_paths(speaker, config)
        if files_per_speaker is not None and files_per_speaker < len(paths):
            paths = _draw_files(paths, files_per_speaker, rng)
        utterances.extend(
            Utterance(
                speaker=speaker,
                utterance_id=path.stem.removesuffix(f"_{config.mic}"),
                path=path,
            )
            for path in paths
        )
    return tuple(utterances)


def list_background(
    speakers: tuple[str, ...], config: DataConfig
) -> tuple[Utterance, ...]:
    """Background utterances, capped per speaker with each corpus' own limit."""
    vctk = tuple(s for s in speakers if not _is_librispeech(s))
    librispeech = tuple(s for s in speakers if _is_librispeech(s))
    return list_utterances(
        vctk, config, files_per_speaker=config.background_files_per_speaker
    ) + list_utterances(
        librispeech, config, files_per_speaker=config.librispeech_files_per_speaker
    )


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
