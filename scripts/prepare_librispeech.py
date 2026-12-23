"""Download and prepare speaker-disjoint LibriSpeech WAV splits for TraceMark training.

Converts FLAC files to 16 kHz mono WAV and splits strictly by speaker ID into
train / val / test directories so evaluation never leaks training speakers.
"""
from __future__ import annotations

import argparse
import tarfile
import urllib.request
from pathlib import Path
import soundfile as sf

LIBRISPEECH_DEV_CLEAN = "https://www.openslr.org/resources/12/dev-clean.tar.gz"
LIBRISPEECH_TRAIN_100 = "https://www.openslr.org/resources/12/train-clean-100.tar.gz"


def prepare(subset: str, output_root: Path, max_files: int | None = None) -> None:
    url = LIBRISPEECH_DEV_CLEAN if subset == "dev-clean" else LIBRISPEECH_TRAIN_100
    archive = output_root / f"{subset}.tar.gz"
    output_root.mkdir(parents=True, exist_ok=True)

    if not archive.exists():
        print(f"Downloading {url} -> {archive} ...")
        urllib.request.urlretrieve(url, archive)

    extract_dir = output_root / "_extracted"
    if not (extract_dir / "LibriSpeech" / subset).exists():
        print(f"Extracting {archive} ...")
        with tarfile.open(archive, "r:gz") as tf:
            tf.extractall(extract_dir)

    src_root = extract_dir / "LibriSpeech" / subset
    speakers = sorted([p for p in src_root.iterdir() if p.is_dir()], key=lambda p: p.name)
    n = len(speakers)
    val_cut = max(1, int(n * 0.8))
    test_cut = max(val_cut + 1, int(n * 0.9))

    splits = {
        "train": speakers[:val_cut],
        "val": speakers[val_cut:test_cut],
        "test": speakers[test_cut:],
    }

    written = 0
    for split_name, spk_dirs in splits.items():
        out_dir = output_root / split_name
        out_dir.mkdir(parents=True, exist_ok=True)
        for spk in spk_dirs:
            for flac in sorted(spk.rglob("*.flac")):
                if max_files and written >= max_files:
                    print(f"Reached max_files={max_files}; done.")
                    return
                wav_path = out_dir / f"{spk.name}_{flac.stem}.wav"
                if not wav_path.exists():
                    audio, sr = sf.read(flac, dtype="float32")
                    sf.write(wav_path, audio, sr, subtype="PCM_16")
                written += 1
    print(f"Prepared {written} speaker-disjoint WAV clips under {output_root}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset", choices=["dev-clean", "train-clean-100"], default="dev-clean")
    parser.add_argument("--output", type=str, default="data/raw")
    parser.add_argument("--max-files", type=int, default=None)
    args = parser.parse_args()
    prepare(args.subset, Path(args.output), args.max_files)
