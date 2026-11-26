"""Load the ASR training and validation splits. Run with --demo for synthetic input."""

import argparse
import hashlib
import io
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch


class Segments:
    def __init__(self, root, split):
        self.root = Path(root).resolve()
        manifest = self.root / "manifests" / f"{split}.jsonl"
        checksum = hashlib.sha256()
        self.rows = []
        with manifest.open("rb") as stream:
            for line in stream:
                checksum.update(line)
                if line.strip():
                    self.rows.append(json.loads(line))
        self.manifest_sha256 = checksum.hexdigest()
        if not self.rows or any(not row.get("text", "").strip() for row in self.rows):
            raise ValueError(f"Empty {split} split or reference")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        sharded = "audio_shard" in row
        member = row["audio_shard"] if sharded else row["audio_filepath"]
        path = (self.root / member).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("Audio must be inside the dataset directory")
        if sharded:
            # Read just this segment from the shared audio file.
            offset, length = row["audio_offset"], row["audio_bytes"]
            if offset < 0 or length <= 0:
                raise ValueError("Invalid shard extent")
            with path.open("rb") as stream:
                stream.seek(offset)
                content = stream.read(length)
            if len(content) != length:
                raise ValueError("Incomplete shard read")
        else:
            content = path.read_bytes()
        if row.get("audio_sha256") and hashlib.sha256(content).hexdigest() != row["audio_sha256"]:
            raise ValueError("Audio checksum mismatch")
        audio, rate = sf.read(io.BytesIO(content), dtype="float32")
        if rate != 16000 or audio.ndim != 1 or not len(audio):
            raise ValueError("Expected a nonempty mono 16 kHz segment")
        return {"audio": torch.from_numpy(audio), "text": row["text"]}


def load_dataset(root=None):
    """Return the same train and validation sets used by the trainer."""
    root = root or os.environ.get("DATA_ROOT")
    if not root:
        raise ValueError("Set DATA_ROOT or run the synthetic example with --demo")
    root = Path(root)
    train, validation = (Segments(root, split) for split in ("train", "validation"))
    train_calls = {r["call_id"] for r in train.rows if "call_id" in r}
    if any(r["call_id"] in train_calls for r in validation.rows if "call_id" in r):
        raise ValueError("A consultation occurs in both splits")
    lock = root / "dataset.lock.json"
    if lock.is_file():
        splits = json.loads(lock.read_text(encoding="utf-8")).get("splits", {})
        for name, dataset in (("train", train), ("validation", validation)):
            expected = splits.get(name, {}).get("manifest_sha256")
            if expected is not None and dataset.manifest_sha256 != expected:
                raise ValueError(f"Checksum mismatch for the {name} manifest")
    return train, validation


def show_example(root=None):
    train, validation = load_dataset(root)
    for name, split in (("train", train), ("validation", validation)):
        example = split[0]
        print(f"{name}: {len(split):,} segments, first waveform {example['audio'].numel()} samples at 16 kHz")
        print(f"manifest SHA-256: {split.manifest_sha256}")


def synthetic_example():
    # A short tone exercises both storage formats without sharing speech.
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        (root / "manifests").mkdir()
        for i, name in enumerate(("train", "validation")):
            audio = 0.2 * np.sin(2 * np.pi * (220 + 110 * i) * np.arange(1600) / 16000)
            wav = io.BytesIO()
            sf.write(wav, audio, 16000, format="WAV", subtype="PCM_16")
            content = wav.getvalue()
            row = {"call_id": name, "text": "synthetic tone", "audio_sha256": hashlib.sha256(content).hexdigest()}
            if name == "train":
                (root / "tone.wav").write_bytes(content)
                row["audio_filepath"] = "tone.wav"
            else:
                prefix = b"demo"
                (root / "tones.bin").write_bytes(prefix + content)
                row.update(audio_shard="tones.bin", audio_offset=len(prefix), audio_bytes=len(content))
            (root / "manifests" / f"{name}.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
        show_example(root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="Use temporary synthetic tones")
    if parser.parse_args().demo:
        synthetic_example()
    else:
        show_example()
