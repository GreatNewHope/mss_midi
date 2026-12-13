"""Extract selected stems from a song with six-stem BS-RoFormer SW."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

from pipeline import decode_to_wav, resolve_device, run

SUPPORTED_STEMS = ("vocals", "piano", "guitar", "bass", "drums", "other")
VOCAL_ALIASES = {"voice": "vocals", "voices": "vocals", "vocal": "vocals"}
MODEL_URL = "https://huggingface.co/enerjazzer/BS-ROFO-SW-Fixed/resolve/a443a2985534b3bc815ef54a5d446c6a0390f974"
CHECKPOINT = ("BS-Rofo-SW-Fixed.ckpt", "24e7d35ee9c64415673d3fd33e06a67cac2c103c5df6267ba1576459c775916e")
CONFIG = ("BS-Rofo-SW-Fixed.yaml", "f9fada9f94e5ba2d2e4600196299459294bc5f532b314c209cc156ac63e4329b")


def parse_stems(value: str) -> list[str]:
    tokens = value.lower().replace(",", " ").split()
    stems = dict.fromkeys(VOCAL_ALIASES.get(token, token) for token in tokens)
    unknown = stems.keys() - set(SUPPORTED_STEMS)
    choices = ", ".join(SUPPORTED_STEMS)
    if not stems:
        raise argparse.ArgumentTypeError(f"Select at least one stem from {choices}")
    if unknown:
        raise argparse.ArgumentTypeError(f"Unknown stems: {', '.join(sorted(unknown))}. Choose from {choices}")
    return list(stems)


def model_file(cache_dir: Path, filename: str, sha256: str) -> Path:
    path = cache_dir / filename
    if not path.is_file():
        cache_dir.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(f"{MODEL_URL}/{filename}", str(path), hash_prefix=sha256)
    return path


def separate(args: argparse.Namespace) -> None:
    source = args.input.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    repo = args.mss_repo.expanduser().resolve()
    inference = repo / "inference.py"
    if not source.is_file():
        raise FileNotFoundError(f"Input song not found: {source}")
    if not inference.is_file():
        raise FileNotFoundError(f"Music-Source-Separation-Training inference script not found in {repo}")
    destinations = [output_dir / f"{stem}.wav" for stem in args.stems]
    for destination in destinations:
        if destination.resolve() == source:
            raise ValueError(f"Choose an output directory that won't overwrite the input song: {source}")
        if destination.is_dir():
            raise IsADirectoryError(f"Stem output is a directory: {destination}")

    device = resolve_device(args.device)
    cache_dir = args.cache_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".bs-roformer-sw-", dir=output_dir) as temporary_dir:
        work_dir = Path(temporary_dir)
        staged_song = work_dir / "input" / "song.wav"
        decode_to_wav(source, staged_song)

        config = model_file(cache_dir, *CONFIG)
        checkpoint = model_file(cache_dir, *CHECKPOINT)

        estimates = work_dir / "estimates"
        command = [
            sys.executable, str(inference),
            "--model_type", "bs_roformer",
            "--config_path", str(config),
            "--start_check_point", str(checkpoint),
            "--input_folder", str(staged_song.parent),
            "--store_dir", str(estimates),
            "--pcm_type", "FLOAT",
            "--filename_template", "{instr}",
        ]
        env = os.environ.copy()
        if device == "cpu":
            command.append("--force_cpu")
        elif device == "mps":
            env["CUDA_VISIBLE_DEVICES"] = ""
        run(command, cwd=repo, env=env)

        missing = [path.name for path in destinations if not (estimates / path.name).is_file()]
        if missing:
            raise RuntimeError(f"BS-RoFormer SW did not produce: {', '.join(missing)}")
        for destination in destinations:
            (estimates / destination.name).replace(destination)
            print(f"Wrote {destination}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Original song mix")
    parser.add_argument("--stems", type=parse_stems, required=True, help="Quoted list separated by spaces or commas")
    parser.add_argument("--mss-repo", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    args = parser.parse_args()
    try:
        separate(args)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
