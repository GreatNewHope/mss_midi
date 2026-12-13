"""Transcribe an isolated piano stem into sheet music and score MIDI."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import moduleconf
import pretty_midi
import soxr
import torch
import transkun
from transkun.Data import writeMidi

from audio_io import load_audio
from piano_notation import add_notation_arguments, engrave

PM2S_REVISION = "9586f91cd16aaa50dbb82f720f6a34a3e0186f47"


def load_pm2s(cache_dir: Path):
    cache_dir.mkdir(parents=True, exist_ok=True)
    source = cache_dir / f"PM2S-{PM2S_REVISION}.zip"
    if not source.is_file():
        torch.hub.download_url_to_file(
            f"https://codeload.github.com/cheriell/PM2S/zip/{PM2S_REVISION}",
            str(source),
        )
    sys.path.insert(0, f"{source}/PM2S-{PM2S_REVISION}")
    from pm2s import CRNNJointPM2S
    from pm2s.constants import model_state_dict_paths

    weights = {}
    for model in ("beat", "hand_part", "key_signature", "time_signature"):
        filename = Path(model_state_dict_paths[model]["state_dict_path"]).name
        checkpoint = cache_dir / filename
        if not checkpoint.is_file():
            torch.hub.download_url_to_file(
                f"https://zenodo.org/api/records/10520196/files/{filename}/content",
                str(checkpoint),
            )
        weights[model] = str(checkpoint)

    return CRNNJointPM2S(
        model_path_beat=weights["beat"],
        model_path_hand_part=weights["hand_part"],
        model_path_key_sig=weights["key_signature"],
        model_path_time_sig=weights["time_signature"],
    )


@torch.no_grad()
def transcribe(
    input_path: Path, output_dir: Path, cache_dir: Path, device: str
) -> Path:
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested but is unavailable. Use PIANO_DEVICE=cpu."
        )

    waveform, sample_rate = load_audio(input_path)
    if waveform.numel() == 0:
        raise ValueError(f"{input_path} contains no audio samples.")

    print(f"Transcribing {input_path} with Transkun v2 on {device}", flush=True)
    pretrained = Path(transkun.__file__).parent / "pretrained"
    config = moduleconf.parseFromFile(str(pretrained / "2.0.conf"))["Model"]
    model = config.module.TransKun(conf=config.config)
    checkpoint = torch.load(
        pretrained / "2.0.pt", map_location="cpu", weights_only=True
    )
    state = (
        checkpoint["best_state_dict"]
        if "best_state_dict" in checkpoint
        else checkpoint["state_dict"]
    )
    model.load_state_dict(state, strict=False)
    model.to(device).eval()

    samples = waveform.T.contiguous()
    if sample_rate != model.fs:
        samples = torch.from_numpy(
            soxr.resample(samples.numpy(), sample_rate, model.fs)
        )
    performance = writeMidi(
        model.transcribe(samples.to(device), discardSecondHalf=False)
    )
    if not any(instrument.notes for instrument in performance.instruments):
        raise ValueError("Transkun detected no piano notes in the stem.")

    output_dir.mkdir(parents=True, exist_ok=True)
    score_path = output_dir / f"{input_path.stem}.score.mid"
    with TemporaryDirectory(dir=output_dir) as work_dir:
        performance_path = Path(work_dir) / "performance.mid"
        temporary_score = Path(work_dir) / "score.mid"
        performance.write(str(performance_path))

        print("Converting performance MIDI to score MIDI with PM2S", flush=True)
        pm2s = load_pm2s(cache_dir.resolve())
        # PM2S requires an explicit end time after the last note to include it.
        try:
            pm2s.convert(
                str(performance_path),
                str(temporary_score),
                end_time=pretty_midi.PrettyMIDI(str(performance_path)).get_end_time()
                + 1,
            )
        except (AssertionError, IndexError, ValueError, ZeroDivisionError) as error:
            raise RuntimeError(
                f"PM2S could not build a score from the detected notes: {error}"
            ) from error
        if not any(
            track.notes
            for track in pretty_midi.PrettyMIDI(str(temporary_score)).instruments
        ):
            raise RuntimeError("PM2S produced a score with no notes.")
        temporary_score.replace(score_path)

    return score_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Isolated piano stem audio file")
    parser.add_argument("--output-dir", type=Path, default=Path("run_piano_score"))
    parser.add_argument(
        "--cache-dir", type=Path, default=Path("third_party/piano-score")
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    add_notation_arguments(parser)
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error(f"Input is not an audio file: {args.input}")

    try:
        score_path = transcribe(
            args.input, args.output_dir, args.cache_dir, args.device
        )
        print(f"Score MIDI: {score_path}")
        sheet_path = args.output_dir / f"{args.input.stem}.musicxml"
        engrave(
            score_path,
            sheet_path,
            args.key,
            args.time_signature,
            args.tempo,
            args.grid,
            args.input.stem,
            args.bar_anchors,
        )
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Piano transcription failed: {error}\n")
    print(f"Piano sheet music: {sheet_path}")


if __name__ == "__main__":
    main()
