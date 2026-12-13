"""Play a piano stem and collect timed bar anchors with the arrow keys."""

from __future__ import annotations

import argparse
import math
import os
import select
import sys
import termios
import tty
from contextlib import closing
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf

KEYS = {
    b"\x1b[A": "bar",
    b"\x1bOA": "bar",
    b"\x1b[B": "beat",
    b"\x1bOB": "beat",
    b" ": "play",
    b"\x7f": "undo",
    b"\x08": "undo",
    b"q": "quit",
}


def load_samples(path: Path) -> tuple[np.ndarray, int]:
    if path.suffix.lower() in {".mid", ".midi"}:
        import pretty_midi

        sample_rate = 44100
        # Use the MIDI tempo map and a few harmonics to make the attacks audible.
        midi = pretty_midi.PrettyMIDI(str(path))
        samples = midi.synthesize(
            fs=sample_rate,
            wave=lambda phase: np.sin(phase) + 0.4 * np.sin(2 * phase),
        )
        return samples.astype(np.float32)[:, None], sample_rate

    samples, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    if samples.shape[1] > 2:
        samples = samples.mean(axis=1, keepdims=True)
    return samples, sample_rate


class Playback:
    def __init__(self, samples: np.ndarray, sample_rate: int, start_frame: int):
        self.samples = samples
        self.sample_rate = sample_rate
        self.cursor = start_frame
        self.resume_frame = start_frame
        self.scheduled: tuple[int, float] | None = None

    def callback(self, output, frames, timing, _status) -> None:
        start = self.cursor
        stop = min(start + frames, len(self.samples))
        output[: stop - start] = self.samples[start:stop]
        output[stop - start :].fill(0)
        self.scheduled = (start, timing.outputBufferDacTime)
        self.cursor = stop
        if stop == len(self.samples):
            raise sd.CallbackStop

    def position(self, stream_time: float) -> float:
        packet = self.scheduled
        if packet is None:
            return self.cursor / self.sample_rate
        frame, dac_time = packet
        seconds = frame / self.sample_rate + stream_time - dac_time
        return min(
            max(seconds, self.resume_frame / self.sample_rate),
            len(self.samples) / self.sample_rate,
        )


def decode_keys(buffer: bytes) -> tuple[list[str], bytes]:
    actions = []
    while buffer:
        match = next((key for key in KEYS if buffer.startswith(key)), None)
        if match is not None:
            actions.append(KEYS[match])
            buffer = buffer[len(match) :]
        elif any(key.startswith(buffer) for key in KEYS):
            break
        else:
            buffer = buffer[1:]
    return actions, buffer


def tap(playback: Playback, first_bar: int) -> list[list[int]]:
    bars: list[list[int]] = []
    pending = b""
    paused = True
    print(
        "Space play/pause | ↑ bar start | ↓ next beat | Backspace undo | q finish",
        file=sys.stderr,
    )
    with (
        open("/dev/tty", "rb", buffering=0) as terminal,
        closing(
            sd.OutputStream(
                samplerate=playback.sample_rate,
                channels=playback.samples.shape[1],
                dtype="float32",
                callback=playback.callback,
            )
        ) as stream,
    ):
        fd = terminal.fileno()
        terminal_settings = termios.tcgetattr(fd)
        previous_status = ""
        try:
            tty.setcbreak(fd)
            while paused or stream.active:
                position = playback.position(stream.time)
                state = "Paused " if paused else "Playing"
                beat = len(bars[-1]) if bars else 0
                bar = first_bar + max(0, len(bars) - 1)
                status = f"{state} {position:7.2f}s | Bar {bar} | Beat {beat}"
                if status != previous_status:
                    print(f"\r{status}\x1b[K", end="", file=sys.stderr, flush=True)
                    previous_status = status
                if not select.select([fd], [], [], 0.05)[0]:
                    continue
                data = os.read(fd, 128)
                if not data:
                    return bars
                actions, pending = decode_keys(pending + data)
                for action in actions:
                    position = playback.position(stream.time)
                    if action == "quit":
                        return bars
                    if action == "play":
                        if paused and playback.cursor < len(playback.samples):
                            playback.resume_frame = playback.cursor
                            stream.start()
                            paused = False
                        elif not paused:
                            stream.stop()
                            playback.scheduled = None
                            paused = True
                    elif action == "undo" and bars:
                        bars[-1].pop()
                        if not bars[-1]:
                            bars.pop()
                    elif not paused and action == "bar":
                        milliseconds = round(position * 1000)
                        if not bars or milliseconds > bars[-1][0]:
                            bars.append([milliseconds])
                    elif not paused and action == "beat" and bars:
                        bars[-1].append(round(position * 1000))
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, terminal_settings)
            print("\r\x1b[K", end="", file=sys.stderr, flush=True)
    return bars


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Audio or MIDI file")
    parser.add_argument(
        "--start", type=float, default=0, help="Playback start in seconds"
    )
    parser.add_argument(
        "--bar", type=int, default=1, help="Number for the first tapped bar"
    )
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error(f"Input is not a file: {args.input}")
    if not math.isfinite(args.start) or args.start < 0 or args.bar < 1:
        parser.error("Use a nonnegative start time and a bar number from 1.")

    try:
        samples, sample_rate = load_samples(args.input)
        start_frame = int(args.start * sample_rate)
        if start_frame >= len(samples):
            parser.error("The start time must be before the end of the file.")
        bars = tap(Playback(samples, sample_rate, start_frame), args.bar)
    except KeyboardInterrupt:
        parser.exit(130)
    except (OSError, RuntimeError, ValueError, sd.PortAudioError) as error:
        parser.exit(1, f"Could not tap piano anchors: {error}\n")
    if bars:
        print(
            ",".join(
                f"{bar}=~{beats[0] / 1000:.3f}"
                for bar, beats in enumerate(bars, args.bar)
            )
        )


if __name__ == "__main__":
    main()
