"""Play a piano stem and collect timed bar anchors with the arrow keys."""

from __future__ import annotations

import argparse
import math
import os
import select
import sys
import termios
import time
import tty
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager, nullcontext
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

PLAYBACK_KEYS = {
    b" ": "play",
    b"\x7f": "undo",
    b"\x08": "undo",
    b"q": "quit",
}
KEYS = {
    **PLAYBACK_KEYS,
    b"\x1b[A": "bar",
    b"\x1bOA": "bar",
    b"\x1b[B": "beat",
    b"\x1bOB": "beat",
}


def load_samples(path: Path) -> tuple[np.ndarray, int]:
    if path.suffix.lower() in {".mid", ".midi"}:
        import numpy as np
        import pretty_midi

        sample_rate = 44100
        # Use the MIDI tempo map and a few harmonics to make the attacks audible.
        midi = pretty_midi.PrettyMIDI(str(path))
        samples = midi.synthesize(
            fs=sample_rate,
            wave=lambda phase: np.sin(phase) + 0.4 * np.sin(2 * phase),
        )
        return samples.astype(np.float32)[:, None], sample_rate

    import soundfile as sf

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
            import sounddevice as sd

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


def decode_keys(
    buffer: bytes, bindings: dict[bytes, str] = KEYS
) -> tuple[list[str], bytes]:
    actions = []
    while buffer:
        match = next((key for key in bindings if buffer.startswith(key)), None)
        if match is not None:
            actions.append(bindings[match])
            buffer = buffer[len(match) :]
        elif any(key.startswith(buffer) for key in bindings):
            break
        else:
            buffer = buffer[1:]
    return actions, buffer


@contextmanager
def audio_stream(playback: Playback):
    import sounddevice as sd

    try:
        with closing(
            sd.OutputStream(
                samplerate=playback.sample_rate,
                channels=playback.samples.shape[1],
                dtype="float32",
                callback=playback.callback,
            )
        ) as stream:
            yield stream
    except sd.PortAudioError as error:
        raise RuntimeError(f"Audio playback failed: {error}") from error


def playback_actions(
    playback: Playback | None,
    bindings: dict[bytes, str],
    describe: Callable[[], str],
    *,
    autoplay: bool = False,
    timer_start: float = 0.0,
) -> Iterator[tuple[str, float, bool]]:
    """Yield timestamped actions against an audio stream or a silent clock."""
    pending = b""
    paused = playback is not None and not autoplay
    with (
        open("/dev/tty", "rb", buffering=0) as terminal,
        audio_stream(playback) if playback is not None else nullcontext() as stream,
    ):
        fd = terminal.fileno()
        terminal_settings = termios.tcgetattr(fd)
        previous_status = ""
        try:
            tty.setcbreak(fd)
            started_at = time.monotonic()
            if autoplay and stream is not None:
                stream.start()

            def position():
                if playback is None:
                    return timer_start + time.monotonic() - started_at
                return playback.position(stream.time)

            while stream is None or paused or stream.active:
                state = (
                    "Timer  "
                    if stream is None
                    else ("Paused " if paused else "Playing")
                )
                status = f"{state} {position():7.2f}s | {describe()}"
                if status != previous_status:
                    print(f"\r{status}\x1b[K", end="", file=sys.stderr, flush=True)
                    previous_status = status
                if not select.select([fd], [], [], 0.05)[0]:
                    continue
                data = os.read(fd, 128)
                if not data:
                    return
                actions, pending = decode_keys(pending + data, bindings)
                for action in actions:
                    if action == "quit":
                        return
                    if action == "play":
                        if playback is None:
                            continue
                        if paused and playback.cursor < len(playback.samples):
                            playback.resume_frame = playback.cursor
                            stream.start()
                            paused = False
                        elif not paused:
                            stream.stop()
                            playback.scheduled = None
                            paused = True
                    else:
                        yield action, position(), paused
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, terminal_settings)
            print("\r\x1b[K", end="", file=sys.stderr, flush=True)


def tap(playback: Playback, first_bar: int) -> list[list[int]]:
    bars: list[list[int]] = []

    def describe():
        beat = len(bars[-1]) if bars else 0
        bar = first_bar + max(0, len(bars) - 1)
        return f"Bar {bar} | Beat {beat}"

    print(
        "Space play/pause | ↑ bar start | ↓ next beat | Backspace undo | q finish",
        file=sys.stderr,
    )
    with closing(playback_actions(playback, KEYS, describe)) as actions:
        for action, position, paused in actions:
            if action == "undo" and bars:
                bars[-1].pop()
                if not bars[-1]:
                    bars.pop()
            elif not paused and action == "bar":
                milliseconds = round(position * 1000)
                if not bars or milliseconds > bars[-1][0]:
                    bars.append([milliseconds])
            elif not paused and action == "beat" and bars:
                bars[-1].append(round(position * 1000))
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
    except (OSError, RuntimeError, ValueError) as error:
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
