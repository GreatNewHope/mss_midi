"""Find an audible attack to align independently captured guitar taps."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import soundfile as sf


def find_transient(path: Path, near: float, radius: float) -> float:
    """Return the onset of the first prominent attack near an audio timestamp."""
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError(
            "The transient search window must be a positive number of seconds."
        )

    with sf.SoundFile(path) as audio:
        rate = audio.samplerate
        left = max(0, math.floor((near - radius - 0.08) * rate))
        right = min(len(audio), math.ceil((near + radius + 0.08) * rate))
        if left >= right:
            raise ValueError("The first bar tap is outside the sync audio.")
        audio.seek(left)
        samples = audio.read(right - left, dtype="float32", always_2d=True)

    window_size = round(rate * 0.012)
    hop = max(1, round(rate * 0.002))
    if len(samples) <= window_size:
        raise ValueError(
            "The sync audio is too short to find an attack near the first bar."
        )

    # Give a start-of-file attack a baseline too.
    padding = round(0.025 * rate)
    if left == 0:
        samples = np.pad(samples, ((padding, 0), (0, 0)))
        left -= padding

    frames = np.lib.stride_tricks.sliding_window_view(samples, window_size, axis=0)[
        ::hop
    ]
    window = np.hanning(window_size)
    # Analyze channels independently so stereo phase cancellation cannot hide an attack.
    spectrum = np.abs(np.fft.rfft(frames * window, axis=-1)) / window.sum()
    bands = np.fft.rfftfreq(window_size, 1 / rate) >= 120
    levels = np.log1p(1500 * spectrum[..., bands])
    flux = np.maximum(0, np.diff(levels, axis=0)).mean(axis=(1, 2))
    times = (left + window_size / 2 + np.arange(1, len(frames)) * hop) / rate
    inside = (times >= max(-0.006, near - radius)) & (times <= near + radius)
    if not np.any(inside):
        raise ValueError(
            "The sync audio is too short to find an attack near the first bar."
        )

    baseline = np.median(flux[inside])
    deviation = np.median(np.abs(flux[inside] - baseline))
    contrast = np.max(flux[inside]) - baseline
    threshold = baseline + max(0.01, 5 * deviation, 0.65 * contrast)
    peaks = (
        np.flatnonzero(
            inside[1:-1]
            & (flux[1:-1] >= threshold)
            & (flux[1:-1] > flux[:-2])
            & (flux[1:-1] >= flux[2:])
        )
        + 1
    )
    if not len(peaks):
        raise ValueError(
            f"No clear transient within {radius:g}s of the first bar tap at {near:.3f}s. "
            "Check the sync audio or adjust GUITAR_SYNC_WINDOW."
        )

    # Refine the windowed peak with the first strong rise in 1 ms audio blocks.
    peak_sample = round(times[peaks[0]] * rate) - left
    start = max(0, peak_sample - round(0.020 * rate))
    stop = min(len(samples), peak_sample + round(0.012 * rate))
    block = max(1, round(0.001 * rate))
    difference = np.diff(samples[start:stop], axis=0)
    blocks = difference[: len(difference) // block * block].reshape(
        -1, block, samples.shape[1]
    )
    energy = np.sqrt(np.mean(blocks**2, axis=(1, 2)))
    floor = np.median(energy[: min(6, len(energy))])
    rise = floor + 0.20 * (np.max(energy) - floor)
    block_index = np.flatnonzero(energy >= rise)[0]
    return max(0.0, (left + start + block * block_index) / rate)
