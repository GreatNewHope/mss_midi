"""Map guitar note times onto an editable grid of tapped barlines."""

from __future__ import annotations

import json
import math
import re
from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path

DIVISIONS = 8  # per quarter note, so the finest written value is a 32nd note


def parse_meter(text: str) -> tuple[int, int]:
    match = re.fullmatch(r"([1-9][0-9]?)/(1|2|4|8|16|32)", text)
    if not match:
        raise ValueError(f"Invalid meter {text!r}. Use a value such as 12/8 or 3/4.")
    return int(match[1]), int(match[2])


@dataclass(frozen=True)
class Bar:
    milliseconds: int
    meter: tuple[int, int]

    @property
    def ticks(self) -> int:
        beats, denominator = self.meter
        return beats * 4 * DIVISIONS // denominator


def read_bars(path: Path) -> list[Bar]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError(f"{path} must contain a nonempty list of barlines.")

    bars = []
    meter = None
    for number, item in enumerate(data, 1):
        if not isinstance(item, dict):
            raise TypeError(f"Bar {number} must be a JSON object.")
        seconds = item.get("seconds")
        if (
            type(seconds) not in (int, float)
            or not math.isfinite(seconds)
            or seconds < 0
        ):
            raise ValueError(f"Bar {number} needs a nonnegative time in MIDI seconds.")
        milliseconds = round(seconds * 1000)
        if bars and milliseconds <= bars[-1].milliseconds:
            raise ValueError(f"Bar {number} must come after the previous barline.")
        if "meter" in item:
            if not isinstance(item["meter"], str):
                raise TypeError(f"Bar {number} needs a meter such as 12/8 or 3/4.")
            meter = parse_meter(item["meter"])
        if meter is None:
            raise ValueError("Set the first bar's meter in the barlines JSON.")
        bars.append(Bar(milliseconds, meter))
    return bars


@dataclass(frozen=True)
class BarGrid:
    bars: list[Bar]
    times: list[int]
    ticks: list[int]

    @classmethod
    def through(cls, bars: list[Bar], end: int, quarter_ms: float) -> BarGrid:
        bars = list(bars)
        if len(bars) > 1:
            quarter_ms = (
                (bars[-1].milliseconds - bars[-2].milliseconds)
                * DIVISIONS
                / bars[-2].ticks
            )
        last = bars[-1]
        duration = max(1, round(quarter_ms * last.ticks / DIVISIONS))
        # One extra boundary closes the last measure. Extend the last meter if
        # playback was stopped early or a note rings beyond a tapped bar.
        count = max(1, (end - last.milliseconds + duration - 1) // duration)
        bars.extend(
            Bar(last.milliseconds + index * duration, last.meter)
            for index in range(1, count + 1)
        )
        ticks = [0]
        for bar in bars[:-1]:
            ticks.append(ticks[-1] + bar.ticks)
        return cls(bars, [bar.milliseconds for bar in bars], ticks)

    def at(self, milliseconds: int) -> int:
        index = max(
            0, min(bisect_right(self.times, milliseconds) - 1, len(self.times) - 2)
        )
        fraction = (milliseconds - self.times[index]) / (
            self.times[index + 1] - self.times[index]
        )
        return self.ticks[index] + round(fraction * self.bars[index].ticks)

    def quarter_bpm(self, tick: int) -> float:
        """Return the playback tempo of the bar containing this score tick."""
        index = max(0, min(bisect_right(self.ticks, tick) - 1, len(self.times) - 2))
        milliseconds = self.times[index + 1] - self.times[index]
        return 60_000 * self.bars[index].ticks / (DIVISIONS * milliseconds)


NOTE_VALUES = (
    (32, "whole"),
    (16, "half"),
    (8, "quarter"),
    (4, "eighth"),
    (2, "16th"),
    (1, "32nd"),
)
WRITTEN_VALUES = sorted(
    [(ticks, name, 0) for ticks, name in NOTE_VALUES]
    + [(ticks * 3 // 2, name, 1) for ticks, name in NOTE_VALUES if ticks >= 2],
    reverse=True,
)


def divide_duration(duration: int):
    while duration:
        ticks, name, dots = next(
            value for value in WRITTEN_VALUES if value[0] <= duration
        )
        yield ticks, name, dots
        duration -= ticks
