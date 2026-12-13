"""Engrave a simplified piano score from PM2S's two-track MIDI."""

from __future__ import annotations

import argparse
import math
import sys
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import numpy as np
import pretty_midi
from music21 import (
    chord,
    clef,
    harmony,
    instrument,
    key,
    layout,
    metadata,
    meter,
    note,
    pitch,
    stream,
    tempo,
)
from music21.exceptions21 import Music21Exception

CHORD_INTERVALS = {
    "major": (0, 4, 7),
    "minor": (0, 3, 7),
    "diminished": (0, 3, 6),
    "augmented": (0, 4, 8),
    "dominant-seventh": (0, 4, 7, 10),
    "major-seventh": (0, 4, 7, 11),
    "minor-seventh": (0, 3, 7, 10),
    "half-diminished-seventh": (0, 3, 6, 10),
    "diminished-seventh": (0, 3, 6, 9),
}

# Onset and end use integer subdivisions of a quarter note.
HandNotes = list[tuple[int, int, int]]


def parse_meter(value: str) -> meter.TimeSignature:
    if value.lower() in {"common", "cut"}:
        return meter.TimeSignature(value.lower())
    numerator, _, denominator = value.partition("/")
    if (
        not numerator.isdecimal()
        or int(numerator) < 1
        or denominator not in {"1", "2", "4", "8", "16", "32"}
    ):
        raise argparse.ArgumentTypeError(
            "Use common, cut, or a time signature such as 3/4 or 6/8."
        )
    return meter.TimeSignature(value)


def parse_key(value: str) -> key.Key | None:
    if value.lower() == "auto":
        return None
    fields = value.split()
    tonic = fields[0].replace("♭", "-").replace("♯", "#") if fields else ""
    if len(tonic) > 1 and tonic.endswith("b"):
        tonic = tonic[:-1] + "-"
    mode = fields[1].lower() if len(fields) == 2 else None
    if len(fields) > 2 or not tonic or mode not in (None, "major", "minor"):
        raise argparse.ArgumentTypeError("Use a key such as C, Bb major, or F# minor.")
    try:
        return key.Key(tonic, mode)
    except Music21Exception as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def positive_tempo(value: str) -> float:
    bpm = float(value)
    if not math.isfinite(bpm) or bpm <= 0:
        raise ValueError("Tempo must be a positive number.")
    return bpm


@dataclass(frozen=True)
class BarAnchor:
    bar: int | None
    timestamp: float
    approximate: bool
    tapped: bool = False


def parse_bar_anchors(value: str) -> list[BarAnchor]:
    """Parse optional bar numbers and whole-second or exact timestamps."""
    anchors = []
    last_number = 0
    for pair in value.split(","):
        bar, separator, timestamp = pair.strip().rpartition("=")
        tapped = timestamp.startswith("~")
        timestamp = timestamp.removeprefix("~")
        try:
            bar_number = int(bar) if separator else None
            minutes, separator, seconds = timestamp.partition(":")
            time = 60 * int(minutes) + float(seconds) if separator else float(timestamp)
        except ValueError as error:
            raise argparse.ArgumentTypeError(
                "Use timestamps such as 0:46, optionally with a bar number like 13=0:46."
            ) from error
        if not math.isfinite(time) or time < 0:
            raise argparse.ArgumentTypeError("Use nonnegative timestamps.")
        if anchors and time <= anchors[-1].timestamp:
            raise argparse.ArgumentTypeError("Anchor timestamps must increase.")
        if bar_number is not None:
            if bar_number <= last_number:
                raise argparse.ArgumentTypeError(
                    "Explicit bar numbers must increase from 1."
                )
            last_number = bar_number
        if tapped and bar_number is None:
            raise argparse.ArgumentTypeError(
                "A timed tap needs a bar number, such as 13=~46.320."
            )
        anchors.append(
            BarAnchor(bar_number, time, not tapped and "." not in timestamp, tapped)
        )
    return anchors


def add_notation_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--key", type=parse_key, help="Key, e.g. C or Bb minor (default: PM2S estimate)"
    )
    parser.add_argument("--time-signature", type=parse_meter, default="common")
    parser.add_argument("--tempo", type=positive_tempo, help="Quarter notes per minute")
    parser.add_argument(
        "--bar-anchors",
        type=parse_bar_anchors,
        default=(),
        help="Downbeats in the recording, e.g. 13=0:46 or a timed tap 13=~46.320.",
    )
    parser.add_argument(
        "--grid",
        type=int,
        choices=(4, 8, 16, 32),
        default=8,
        help="Smallest printed note value",
    )


def pm2s_beat_times(midi: pretty_midi.PrettyMIDI) -> list[float]:
    resolution = midi.resolution
    last_tick = midi.time_to_tick(midi.get_end_time())
    return [
        midi.tick_to_time(tick) for tick in range(0, last_tick + resolution, resolution)
    ]


def beat_positions(
    durations: list[float], nominal_period: float, meter_denominator: int
) -> np.ndarray:
    """Recover quarter-note positions when PM2S changes pulse levels."""
    periods = [span / max(1, round(span / nominal_period)) for span in durations]
    units = []
    for index, span in enumerate(durations):
        # A median of nearby normalized periods follows gradual tempo changes.
        nearby = periods[max(0, index - 4) : index + 5]
        period = median(
            [
                nominal_period,
                *(
                    candidate
                    for candidate in nearby
                    if 0.78 * nominal_period <= candidate <= 1.25 * nominal_period
                ),
            ]
        )
        beats = span / period
        if meter_denominator > 4:
            quantum = 4 / meter_denominator
            units.append(quantum * max(1, round(beats / quantum)))
        else:
            units.append(0.5 if beats < 0.72 else max(1, round(beats)))
    return np.r_[0, np.cumsum(units)]


def resolve_bar_anchors(
    anchors: Sequence[BarAnchor],
    notes: Sequence[pretty_midi.Note],
    beat_times: list[float],
    positions: np.ndarray,
    bar_length: float,
) -> list[tuple[int, float]]:
    attacks = defaultdict(list)
    for event in notes:
        attacks[event.start].append(event.pitch)
    first_attack = min(attacks)
    resolved = []
    for anchor in anchors:
        previous_bar, previous_time = resolved[-1] if resolved else (1, first_attack)
        reference = np.interp(previous_time, beat_times, positions)
        timestamp = anchor.timestamp
        if anchor.tapped:
            # A tap typically follows the attack a listener hears. Search
            # across second boundaries and keep taps on rests as timed.
            candidates = [
                onset
                for onset in attacks
                if timestamp - 0.25 <= onset <= timestamp + 0.08
                and (not resolved or onset > previous_time)
            ]
            if candidates:
                timestamp = min(
                    candidates, key=lambda onset: abs(onset - (anchor.timestamp - 0.12))
                )
        elif anchor.approximate:
            candidates = [
                onset for onset in attacks if timestamp <= onset < timestamp + 1
            ]
            # A listener can pause just after the display rolls to the next second.
            if (
                not resolved
                and anchor.bar in (None, 1)
                and timestamp - 0.25 <= first_attack < timestamp
            ):
                timestamp = first_attack
            elif candidates:
                # Prefer attacks near a predicted downbeat, using bass and
                # simultaneity to choose among attacks with a similar phase.
                phases = {}
                for onset in candidates:
                    beats = np.interp(onset, beat_times, positions) - reference
                    phases[onset] = abs(beats - round(beats / bar_length) * bar_length)
                nearest = min(phases.values())
                timestamp = min(
                    (onset for onset in candidates if phases[onset] <= nearest + 0.25),
                    key=lambda onset: (
                        min(attacks[onset]),
                        -len(attacks[onset]),
                        onset,
                    ),
                )
            else:
                label = f"bar {anchor.bar} at " if anchor.bar is not None else ""
                print(
                    f"Skipping anchor {label}{anchor.timestamp:g}s: no MIDI attack in that second.",
                    file=sys.stderr,
                )
                continue
        elapsed = np.interp(timestamp, beat_times, positions) - reference
        bar = (
            anchor.bar
            if anchor.bar is not None
            else previous_bar + round(elapsed / bar_length)
        )
        if bar < 1 or resolved and (bar <= previous_bar or timestamp <= previous_time):
            raise ValueError(
                f"Downbeat near {anchor.timestamp:g}s does not advance to a new bar."
            )
        if anchor.approximate or anchor.tapped or anchor.bar is None:
            print(
                f"Bar {bar}: {anchor.timestamp:g}s → score anchor at {timestamp:.3f}s",
                flush=True,
            )
        resolved.append((bar, timestamp))
    return resolved


def align_bar_anchors(
    positions: np.ndarray,
    beat_times: list[float],
    origin: float,
    performance_end: float,
    bar_length: float,
    anchors: Sequence[tuple[int, float]],
    tapped_bars: frozenset[int] = frozenset(),
) -> tuple[np.ndarray, np.ndarray]:
    # Interpolate through each supplied downbeat, retaining the estimated
    # relative timing inside each span and the same beat rate after the last.
    if not anchors or anchors[0][0] != 1:
        anchors = ((1, origin), *anchors)
    if any(timestamp >= performance_end for _, timestamp in anchors):
        raise ValueError("Bar anchors must fall before the last piano note ends.")
    if len(anchors) > 1 and anchors[1][1] <= anchors[0][1]:
        raise ValueError("Later bar anchors must follow the start of bar 1.")
    anchor_times = [timestamp for _, timestamp in anchors]
    times = np.union1d(beat_times, anchor_times)
    raw_beats = np.interp(times, beat_times, positions)
    source_beats = np.interp(anchor_times, beat_times, positions)
    target_beats = np.array([(bar - 1) * bar_length for bar, _ in anchors])
    conflicts = []
    timed_spans = []
    for index, (source_span, target_span) in enumerate(
        zip(np.diff(source_beats), np.diff(target_beats))
    ):
        ratio = target_span / source_span
        if ratio > 1.35 or ratio < 0.75:
            start_bar, _ = anchors[index]
            end_bar, _ = anchors[index + 1]
            if end_bar == start_bar + 1 and {start_bar, end_bar} <= tapped_bars:
                timed_spans.append(index)
                print(
                    f"Bar {start_bar}: using the tapped bar duration across a beat-grid change.",
                    file=sys.stderr,
                )
                continue
            conflicts.append(
                f"Bars {start_bar}–{end_bar} request "
                f"{target_span:g} beats, but the MIDI beat grid estimates {source_span:.1f}."
            )
    if conflicts:
        raise ValueError(
            "\n".join(
                [
                    *conflicts,
                    "Use timestamp-only guides to infer the bar numbers, or check the numbered anchors.",
                ]
            )
        )
    mapped_beats = np.interp(raw_beats, source_beats, target_beats)
    for index in timed_spans:
        start, end = anchor_times[index : index + 2]
        inside = (start < times) & (times < end)
        mapped_beats[inside] = np.interp(
            times[inside], [start, end], target_beats[index : index + 2]
        )
    for index in (0, -1):
        outside = (
            raw_beats < source_beats[index]
            if index == 0
            else raw_beats > source_beats[index]
        )
        mapped_beats[outside] = (
            raw_beats[outside] - source_beats[index] + target_beats[index]
        )
    return times, mapped_beats


def shorten_pickup(staff: stream.PartStaff, padding: float) -> None:
    measures = list(staff.getElementsByClass(stream.Measure))
    pickup = measures[0]
    for event in list(pickup.notesAndRests):
        start = event.offset
        end = start + event.quarterLength
        if end <= padding:
            pickup.remove(event)
        else:
            pickup.setElementOffset(event, max(0, start - padding))
            event.quarterLength = end - max(start, padding)
    pickup.paddingLeft = padding
    pickup.showNumber = stream.enums.ShowNumber.NEVER
    for measure in measures:
        measure.number -= 1
        if measure is not pickup:
            staff.setElementOffset(measure, measure.offset - padding)


def spell_pitch(midi_note: int, signature: key.Key) -> pitch.Pitch:
    result = pitch.Pitch(midi=midi_note)
    for scale_pitch in signature.pitches:
        if scale_pitch.pitchClass == result.pitchClass:
            spelling = pitch.Pitch(scale_pitch.name)
            spelling.octave = result.octave
            spelling.octave += (midi_note - spelling.midi) // 12
            return spelling
    if result.accidental and signature.sharps < 0 and result.accidental.alter > 0:
        return result.getEnharmonic()
    return result


def simplify_hand(hand: HandNotes) -> Iterator[tuple[int, int, list[int]]]:
    onsets = defaultdict(dict)
    for start, end, midi_note in hand:
        onsets[start][midi_note] = max(onsets[start].get(midi_note, end), end)

    ordered_starts = sorted(onsets)
    for index, start in enumerate(ordered_starts):
        pitches = onsets[start]
        end = max(pitches.values())
        if index + 1 < len(ordered_starts):
            next_start = ordered_starts[index + 1]
            if end >= next_start - 1:
                end = next_start
        yield start, end, sorted(pitches)


def infer_chord(
    start: int, stop: int, hands: Sequence[HandNotes], signature: key.Key
) -> harmony.ChordSymbol | None:
    weights = Counter()
    bass_notes = []
    for hand in hands:
        for onset, end, midi_note in hand:
            overlap = min(stop, end) - max(start, onset)
            if overlap > 0:
                weights[midi_note % 12] += overlap
                bass_notes.append((max(start, onset), midi_note))
    if len(weights) < 3:
        return None
    bass = min(bass_notes)[1] % 12
    scale = {p.pitchClass for p in signature.pitches}
    total = sum(weights.values())
    best = None
    best_score = float("-inf")
    for root in weights:
        for kind, intervals in CHORD_INTERVALS.items():
            tones = {(root + interval) % 12 for interval in intervals}
            if not tones <= weights.keys():
                continue
            coverage = sum(weights[tone] for tone in tones) / total
            if coverage < 0.6:
                continue
            score = (
                coverage
                + (0.10 if root == bass else 0.04 if bass in tones else 0)
                + 0.02 * len(tones & scale)
                - 0.13 * (len(tones) - 3)
            )
            if score > best_score:
                best_score = score
                best = (root, kind)
    if best is None:
        return None
    root, kind = best
    return harmony.ChordSymbol(
        root=spell_pitch(60 + root, signature),
        bass=spell_pitch(60 + bass, signature),
        kind=kind,
    )


def engrave(
    midi_path: Path,
    output_path: Path,
    signature: key.Key | None,
    time_signature: meter.TimeSignature,
    bpm: float | None,
    grid: int,
    title: str,
    bar_anchors: Sequence[BarAnchor] = (),
) -> None:
    midi = pretty_midi.PrettyMIDI(str(midi_path))
    notes = [event for track in midi.instruments for event in track.notes]
    if not notes:
        raise ValueError(f"{midi_path} contains no notes to engrave.")
    if signature is None:
        changes = midi.key_signature_changes
        name = (
            pretty_midi.key_number_to_key_name(changes[0].key_number)
            if changes
            else "C"
        )
        signature = parse_key(name)

    beat_times = pm2s_beat_times(midi)
    beat_durations = [later - earlier for earlier, later in pairwise(beat_times)]
    estimated_bpm = 60 / median(beat_durations)
    # PM2S can track every other pulse, as on the Falling Slowly intro.
    printed_bpm = (
        bpm
        if bpm is not None
        else round(estimated_bpm * (2 if estimated_bpm < 50 else 1))
    )
    beat_ratio = printed_bpm / estimated_bpm
    beat_scale = min((0.5, 1, 2), key=lambda scale: abs(math.log(beat_ratio / scale)))
    subdivisions = max(grid, time_signature.denominator) // 4
    bar_size = round(time_signature.barDuration.quarterLength * subdivisions)
    positions = beat_positions(
        beat_durations, 60 / (estimated_bpm * beat_scale), time_signature.denominator
    )
    times, positions = align_bar_anchors(
        positions,
        beat_times,
        min(event.start for event in notes),
        max(event.end for event in notes),
        bar_size / subdivisions,
        resolve_bar_anchors(
            bar_anchors, notes, beat_times, positions, bar_size / subdivisions
        ),
        frozenset(
            anchor.bar
            for anchor in bar_anchors
            if anchor.tapped and anchor.bar is not None
        ),
    )
    hands: list[HandNotes] = [[], []]
    for hand_index, track in enumerate(midi.instruments):
        for event in track.notes:
            start_beat, end_beat = np.interp([event.start, event.end], times, positions)
            start = round(start_beat * subdivisions)
            end = max(start + 1, round(end_beat * subdivisions))
            # PM2S writes the right-hand track first. PrettyMIDI omits empty tracks.
            staff_index = (
                hand_index if len(midi.instruments) == 2 else int(event.pitch < 60)
            )
            hands[staff_index].append((start, end, event.pitch))

    first_onset = min(start for hand in hands for start, _, _ in hand)
    pickup = first_onset < 0
    if first_onset < -bar_size:
        raise ValueError(
            "The bar 1 anchor leaves more than one bar of piano before it."
        )
    if pickup:
        hands = [
            [
                (start + bar_size, end + bar_size, midi_note)
                for start, end, midi_note in hand
            ]
            for hand in hands
        ]

    score = stream.Score()
    score.metadata = metadata.Metadata(title=title)
    staves = [stream.PartStaff(id="PianoRH"), stream.PartStaff(id="PianoLH")]
    end_of_score = max(end for hand in hands for _, end, _ in hand)
    measure_end = math.ceil(end_of_score / bar_size) * bar_size / subdivisions
    for index, (staff, hand, staff_clef) in enumerate(
        zip(staves, hands, (clef.TrebleClef(), clef.BassClef()))
    ):
        staff.insert(0, instrument.Piano())
        staff.insert(0, staff_clef)
        staff.insert(0, key.Key(signature.tonic.name, signature.mode))
        staff.insert(
            0, meter.TimeSignature(time_signature.symbol or time_signature.ratioString)
        )
        if index == 0:
            staff.insert(0, tempo.MetronomeMark(number=printed_bpm))
        for start, end, pitches in simplify_hand(hand):
            spelled = [spell_pitch(midi_note, signature) for midi_note in pitches]
            element = (
                note.Note(spelled[0]) if len(spelled) == 1 else chord.Chord(spelled)
            )
            element.quarterLength = (end - start) / subdivisions
            staff.insert(start / subdivisions, element)
        if not hand:
            staff.insert(0, note.Rest(quarterLength=measure_end))
        staff.makeMeasures(inPlace=True, refStreamOrTimeRange=[0, measure_end])
        staff.makeTies(inPlace=True)
        staff.makeRests(inPlace=True, fillGaps=True, timeRangeFromBarDuration=True)
        if pickup:
            shorten_pickup(staff, (bar_size + first_onset) / subdivisions)
        score.insert(0, staff)
    score.insert(0, layout.StaffGroup(staves, name="Piano", symbol="brace"))

    for index, measure in enumerate(staves[0].getElementsByClass(stream.Measure)):
        if measure.number == 0:
            continue
        start = index * bar_size
        symbol = infer_chord(start, start + bar_size, hands, signature)
        if symbol is not None:
            measure.insert(0, symbol)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_path.parent) as temp_dir:
        temporary_path = Path(temp_dir) / output_path.name
        score.write("musicxml", fp=temporary_path)
        temporary_path.replace(output_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("midi", type=Path)
    add_notation_arguments(parser)
    args = parser.parse_args()
    stem = args.midi.stem.removesuffix(".score")
    output_path = args.midi.with_name(f"{stem}.musicxml")
    try:
        engrave(
            args.midi,
            output_path,
            args.key,
            args.time_signature,
            args.tempo,
            args.grid,
            stem,
            args.bar_anchors,
        )
    except (OSError, ValueError, Music21Exception) as error:
        parser.exit(1, f"Piano engraving failed: {error}\n")
    print(f"Piano sheet music: {output_path}")


if __name__ == "__main__":
    main()
