"""Capture guitar hand positions and engrave a single guitar MIDI as tablature."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import xml.etree.ElementTree as ET
from bisect import bisect_right
from contextlib import closing
from dataclasses import dataclass
from itertools import batched, groupby, product
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import mido
import pretty_midi

from guitar_rhythm import (
    DIVISIONS,
    Bar,
    BarGrid,
    divide_duration,
    parse_meter,
    read_bars,
)

FRET_RANGES = ((0, 3), (3, 5), (5, 7), (7, 9), (9, 12))
STANDARD_TUNING = (40, 45, 50, 55, 59, 64)
PITCH_CLASSES = dict(zip("CDEFGAB", (0, 2, 4, 5, 7, 9, 11)))
PITCH_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
TUNING_TOKEN = re.compile(r"([A-Ga-g])([#b♯♭]?)(-?[0-9])?")
OFFSET_MARKER = "muscriptor:bar_offset="

Fingering = tuple[tuple[int, int], ...]  # (string, fret) for each pitch


def parse_tuning(text: str) -> tuple[int, ...]:
    compact = re.sub(r"[\s,]+", "", text)
    tokens = list(TUNING_TOKEN.finditer(compact))
    if len(tokens) != 6 or "".join(token[0] for token in tokens) != compact:
        raise ValueError(
            "Give six open strings low to high, such as EADGBE or FAC#GCE."
        )

    pitches = []
    for token, standard in zip(tokens, STANDARD_TUNING, strict=True):
        step, accidental, octave = token.groups()
        alter = {"": 0, "#": 1, "♯": 1, "b": -1, "♭": -1}[accidental]
        pitch_class = PITCH_CLASSES[step.upper()] + alter
        if octave is None:
            # Choose the octave closest to the corresponding standard string.
            pitch = standard + (pitch_class - standard + 6) % 12 - 6
        else:
            pitch = pitch_class + 12 * (int(octave) + 1)
        if not 0 <= pitch <= 127:
            raise ValueError(
                f"Tuning pitch {token[0]} is outside the MIDI pitch range."
            )
        pitches.append(pitch)
    return tuple(pitches)


def audio_to_midi_offset(midi_path: Path) -> float:
    # MuScriptor records where the original audio's zero falls on the MIDI timeline.
    for track in mido.MidiFile(midi_path).tracks:
        for message in track:
            if message.type == "marker" and message.text.startswith(OFFSET_MARKER):
                offset = float(message.text.removeprefix(OFFSET_MARKER))
                if not math.isfinite(offset):
                    raise ValueError("The MuScriptor offset marker must be finite.")
                return offset
    return 0.0


def capture(
    path: Path | None,
    offset: float,
    *,
    barlines: bool = False,
    timer_start: float = 0.0,
) -> list[tuple[float, int]]:
    from tap_piano_anchors import (
        PLAYBACK_KEYS,
        Playback,
        load_samples,
        playback_actions,
    )

    position_keys = {str(key).encode(): str(key) for key in range(1, 6)}
    bar_keys = {b"1": "1", b"\x1b[A": "1", b"\x1bOA": "1"}
    bindings = {**PLAYBACK_KEYS, **(bar_keys if barlines else position_keys)}
    hints: list[tuple[float, int]] = []

    def describe():
        if barlines:
            return f"{len(hints)} downbeats | Tap bar {len(hints) + 1}"
        if not hints:
            return "No position selected"
        key = hints[-1][1]
        low, high = FRET_RANGES[key - 1]
        return f"Position {key} | Frets {low}–{high} | {len(hints)} taps"

    if barlines:
        print("1 or ↑ marks the first beat of each bar", file=sys.stderr)
    else:
        print(
            " | ".join(
                f"{key} = {low}–{high}"
                for key, (low, high) in enumerate(FRET_RANGES, 1)
            ),
            file=sys.stderr,
        )
    playback = None
    if path is None:
        print("Silent timer | Backspace undo | q save and finish", file=sys.stderr)
    else:
        print("Space play/pause | Backspace undo | q save and finish", file=sys.stderr)
        samples, sample_rate = load_samples(path)
        if not len(samples):
            raise ValueError(f"No playable audio in {path}.")
        playback = Playback(samples, sample_rate, 0)

    with closing(
        playback_actions(
            playback, bindings, describe, autoplay=True, timer_start=timer_start
        )
    ) as actions:
        for action, seconds, _paused in actions:
            if action == "undo":
                if hints:
                    hints.pop()
            else:
                time = max(0.0, round(seconds + offset, 3))
                if not barlines or not hints or time > hints[-1][0]:
                    hints.append((time, int(action)))
    return hints


def read_hints(path: Path) -> list[tuple[float, int]]:
    data = json.loads(path.read_text())
    if not isinstance(data, list):
        raise TypeError(f"{path} must contain a list of position taps.")
    hints = {}
    for tap in data:
        if not isinstance(tap, dict):
            raise TypeError(
                "Each tap needs a MIDI time in seconds and a position from 1 to 5."
            )
        time, position = tap.get("seconds"), tap.get("position")
        if (
            type(time) not in (int, float)
            or not math.isfinite(time)
            or time < 0
            or type(position) is not int
            or not 1 <= position <= len(FRET_RANGES)
        ):
            raise ValueError(
                "Each tap needs a nonnegative MIDI time and a position from 1 to 5."
            )
        hints[time] = position
    return sorted(hints.items())


def align_taps(
    bars: list[Bar],
    hints: list[tuple[float, int]],
    audio_path: Path,
    midi_path: Path,
    window: float,
) -> tuple[list[Bar], list[tuple[float, int]]]:
    from guitar_sync import find_transient

    midi_offset = audio_to_midi_offset(midi_path)
    transient = find_transient(
        audio_path, bars[0].milliseconds / 1000 - midi_offset, window
    )
    midi_anchor = round((transient + midi_offset) * 1000)
    if midi_anchor < 0:
        raise ValueError("The sync transient precedes the MIDI timeline.")
    bar_shift = midi_anchor - bars[0].milliseconds
    print(
        f"Sync transient {transient:.3f}s in source audio. Barline taps shifted {bar_shift / 1000:+.3f}s."
    )
    if hints:
        hand_shift = midi_anchor / 1000 - hints[0][0]
        hints = [
            (round(seconds + hand_shift, 6), position) for seconds, position in hints
        ]
        print(f"Hand-position taps shifted {hand_shift:+.3f}s.")
    return [Bar(bar.milliseconds + bar_shift, bar.meter) for bar in bars], hints


@dataclass(frozen=True)
class Attack:
    start: int
    end: int
    pitches: tuple[int, ...]


def load_guitar_midi(path: Path) -> pretty_midi.PrettyMIDI:
    midi = mido.MidiFile(path)
    if midi.type == 1 and len(midi.tracks) > 1:
        timing_types = {"set_tempo", "time_signature", "key_signature"}
        conductor_events = set()
        tick = 0
        for message in midi.tracks[0]:
            tick += message.time
            if message.type in timing_types:
                conductor_events.add((tick, tuple(message.bytes())))

        # MuScriptor repeats tempo events on the instrument tracks for some
        # notation editors. Remove exact copies in memory, preserving note ticks.
        for index, track in enumerate(midi.tracks[1:], 1):
            filtered = mido.MidiTrack()
            tick = previous_tick = 0
            for message in track:
                tick += message.time
                if (
                    message.type in timing_types
                    and (tick, tuple(message.bytes())) in conductor_events
                ):
                    continue
                filtered.append(message.copy(time=tick - previous_tick))
                previous_tick = tick
            midi.tracks[index] = filtered
    return pretty_midi.PrettyMIDI(mido_object=midi)


def load_attacks(midi: pretty_midi.PrettyMIDI) -> list[Attack]:
    notes = sorted(
        (round(note.start * 1000), note.pitch, round(note.end * 1000))
        for instrument in midi.instruments
        if not instrument.is_drum
        for note in instrument.notes
    )
    if not notes:
        raise ValueError("The MIDI contains no pitched notes.")
    attacks = []
    for time, group in groupby(notes, key=lambda note: note[0]):
        chord = list(group)
        attacks.append(
            Attack(
                time,
                max(end for _, _, end in chord),
                tuple(pitch for _, pitch, _ in chord),
            )
        )
    return attacks


def candidate_fingerings(
    pitches: tuple[int, ...], tuning: tuple[int, ...], max_fret: int
):
    if len(pitches) > len(tuning):
        return
    candidates = [
        [
            (6 - index, pitch - open_pitch)
            for index, open_pitch in enumerate(tuning)
            if 0 <= pitch - open_pitch <= max_fret
        ]
        for pitch in pitches
    ]
    for choice in product(*candidates):
        if len({string for string, _ in choice}) == len(pitches):
            yield choice


def shape(fingering: Fingering, fret_range: tuple[int, int] | None):
    frets = [fret for _, fret in fingering if fret]
    hand = mean(frets) if frets else (mean(fret_range) if fret_range else 1)
    stretch = max(frets) - min(frets) if frets else 0
    cost = 0.035 * sum(frets) + 1.1 * max(0, stretch - 4)
    if fret_range:
        low, high = fret_range
        cost += 2.0 * sum(max(low - fret, fret - high, 0) for fret in frets)
        if low:
            cost += 0.55 * (len(fingering) - len(frets))
    return cost, hand, mean(string for string, _ in fingering)


def choose_fingerings(
    attacks: list[Attack],
    tuning: tuple[int, ...],
    hints: list[tuple[float, int]],
    max_fret: int,
) -> list[Fingering]:
    times = [time for time, _ in hints]
    history = []
    previous_time = 0
    # Keep the best path to each chord shape, including transitions between shapes.
    previous = [(0.0, 0, 0)]
    for attack in attacks:
        time, pitches = attack.start, attack.pitches
        hint = bisect_right(times, time / 1000) - 1
        fret_range = FRET_RANGES[hints[hint][1] - 1] if hint >= 0 else None
        movement = 0.20 / (1 + (time - previous_time) / 500)
        states = []
        links = []
        for fingering in candidate_fingerings(pitches, tuning, max_fret):
            local_cost, hand, string_center = shape(fingering, fret_range)
            if history:
                cost, predecessor = min(
                    (
                        prior_cost
                        + movement * abs(hand - prior_hand)
                        + 0.10 * abs(string_center - prior_string),
                        index,
                    )
                    for index, (prior_cost, prior_hand, prior_string) in enumerate(
                        previous
                    )
                )
            else:
                cost, predecessor = 0.0, 0
            states.append((cost + local_cost, hand, string_center))
            links.append((fingering, predecessor))
        if not states:
            raise ValueError(
                f"No fingering on distinct strings at {time / 1000:.3f}s "
                f"for MIDI pitches {', '.join(map(str, pitches))} with this tuning and fret limit."
            )
        history.append(links)
        previous, previous_time = states, time

    index = min(range(len(previous)), key=lambda index: previous[index][0])
    result = []
    for links in reversed(history):
        fingering, index = links[index]
        result.append(fingering)
    return result[::-1]


def add_pitch(element: ET.Element, pitch: int, prefix: str = "") -> None:
    name = PITCH_NAMES[pitch % 12]
    ET.SubElement(element, prefix + "step").text = name[0]
    if len(name) == 2:
        ET.SubElement(element, prefix + "alter").text = "1"
    ET.SubElement(element, prefix + "octave").text = str(pitch // 12 - 1)


def add_attributes(
    measure: ET.Element,
    tuning: tuple[int, ...] | None,
    meter: tuple[int, int] | None,
) -> None:
    attributes = ET.SubElement(measure, "attributes")
    if tuning is not None:
        ET.SubElement(attributes, "divisions").text = str(DIVISIONS if meter else 1)
    time = ET.SubElement(attributes, "time")
    if meter:
        ET.SubElement(time, "beats").text = str(meter[0])
        ET.SubElement(time, "beat-type").text = str(meter[1])
    else:
        ET.SubElement(time, "senza-misura")
    if tuning is not None:
        clef = ET.SubElement(attributes, "clef")
        ET.SubElement(clef, "sign").text = "TAB"
        ET.SubElement(clef, "line").text = "5"
        staff = ET.SubElement(attributes, "staff-details")
        ET.SubElement(staff, "staff-lines").text = "6"
        for line, open_pitch in enumerate(tuning, 1):
            add_pitch(
                ET.SubElement(staff, "staff-tuning", line=str(line)),
                open_pitch,
                "tuning-",
            )


def add_duration(
    measure: ET.Element,
    tones: tuple[tuple[int, tuple[int, int]], ...],
    value: tuple[int, str, int],
    *,
    stemless: bool = False,
    ties: tuple[str, ...] = (),
) -> None:
    duration, note_type, dots = value
    if not tones:
        rest = ET.SubElement(measure, "note")
        ET.SubElement(rest, "rest")
        ET.SubElement(rest, "duration").text = str(duration)
        ET.SubElement(rest, "type").text = note_type
        for _ in range(dots):
            ET.SubElement(rest, "dot")
        return
    for index, (pitch, (string, fret)) in enumerate(tones):
        note = ET.SubElement(measure, "note")
        if index:
            ET.SubElement(note, "chord")
        add_pitch(ET.SubElement(note, "pitch"), pitch)
        ET.SubElement(note, "duration").text = str(duration)
        for tie in ties:
            ET.SubElement(note, "tie", type=tie)
        ET.SubElement(note, "type").text = note_type
        for _ in range(dots):
            ET.SubElement(note, "dot")
        if stemless:
            ET.SubElement(note, "stem").text = "none"
        notations = ET.SubElement(note, "notations")
        for tie in ties:
            ET.SubElement(notations, "tied", type=tie)
        technical = ET.SubElement(notations, "technical")
        ET.SubElement(technical, "string").text = str(string)
        ET.SubElement(technical, "fret").text = str(fret)


def write_unmetered(part, entries, tuning) -> None:
    # Invisible measure boundaries allow line wrapping without imposing a meter.
    for number, group in enumerate(batched(entries, 12), 1):
        measure = ET.SubElement(part, "measure", number=str(number), implicit="yes")
        if number == 1:
            add_attributes(measure, tuning, None)
        for attack, fingering in group:
            tones = tuple(zip(attack.pitches, fingering, strict=True))
            add_duration(measure, tones, (1, "quarter", 0), stemless=True)
        barline = ET.SubElement(measure, "barline", location="right")
        ET.SubElement(barline, "bar-style").text = "none"


@dataclass(frozen=True)
class WrittenAttack:
    start: int
    end: int
    tones: tuple[tuple[int, tuple[int, int]], ...]


def quantize_attacks(entries, grid: BarGrid) -> list[WrittenAttack]:
    starts = []
    for attack, _ in entries:
        tick = grid.at(attack.start)
        # Keep distinct attacks in order even if they round to the same tick.
        starts.append(max(tick, starts[-1] + 1) if starts else tick)
    attacks = []
    for index, ((attack, fingering), start) in enumerate(
        zip(entries, starts, strict=True)
    ):
        end = max(start + 1, grid.at(attack.end))
        if index + 1 < len(starts):
            end = min(end, starts[index + 1])
        attacks.append(
            WrittenAttack(
                start, end, tuple(zip(attack.pitches, fingering, strict=True))
            )
        )
    return attacks


def write_measure_notes(
    measure: ET.Element, attacks: list[WrittenAttack], index: int, start: int, end: int
) -> int:
    cursor = start
    while index < len(attacks) and attacks[index].start < end:
        attack = attacks[index]
        onset = max(attack.start, start)
        for value in divide_duration(onset - cursor):
            add_duration(measure, (), value)
        stop = min(attack.end, end)
        cursor = onset
        for value in divide_duration(stop - onset):
            before, after = cursor, cursor + value[0]
            ties = tuple(
                tie
                for tie, needed in (
                    ("stop", before > attack.start),
                    ("start", after < attack.end),
                )
                if needed
            )
            add_duration(measure, attack.tones, value, ties=ties)
            cursor = after
        if attack.end > end:
            break
        index += 1
    if cursor == start:
        rest = ET.SubElement(measure, "note")
        ET.SubElement(rest, "rest", measure="yes")
        ET.SubElement(rest, "duration").text = str(end - start)
    else:
        for value in divide_duration(end - cursor):
            add_duration(measure, (), value)
    return index


def write_metered(part, entries, tuning, grid: BarGrid) -> None:
    attacks = quantize_attacks(entries, grid)
    measures = [
        (number, start, end, bar.meter)
        for number, (start, end, bar) in enumerate(
            zip(grid.ticks, grid.ticks[1:], grid.bars), 1
        )
    ]
    if attacks[0].start < 0:
        measures.insert(0, (0, attacks[0].start, 0, grid.bars[0].meter))
    number, _, end, meter = measures[-1]
    while attacks[-1].end > end:
        bar_ticks = grid.bars[-1].ticks
        number += 1
        measures.append((number, end, end + bar_ticks, meter))
        end += bar_ticks
    index = 0
    previous_meter = None
    previous_tempo = None
    for number, start, end, meter in measures:
        measure = ET.SubElement(part, "measure", number=str(number))
        if number == 0:
            measure.set("implicit", "yes")
        if meter != previous_meter:
            add_attributes(measure, tuning if previous_meter is None else None, meter)
        previous_meter = meter
        # Match Guitar Pro's whole-number quarter-note tempo directives.
        tempo = str(max(1, round(grid.quarter_bpm(start))))
        if tempo != previous_tempo:
            direction = ET.SubElement(measure, "direction", directive="yes")
            if previous_tempo is not None:
                direction.set("placement", "above")
            direction_type = ET.SubElement(direction, "direction-type")
            metronome = ET.SubElement(
                direction_type, "metronome", {"default-y": "40", "parentheses": "no"}
            )
            ET.SubElement(metronome, "beat-unit").text = "quarter"
            ET.SubElement(metronome, "per-minute").text = tempo
            ET.SubElement(direction, "sound", tempo=tempo)
            previous_tempo = tempo
        index = write_measure_notes(measure, attacks, index, start, end)


def tablature(attacks, fingerings, tuning, title, grid=None) -> str:
    score = ET.Element("score-partwise", version="2.0")
    ET.SubElement(score, "movement-title").text = title
    score_part = ET.SubElement(
        ET.SubElement(score, "part-list"), "score-part", id="Guitar"
    )
    ET.SubElement(score_part, "part-name").text = "Guitar"
    part = ET.SubElement(score, "part", id="Guitar")
    entries = list(zip(attacks, fingerings, strict=True))
    if grid is None:
        write_unmetered(part, entries, tuning)
    else:
        write_metered(part, entries, tuning, grid)
    ET.indent(score)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 2.0 Partwise//EN" '
        '"http://www.musicxml.org/dtds/2.0/partwise.dtd">\n'
        + ET.tostring(score, encoding="unicode")
        + "\n"
    )


def write_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp_dir:
        temporary = Path(temp_dir) / path.name
        temporary.write_text(content, encoding="utf-8")
        temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "tap", "tap-bars", "engrave"))
    parser.add_argument("midi", type=Path)
    parser.add_argument(
        "--playback", type=Path, help="Aligned audio or the MIDI itself"
    )
    parser.add_argument(
        "--silent", action="store_true", help="Tap against a silent timer"
    )
    parser.add_argument(
        "--timer-start",
        type=float,
        default=0.0,
        help="Video time in seconds when the silent timer starts",
    )
    parser.add_argument("--positions", type=Path, help="Position taps JSON path")
    parser.add_argument("--barlines", type=Path, help="Barline taps JSON path")
    parser.add_argument(
        "--sync-audio", type=Path, help="Original audio for transient alignment"
    )
    parser.add_argument(
        "--sync-window",
        type=float,
        default=1.5,
        help="Search radius around the first bar tap in seconds",
    )
    parser.add_argument(
        "--meter", default="4/4", help="Initial meter when tapping barlines"
    )
    parser.add_argument("--output", type=Path, help="Tablature MusicXML path")
    parser.add_argument(
        "--tuning", default="EADGBE", help="Six open strings, low to high"
    )
    parser.add_argument("--max-fret", type=int, default=24)
    args = parser.parse_args()
    positions = args.positions or args.midi.with_suffix(".positions.json")
    barlines = args.barlines or args.midi.with_suffix(".barlines.json")
    output = args.output or args.midi.with_suffix(".tab.musicxml")
    playback = None if args.silent else (args.playback or args.midi)
    try:
        tuning = parse_tuning(args.tuning)
        if not 0 <= args.max_fret <= 36:
            raise ValueError("Use a fret limit between 0 and 36.")
        destination_paths = {path.resolve() for path in (positions, barlines, output)}
        if len(destination_paths) != 3 or args.midi.resolve() in destination_paths:
            raise ValueError(
                "MIDI, position taps, barline taps and MusicXML must use different files."
            )
        if args.command != "engrave":
            if not args.midi.is_file():
                raise ValueError("The MIDI file must exist.")
            if not math.isfinite(args.timer_start) or args.timer_start < 0:
                raise ValueError(
                    "The timer start must be a nonnegative number of seconds."
                )
            if playback is not None:
                if not playback.is_file():
                    raise ValueError(f"The playback file does not exist: {playback}")
                if playback.resolve() in destination_paths:
                    raise ValueError(
                        "The playback file must differ from the tap files and MusicXML."
                    )
                if (
                    playback.suffix.lower() in {".mid", ".midi"}
                    and playback.resolve() != args.midi.resolve()
                ):
                    raise ValueError(
                        "Use the engraving MIDI itself, or aligned audio, for playback."
                    )
            offset = (
                0.0
                if playback and playback.resolve() == args.midi.resolve()
                else audio_to_midi_offset(args.midi)
            )
            if args.command == "tap-bars":
                parse_meter(args.meter)
                taps = capture(
                    playback, offset, barlines=True, timer_start=args.timer_start
                )
                if not taps:
                    raise ValueError(
                        "No downbeats tapped. Press 1 or ↑ at the start of each bar."
                    )
                data = [{"seconds": time} for time, _ in taps]
                data[0]["meter"] = args.meter
                write_atomic(barlines, json.dumps(data, indent=2) + "\n")
                print(f"Saved {len(taps)} barline taps to {barlines}.")
            else:
                taps = capture(playback, offset, timer_start=args.timer_start)
                if not taps:
                    raise ValueError(
                        "No hand positions tapped. Press 1–5 during playback."
                    )
                data = [{"seconds": time, "position": key} for time, key in taps]
                write_atomic(positions, json.dumps(data, indent=2) + "\n")
                print(f"Saved {len(taps)} position taps to {positions}.")
        if args.command in {"run", "engrave"}:
            midi = load_guitar_midi(args.midi)
            attacks = load_attacks(midi)
            hints = (
                read_hints(positions) if args.positions or positions.exists() else []
            )
            grid = None
            if args.barlines or barlines.exists():
                bars = read_bars(barlines)
                if args.sync_audio is not None:
                    bars, hints = align_taps(
                        bars, hints, args.sync_audio, args.midi, args.sync_window
                    )
                times, tempi = midi.get_tempo_changes()
                tempo = tempi[bisect_right(times, bars[0].milliseconds / 1000) - 1]
                grid = BarGrid.through(
                    bars, max(attack.end for attack in attacks), 60_000 / tempo
                )
            elif args.sync_audio is not None:
                raise ValueError(
                    "Transient alignment needs a barline file with the first downbeat."
                )
            fingerings = choose_fingerings(attacks, tuning, hints, args.max_fret)
            write_atomic(
                output, tablature(attacks, fingerings, tuning, args.midi.stem, grid)
            )
            print(f"Wrote {output}")
    except KeyboardInterrupt:
        parser.exit(130)
    except (OSError, RuntimeError, ValueError, TypeError, EOFError) as error:
        parser.exit(1, f"Could not create guitar tablature: {error}\n")


if __name__ == "__main__":
    main()
