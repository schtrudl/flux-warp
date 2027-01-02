#!/usr/bin/env python3
# /// script
# requires-python = ">=3.9"
# dependencies = [
#     "mido>=1.3,<2",
# ]
# ///

import argparse
import bisect
import csv
from collections import deque
from pathlib import Path
from typing import TypeVar

from mido import MidiFile  # type: ignore[reportMissingImports]


DEFAULT_TEMPO = 500_000
DEFAULT_TIME_SIGNATURE = (4, 4)
Change = TypeVar("Change", bound=tuple[int, ...])


def collect_midi_events(
    midi: MidiFile,
) -> tuple[
    list[tuple[int, int, int, int]],
    list[tuple[int, int, int, int, int]],
    list[tuple[int, int]],
]:
    tempo_events: list[tuple[int, int, int, int]] = []
    time_signature_events: list[tuple[int, int, int, int, int]] = []
    note_events: list[tuple[int, int, int, int, int, int]] = []

    for track_index, track in enumerate(midi.tracks):
        absolute_tick = 0
        for event_index, message in enumerate(track):
            absolute_tick += message.time
            if message.type == "set_tempo":
                tempo_events.append(
                    (absolute_tick, track_index, event_index, message.tempo)
                )
            elif message.type == "time_signature":
                time_signature_events.append(
                    (
                        absolute_tick,
                        track_index,
                        event_index,
                        message.numerator,
                        message.denominator,
                    )
                )
            elif message.type in ("note_on", "note_off"):
                note_events.append(
                    (
                        absolute_tick,
                        track_index,
                        event_index,
                        message.channel,
                        message.note,
                        message.velocity if message.type == "note_on" else 0,
                    )
                )

    note_events.sort(key=lambda event: event[:3])
    active_notes: dict[tuple[int, int], deque[int]] = {}
    notes: list[tuple[int, int]] = []
    has_notes = False
    for tick, _, _, channel, note, velocity in note_events:
        key = (channel, note)
        if velocity:
            active_notes.setdefault(key, deque()).append(tick)
            has_notes = True
        elif active_notes.get(key):
            notes.append((active_notes[key].popleft(), tick))
            if not active_notes[key]:
                del active_notes[key]

    if not has_notes:
        raise ValueError("MIDI contains no note-on events")
    if active_notes:
        raise ValueError("MIDI contains note-on events without matching note-offs")

    return tempo_events, time_signature_events, notes


def collapse_changes(changes: list[Change]) -> list[Change]:
    collapsed: dict[int, tuple[int, ...]] = {}
    for change in changes:
        collapsed[change[0]] = change
    return [collapsed[tick] for tick in sorted(collapsed)]


def get_tempo_segments(
    tempo_events: list[tuple[int, int, int, int]],
    ticks_per_beat: int,
) -> list[tuple[int, float, int]]:
    ordered_events = sorted(tempo_events, key=lambda event: event[:3])
    changes = collapse_changes(
        [(tick, tempo) for tick, _, _, tempo in ordered_events]
    )
    if not changes or changes[0][0] > 0:
        changes.insert(0, (0, DEFAULT_TEMPO))

    segments: list[tuple[int, float, int]] = []
    previous_tick = 0
    elapsed_seconds = 0.0
    current_tempo = DEFAULT_TEMPO
    for tick, tempo in changes:
        if tick < previous_tick:
            raise ValueError("MIDI tempo events are not in chronological order")
        if tempo <= 0:
            raise ValueError("MIDI tempo values must be positive")
        elapsed_seconds += (
            (tick - previous_tick) * current_tempo / (ticks_per_beat * 1_000_000)
        )
        segments.append((tick, elapsed_seconds, tempo))
        previous_tick = tick
        current_tempo = tempo
    return segments


def tick_to_seconds(
    tick: float,
    tempo_segments: list[tuple[int, float, int]],
    ticks_per_beat: int,
) -> float:
    segment_ticks = [segment[0] for segment in tempo_segments]
    segment_index = bisect.bisect_right(segment_ticks, tick) - 1
    start_tick, start_seconds, tempo = tempo_segments[segment_index]
    return start_seconds + (
        (tick - start_tick) * tempo / (ticks_per_beat * 1_000_000)
    )


def get_beat_ticks(
    time_signature_events: list[tuple[int, int, int, int, int]],
    ticks_per_beat: int,
    last_note_tick: int,
) -> list[tuple[float, float]]:
    ordered_events = sorted(time_signature_events, key=lambda event: event[:3])
    changes = collapse_changes(
        [(tick, numerator, denominator) for tick, _, _, numerator, denominator in ordered_events]
    )

    if changes:
        first_change = changes.pop(0)
        changes.insert(0, (0, first_change[1], first_change[2]))
    else:
        changes = [(0, *DEFAULT_TIME_SIGNATURE)]

    beats: list[tuple[float, float]] = []
    for index, (start_tick, numerator, denominator) in enumerate(changes):
        if numerator <= 0 or denominator <= 0:
            raise ValueError("MIDI time signature values must be positive")
        stop_tick = changes[index + 1][0] if index + 1 < len(changes) else None
        beat_length = ticks_per_beat * 4 / denominator
        if beat_length <= 0:
            raise ValueError("MIDI time signature produces an invalid beat length")

        tick = float(start_tick)
        while tick <= last_note_tick and (stop_tick is None or tick < stop_tick):
            beats.append((tick, beat_length))
            tick += beat_length
    return beats


def get_active_beats(
    beat_intervals: list[tuple[float, float]],
    notes: list[tuple[int, int]],
) -> list[float]:
    note_changes = sorted(
        [
            (start_tick, 1)
            for start_tick, _ in notes
        ]
        + [
            (end_tick, -1)
            for _, end_tick in notes
        ],
        key=lambda change: (change[0], change[1] > 0),
    )
    active_notes = 0
    change_index = 0
    active_beats: list[float] = []

    for beat_start, beat_length in beat_intervals:
        beat_end = beat_start + beat_length
        while (
            change_index < len(note_changes)
            and note_changes[change_index][0] <= beat_start
        ):
            active_notes += note_changes[change_index][1]
            change_index += 1

        cursor = beat_start
        is_active = False
        while (
            change_index < len(note_changes)
            and note_changes[change_index][0] < beat_end
        ):
            change_tick, note_change = note_changes[change_index]
            if active_notes > 0 and change_tick > cursor:
                is_active = True
            cursor = change_tick
            active_notes += note_change
            change_index += 1
        if active_notes > 0 and beat_end > cursor:
            is_active = True

        if is_active:
            active_beats.append(beat_start)
    return active_beats


def build_beat_events(beat_times: list[float]) -> list[tuple[float, str]]:
    events: list[tuple[float, str]] = []
    for beat_index, beat_time in enumerate(beat_times):
        if beat_index < 2:
            label = "B1"
        else:
            label = "B2" if beat_index % 2 == 0 else "B1"
        events.append((beat_time, label))

    return events


def detect_beats(midi: MidiFile) -> list[tuple[float, str]]:
    if midi.ticks_per_beat <= 0:
        raise ValueError("MIDI must use ticks-per-beat timing, not SMPTE timing")

    tempo_events, time_signature_events, notes = collect_midi_events(midi)
    beat_intervals = get_beat_ticks(
        time_signature_events,
        midi.ticks_per_beat,
        max(end_tick for _, end_tick in notes),
    )
    active_beats = get_active_beats(beat_intervals, notes)
    tempo_segments = get_tempo_segments(tempo_events, midi.ticks_per_beat)
    beat_times = [
        tick_to_seconds(tick, tempo_segments, midi.ticks_per_beat)
        for tick in active_beats
    ]
    return build_beat_events(beat_times)


def save_markers(output_path: Path, beats: list[tuple[float, str]]) -> None:
    with output_path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.writer(output_file, delimiter="\t", lineterminator="\n")
        for timestamp, label in beats:
            formatted_time = f"{timestamp:.6f}"
            writer.writerow((formatted_time, formatted_time, label))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Export note-active MIDI tempo-map beats as Audacity-style markers. "
            "B1/B2 labels indicate relative accents; silent beats are omitted."
        )
    )
    parser.add_argument("midi_file", type=Path, help="MIDI file to analyze.")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Marker file path (default: <MIDI filename>.flac.txt).",
    )
    args = parser.parse_args()
    output_path = args.output or args.midi_file.with_name(
        f"{args.midi_file.name}.flac.txt"
    )
    if output_path.suffix.lower() != ".txt":
        parser.error("output path must have a .txt extension")

    try:
        midi = MidiFile(args.midi_file)
        beats = detect_beats(midi)
        save_markers(output_path, beats)
    except (OSError, EOFError, ValueError) as exc:
        parser.error(f"could not process {args.midi_file}: {exc}")

    print(f"Saved {len(beats)} beat markers to {output_path}")


if __name__ == "__main__":
    main()
