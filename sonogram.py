#!/usr/bin/env python3
# /// script
# requires-python = ">=3.9"
# dependencies = [
#     "ffmpegio",
#     "librosa>=0.11,<1.0",
#     "matplotlib",
#     "numpy",
# ]
# ///

import argparse
import csv
import math
from pathlib import Path
from typing import Optional

import ffmpegio
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

MAX_FREQUENCY_HZ = 16_000
BEAT_GAP_RESET_MULTIPLIER = 1.5
BEAT_ONSET_TOLERANCE_SECONDS = 0.06
BEAT_ACCENT_RESET_RATIO = 1.5
BEAT_INTERVAL_MIN_RATIO = 0.6
BEAT_INTERVAL_MAX_RATIO = 1.35


def parse_window_size(value: str) -> int:
    try:
        window_size = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("window size must be an integer") from exc
    if window_size < 2:
        raise argparse.ArgumentTypeError("window size must be at least 2 samples")
    return window_size


def parse_nonnegative_seconds(value: str) -> float:
    try:
        seconds = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("time must be a number of seconds") from exc
    if not math.isfinite(seconds) or seconds < 0:
        raise argparse.ArgumentTypeError("time must be a finite non-negative value")
    return seconds


def parse_nonnegative_sample(value: str) -> int:
    try:
        sample = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("sample index must be an integer") from exc
    if sample < 0:
        raise argparse.ArgumentTypeError("sample index must be non-negative")
    return sample


def resolve_sample_range(
    total_samples: int,
    sample_rate: int,
    start_seconds: float = 0,
    duration_seconds: Optional[float] = None,
    sample_range: Optional[tuple[int, int]] = None,
) -> tuple[int, int]:
    if total_samples < 1 or sample_rate < 1:
        raise ValueError("audio must have samples and a positive sample rate")
    if not math.isfinite(start_seconds) or start_seconds < 0:
        raise ValueError("start time must be a finite non-negative value")
    if duration_seconds is not None and not math.isfinite(duration_seconds):
        raise ValueError("duration must be finite")
    if sample_range is not None:
        if start_seconds != 0 or duration_seconds is not None:
            raise ValueError(
                "--sample-range cannot be combined with --start or --duration"
            )
        start_sample, end_sample = sample_range
        if start_sample >= end_sample or end_sample > total_samples:
            raise ValueError(
                f"sample range must satisfy 0 <= START < END <= {total_samples}"
            )
        return start_sample, end_sample

    if duration_seconds is not None and duration_seconds <= 0:
        raise ValueError("duration must be greater than zero")
    start_sample = round(start_seconds * sample_rate)
    if start_sample >= total_samples:
        raise ValueError("start time is at or beyond the end of the audio")
    if duration_seconds is None:
        end_sample = total_samples
    else:
        duration_samples = round(duration_seconds * sample_rate)
        if duration_samples < 1:
            raise ValueError("duration is shorter than one sample")
        end_sample = min(start_sample + duration_samples, total_samples)
    return start_sample, end_sample


def prepare_audio(samples: np.ndarray) -> np.ndarray:
    audio = np.asarray(samples)
    if np.issubdtype(audio.dtype, np.integer):
        full_scale = max(abs(np.iinfo(audio.dtype).min), np.iinfo(audio.dtype).max)
        audio = audio.astype(np.float64) / full_scale
    else:
        audio = audio.astype(np.float64)
    if audio.ndim == 2 and audio.shape[1] > 0:
        audio = audio.mean(axis=1)
    elif audio.ndim != 1:
        raise ValueError("audio must contain mono samples or a non-empty channel array")
    if audio.size == 0:
        raise ValueError("audio file contains no samples")
    return audio


def detect_beats_with_intensity(
    samples: np.ndarray,
    sample_rate: int,
    onset_tolerance_seconds: float = BEAT_ONSET_TOLERANCE_SECONDS,
    extend_fading_tail: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Detect onset-supported beats and measure nearby RMS intensity.

    Librosa estimates onset strength and a frame-wise tempo curve, then tracks
    beats from that curve. A tracked beat is retained only when an onset falls
    within the configured tolerance. Its intensity is the maximum RMS value
    across the beat frame and its adjacent frames. When enabled, a stopped beat
    track is continued using recent beat spacing, but only while each predicted
    beat has a supporting onset within the same tolerance.
    """
    audio = prepare_audio(samples)
    if audio.size < 2048:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty

    hop_length = 512
    onset_envelope = librosa.onset.onset_strength(
        y=audio,
        sr=sample_rate,
        hop_length=hop_length,
    )
    rms_envelope = librosa.feature.rms(
        y=audio,
        frame_length=2048,
        hop_length=hop_length,
    )[0]
    tempo_curve = librosa.feature.tempo(
        onset_envelope=onset_envelope,
        sr=sample_rate,
        hop_length=hop_length,
        aggregate=None,
    )
    _, beat_frames = librosa.beat.beat_track(
        onset_envelope=onset_envelope,
        bpm=tempo_curve,
        sr=sample_rate,
        hop_length=hop_length,
    )
    onset_frames = librosa.onset.onset_detect(
        onset_envelope=onset_envelope,
        sr=sample_rate,
        hop_length=hop_length,
        backtrack=False,
    )
    beat_times = librosa.frames_to_time(
        beat_frames,
        sr=sample_rate,
        hop_length=hop_length,
    )
    onset_times = librosa.frames_to_time(
        onset_frames,
        sr=sample_rate,
        hop_length=hop_length,
    )
    if not beat_times.size or not onset_times.size:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty

    nearest_onset = np.min(
        np.abs(beat_times[:, np.newaxis] - onset_times[np.newaxis, :]),
        axis=1,
    )
    onset_tolerance = max(onset_tolerance_seconds, hop_length / sample_rate)
    keep = nearest_onset <= onset_tolerance
    accepted_times = list(beat_times[keep])
    accepted_frames = [int(frame) for frame in beat_frames[keep]]
    if extend_fading_tail and len(accepted_times) >= 3:
        audio_duration = audio.size / sample_rate
        while True:
            recent_intervals = np.diff(accepted_times[-5:])
            recent_intervals = recent_intervals[recent_intervals > 0]
            if not recent_intervals.size:
                break
            expected_interval = float(np.median(recent_intervals))
            expected_time = accepted_times[-1] + expected_interval
            if expected_time >= audio_duration:
                break

            next_candidate_minimum = accepted_times[-1] + expected_interval / 2
            candidate_indexes = np.flatnonzero(onset_times > next_candidate_minimum)
            if not candidate_indexes.size:
                break
            nearest_candidate = candidate_indexes[
                np.argmin(np.abs(onset_times[candidate_indexes] - expected_time))
            ]
            if abs(onset_times[nearest_candidate] - expected_time) > onset_tolerance:
                break

            accepted_times.append(float(onset_times[nearest_candidate]))
            accepted_frames.append(int(onset_frames[nearest_candidate]))

    beat_intensities = np.array(
        [
            np.max(rms_envelope[max(0, frame - 1) : frame + 2])
            for frame in accepted_frames
        ]
    )
    return np.asarray(accepted_times), beat_intensities


def build_beat_events(
    beat_times: np.ndarray,
    beat_intensities: np.ndarray,
    gap_reset_multiplier: float = BEAT_GAP_RESET_MULTIPLIER,
    accent_reset_ratio: float = BEAT_ACCENT_RESET_RATIO,
    interval_min_ratio: float = BEAT_INTERVAL_MIN_RATIO,
    interval_max_ratio: float = BEAT_INTERVAL_MAX_RATIO,
) -> list[tuple[float, str]]:
    """Assign B1/B2 labels, alternating by default and resetting on cues.

    Labels start at B1 and alternate. A gap longer than
    ``gap_reset_multiplier`` times the nearby median interval resets the next
    label to B1. A beat otherwise due to be B2 also resets to B1 when its RMS
    intensity is at least ``accent_reset_ratio`` times the previous beat's and
    its spacing is within the configured local interval ratios.
    """
    if beat_times.size != beat_intensities.size:
        raise ValueError("beat times and intensities must have equal lengths")

    events: list[tuple[float, str]] = []
    intervals = np.diff(beat_times)
    positive_intervals = intervals[intervals > 0]
    typical_interval = (
        float(np.median(positive_intervals)) if positive_intervals.size else 0.0
    )
    next_label = "B1"

    for beat_index, beat_time in enumerate(beat_times):
        if beat_index > 0:
            gap_index = beat_index - 1
            start = max(0, gap_index - 2)
            end = min(len(intervals), gap_index + 3)
            neighboring_intervals = intervals[start:end]
            neighboring_intervals = neighboring_intervals[
                (np.arange(start, end) != gap_index) & (neighboring_intervals > 0)
            ]
            local_interval = (
                float(np.median(neighboring_intervals))
                if neighboring_intervals.size
                else typical_interval
            )
            long_gap = (
                local_interval > 0
                and intervals[gap_index] > local_interval * gap_reset_multiplier
            )
            if long_gap:
                next_label = "B1"
            elif next_label == "B2" and local_interval > 0:
                intensity_threshold_met = (
                    beat_intensities[beat_index]
                    >= beat_intensities[beat_index - 1] * accent_reset_ratio
                )
                gap_ratio = intervals[gap_index] / local_interval
                normal_spacing = interval_min_ratio <= gap_ratio <= interval_max_ratio
                if intensity_threshold_met and normal_spacing:
                    next_label = "B1"

        events.append((float(beat_time), next_label))
        next_label = "B2" if next_label == "B1" else "B1"

    return events


def save_beat_markers(
    output_path: Path,
    marker_events: list[tuple[float, str]],
    sample_rate: int,
    start_sample: int,
) -> Path:
    """Write beat events as Audacity-style tab-separated marker rows."""
    markers_path = output_path.with_name(f"{output_path.stem}_beats.txt")
    with markers_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, delimiter="\t", lineterminator="\n")
        for marker_time, label in marker_events:
            sample_index = start_sample + round(marker_time * sample_rate)
            timestamp = f"{sample_index / sample_rate:.6f}"
            writer.writerow((timestamp, timestamp, label))
    return markers_path


def save_sonogram(
    samples: np.ndarray,
    sample_rate: int,
    window_size: int,
    output_path: Path,
    show: bool = False,
    time_offset: float = 0,
    plot_title: Optional[str] = None,
    marker_events: Optional[list[tuple[float, str]]] = None,
) -> Path:
    if sample_rate <= 0:
        raise ValueError("sample rate must be positive")
    if window_size < 2:
        raise ValueError("window size must be at least 2 samples")

    audio = prepare_audio(samples)
    displayed_frequency = min(MAX_FREQUENCY_HZ, sample_rate / 2)
    hop_length = max(1, window_size // 4)
    n_mels = min(128, window_size // 2 + 1)
    mel_spectrogram = librosa.feature.melspectrogram(
        y=audio,
        sr=sample_rate,
        n_fft=window_size,
        hop_length=hop_length,
        n_mels=n_mels,
        fmax=displayed_frequency,
    )
    mel_db = librosa.power_to_db(mel_spectrogram, ref=np.max)
    figure, axis = plt.subplots(figsize=(32, 10))
    mesh = librosa.display.specshow(
        mel_db,
        sr=sample_rate,
        hop_length=hop_length,
        fmax=displayed_frequency,
        y_axis="mel",
        x_axis="time",
        ax=axis,
    )
    axis.set(
        title=plot_title or output_path.stem,
        xlabel="Time (seconds)",
        ylabel="Frequency (Hz)",
    )
    if marker_events:
        # Place each beat on every visible frequency tick; B2 dots are smaller.
        marker_times = np.array([time for time, _ in marker_events])
        marker_labels = [label for _, label in marker_events]
        lower_frequency, upper_frequency = axis.get_ylim()
        y_ticks = axis.get_yticks()
        marker_frequencies = y_ticks[
            (y_ticks >= min(lower_frequency, upper_frequency))
            & (y_ticks <= max(lower_frequency, upper_frequency))
        ]
        marker_sizes = np.repeat(
            [3 if label == "B2" else 6 for label in marker_labels],
            marker_frequencies.size,
        )
        axis.scatter(
            np.repeat(marker_times, marker_frequencies.size),
            np.tile(marker_frequencies, marker_times.size),
            color="white",
            edgecolors="black",
            linewidths=0.25,
            s=marker_sizes,
            zorder=5,
        )
        marker_axis = axis.secondary_xaxis(
            "bottom",
            functions=(lambda value: value, lambda value: value),
        )
        marker_axis.spines["bottom"].set_position(("outward", 24))
        marker_axis.spines["bottom"].set_visible(False)
        marker_axis.set_xticks(marker_times)
        marker_axis.set_xticklabels(marker_labels, rotation=90, fontsize=5)
        marker_axis.tick_params(axis="x", length=0, pad=2)
        axis.xaxis.labelpad = 48
    if time_offset:
        axis.xaxis.set_major_formatter(
            FuncFormatter(lambda value, _: f"{value + time_offset:g}")
        )
        axis.set_xlabel("Time in original audio (seconds)")
    figure.colorbar(mesh, ax=axis, label="Power (dB)")
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(figure)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="""
Create a mel spectrogram and export detected beat markers.
Beats are tracked from onset strength with a frame-wise tempo estimate and
kept only when supported by a nearby onset. Markers alternate B1/B2, with
long-gap and intensity cues able to restart the sequence at B1.
        """
    )
    parser.add_argument("audio_file", type=Path, help="Audio file to analyze.")
    parser.add_argument(
        "--window-size",
        type=parse_window_size,
        default=2048,
        metavar="SAMPLES",
        help="FFT size in samples (default: 2048).",
    )
    parser.add_argument(
        "--start",
        type=parse_nonnegative_seconds,
        default=0,
        metavar="SECONDS",
        help="Start time in seconds (default: 0).",
    )
    parser.add_argument(
        "--duration",
        type=parse_nonnegative_seconds,
        metavar="SECONDS",
        help="Duration in seconds (default: from start to end of file).",
    )
    parser.add_argument(
        "--beat-onset-tolerance",
        type=parse_nonnegative_seconds,
        default=BEAT_ONSET_TOLERANCE_SECONDS,
        metavar="SECONDS",
        help=f"Maximum onset distance for accepting a beat (default: {BEAT_ONSET_TOLERANCE_SECONDS}).",
    )
    parser.add_argument(
        "--no-beats",
        dest="detect_beats",
        action="store_false",
        default=True,
        help="Skip beat detection and marker export.",
    )
    parser.add_argument(
        "--extend-fading-tail",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Continue stopped beat tracking through onset-supported fade-out beats.",
    )
    parser.add_argument(
        "--beat-gap-reset-multiplier",
        type=float,
        default=BEAT_GAP_RESET_MULTIPLIER,
        metavar="RATIO",
        help=f"Reset to B1 when a gap exceeds this multiple of the local interval (default: {BEAT_GAP_RESET_MULTIPLIER}).",
    )
    parser.add_argument(
        "--beat-accent-reset-ratio",
        type=float,
        default=BEAT_ACCENT_RESET_RATIO,
        metavar="RATIO",
        help=f"Intensity ratio that can reset a B2 to B1 (default: {BEAT_ACCENT_RESET_RATIO}).",
    )
    parser.add_argument(
        "--beat-interval-min-ratio",
        type=float,
        default=BEAT_INTERVAL_MIN_RATIO,
        metavar="RATIO",
        help=f"Minimum local interval ratio for an intensity reset (default: {BEAT_INTERVAL_MIN_RATIO}).",
    )
    parser.add_argument(
        "--beat-interval-max-ratio",
        type=float,
        default=BEAT_INTERVAL_MAX_RATIO,
        metavar="RATIO",
        help=f"Maximum local interval ratio for an intensity reset (default: {BEAT_INTERVAL_MAX_RATIO}).",
    )
    parser.add_argument(
        "--sample-range",
        nargs=2,
        type=parse_nonnegative_sample,
        metavar=("START", "END"),
        help="Select half-open sample indices [START, END), instead of a time range.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="PNG path (default: <audio name>_sonogram.png).",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display the sonogram after saving it.",
    )
    args = parser.parse_args()
    if args.output is not None and args.output.suffix.lower() != ".png":
        parser.error("output path must have a .png extension")
    ratios = (
        args.beat_gap_reset_multiplier,
        args.beat_accent_reset_ratio,
        args.beat_interval_min_ratio,
        args.beat_interval_max_ratio,
    )
    if not all(math.isfinite(ratio) and ratio > 0 for ratio in ratios):
        parser.error("beat ratio options must be finite and greater than zero")
    if args.beat_interval_min_ratio > args.beat_interval_max_ratio:
        parser.error(
            "--beat-interval-min-ratio cannot exceed --beat-interval-max-ratio"
        )

    sample_rate, samples = ffmpegio.audio.read(str(args.audio_file))
    if sample_rate is None:
        parser.error("could not determine the audio sample rate")
    try:
        start_sample, end_sample = resolve_sample_range(
            len(samples),
            sample_rate,
            args.start,
            args.duration,
            (
                (args.sample_range[0], args.sample_range[1])
                if args.sample_range is not None
                else None
            ),
        )
    except ValueError as exc:
        parser.error(str(exc))

    output = args.output or args.audio_file.with_name(
        f"{args.audio_file.stem}_sonogram.png"
    )
    selected_audio = samples[start_sample:end_sample]
    if args.detect_beats:
        beat_times, beat_intensities = detect_beats_with_intensity(
            selected_audio,
            sample_rate,
            args.beat_onset_tolerance,
            args.extend_fading_tail,
        )
        marker_events = build_beat_events(
            beat_times,
            beat_intensities,
            gap_reset_multiplier=args.beat_gap_reset_multiplier,
            accent_reset_ratio=args.beat_accent_reset_ratio,
            interval_min_ratio=args.beat_interval_min_ratio,
            interval_max_ratio=args.beat_interval_max_ratio,
        )
    else:
        marker_events = []
    save_sonogram(
        selected_audio,
        sample_rate,
        args.window_size,
        output,
        show=args.show,
        time_offset=start_sample / sample_rate,
        plot_title=args.audio_file.name,
        marker_events=marker_events,
    )
    print(f"Saved mel spectrogram to {output}")
    if args.detect_beats:
        markers_path = save_beat_markers(
            output,
            marker_events,
            sample_rate,
            start_sample,
        )
        print(f"Saved {len(marker_events)} beat markers to {markers_path}")
    else:
        markers_path = output.with_name(f"{output.stem}_beats.txt")
        if markers_path.exists():
            markers_path.unlink()
        print("Beat detection disabled; no marker file written.")


if __name__ == "__main__":
    main()
