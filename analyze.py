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
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
SONOGRAM_SCRIPT = ROOT / "sonogram.py"
MUSIC_DIRECTORY = ROOT / "music"
AUDIO_SUFFIXES = {".flac", ".m4a", ".mp3", ".ogg", ".wav"}
MAX_WORKERS = 4
CONFIG_OPTIONS = {
    "window_size": "--window-size",
    "start": "--start",
    "duration": "--duration",
    "sample_range": "--sample-range",
    "detect_beats": "--no-beats",
    "beat_onset_tolerance": "--beat-onset-tolerance",
    "extend_fading_tail": "--extend-fading-tail",
    "beat_gap_reset_multiplier": "--beat-gap-reset-multiplier",
    "beat_accent_reset_ratio": "--beat-accent-reset-ratio",
    "beat_interval_min_ratio": "--beat-interval-min-ratio",
    "beat_interval_max_ratio": "--beat-interval-max-ratio",
}


def load_config(config_path: Path) -> dict[str, object]:
    if not config_path.exists():
        return {}
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"Could not read config {config_path}: {exc}") from exc
    if not isinstance(config, dict):
        raise SystemExit(f"Config {config_path} must contain a JSON object of options")

    allowed_options = CONFIG_OPTIONS.keys() | {"skip"}
    unknown = set(config) - allowed_options
    if unknown:
        raise SystemExit(
            f"Unknown options in {config_path}: {', '.join(sorted(unknown))}"
        )
    for key in ("window_size",):
        if key in config and (type(config[key]) is not int or config[key] < 2):
            raise SystemExit(f"{config_path}: {key} must be an integer >= 2")
    if (
        "extend_fading_tail" in config
        and type(config["extend_fading_tail"]) is not bool
    ):
        raise SystemExit(f"{config_path}: extend_fading_tail must be true or false")
    if "detect_beats" in config and type(config["detect_beats"]) is not bool:
        raise SystemExit(f"{config_path}: detect_beats must be true or false")
    if "skip" in config and type(config["skip"]) is not bool:
        raise SystemExit(f"{config_path}: skip must be true or false")
    for key in ("start", "beat_onset_tolerance"):
        if key in config and (
            type(config[key]) not in (int, float)
            or not math.isfinite(config[key])
            or config[key] < 0
        ):
            raise SystemExit(f"{config_path}: {key} must be finite and non-negative")
    for key in (
        "duration",
        "beat_gap_reset_multiplier",
        "beat_accent_reset_ratio",
        "beat_interval_min_ratio",
        "beat_interval_max_ratio",
    ):
        if key in config and (
            type(config[key]) not in (int, float)
            or not math.isfinite(config[key])
            or config[key] <= 0
        ):
            raise SystemExit(f"{config_path}: {key} must be finite and positive")
    if "sample_range" in config:
        sample_range = config["sample_range"]
        if (
            not isinstance(sample_range, list)
            or len(sample_range) != 2
            or any(type(sample) is not int or sample < 0 for sample in sample_range)
            or sample_range[0] >= sample_range[1]
        ):
            raise SystemExit(
                f"{config_path}: sample_range must be [START, END] with 0 <= START < END"
            )
    if (
        "beat_interval_min_ratio" in config
        and "beat_interval_max_ratio" in config
        and config["beat_interval_min_ratio"] > config["beat_interval_max_ratio"]
    ):
        raise SystemExit(
            f"{config_path}: beat_interval_min_ratio cannot exceed beat_interval_max_ratio"
        )
    return config


def build_sonogram_command(
    audio_file: Path,
    output_path: Path,
    file_settings: dict[str, object],
) -> list[str]:
    command = [sys.executable, str(SONOGRAM_SCRIPT), str(audio_file)]
    command.extend(("--output", str(output_path)))
    for setting, option in CONFIG_OPTIONS.items():
        value = file_settings.get(setting)
        if value is not None:
            if setting == "detect_beats":
                if not value:
                    command.append(option)
                continue
            if setting == "extend_fading_tail":
                option = option if value else "--no-extend-fading-tail"
                command.append(option)
                continue
            values = value if isinstance(value, list) else [value]
            command.extend((option, *(str(item) for item in values)))
    return command


def run_sonogram(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def resolve_output_paths(
    audio_files: list[Path],
) -> dict[Path, Path]:
    candidates = [
        (
            audio_file,
            audio_file.parent / f"{audio_file.stem}_sonogram.png",
        )
        for audio_file in audio_files
    ]
    counts: dict[str, int] = {}
    for _, candidate in candidates:
        key = str(candidate.resolve()).casefold()
        counts[key] = counts.get(key, 0) + 1

    output_paths: dict[Path, Path] = {}
    duplicate_indexes: dict[str, int] = {}
    for audio_file, candidate in candidates:
        key = str(candidate.resolve()).casefold()
        if counts[key] > 1:
            duplicate_index = duplicate_indexes.get(key, 0) + 1
            duplicate_indexes[key] = duplicate_index
            suffix = audio_file.suffix.lower().lstrip(".") or "audio"
            candidate = candidate.with_name(
                f"{audio_file.stem}_{suffix}_{duplicate_index}_sonogram.png"
            )
        output_paths[audio_file] = candidate
    return output_paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create sonograms and beat markers for the given audio files. "
            "With no files, analyzes supported audio files in music/. Each file "
            "can have adjacent per-file options in <audio filename>.json."
        )
    )
    parser.add_argument(
        "audio_files",
        nargs="*",
        type=Path,
        help="Audio files to analyze (default: supported files in music/).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    audio_files = args.audio_files
    if not audio_files:
        if not MUSIC_DIRECTORY.is_dir():
            raise SystemExit(f"Audio directory not found: {MUSIC_DIRECTORY}")
        audio_files = sorted(
            path
            for path in MUSIC_DIRECTORY.iterdir()
            if path.is_file() and path.suffix.lower() in AUDIO_SUFFIXES
        )
    audio_files = list(dict.fromkeys(path.resolve() for path in audio_files))
    missing_files = [path for path in audio_files if not path.is_file()]
    if missing_files:
        for path in missing_files:
            print(f"Audio file not found: {path}", file=sys.stderr)
        raise SystemExit(2)
    if not audio_files:
        raise SystemExit(f"No supported audio files found in {MUSIC_DIRECTORY}")

    file_configs = {
        audio_file: load_config(audio_file.with_name(f"{audio_file.name}.json"))
        for audio_file in audio_files
    }
    skipped_files = [
        audio_file
        for audio_file in audio_files
        if file_configs[audio_file].get("skip", False)
    ]
    for audio_file in skipped_files:
        print(f"Skipped {audio_file.name} (disabled in its JSON config).")
    audio_files = [
        audio_file
        for audio_file in audio_files
        if not file_configs[audio_file].get("skip", False)
    ]
    if not audio_files:
        return

    output_paths = resolve_output_paths(audio_files)
    print(
        f"Analyzing {len(audio_files)} audio file(s) with up to {MAX_WORKERS} workers."
    )
    failures: list[tuple[Path, str]] = []
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {
            executor.submit(
                run_sonogram,
                build_sonogram_command(
                    audio_file,
                    output_paths[audio_file],
                    file_configs[audio_file],
                ),
            ): audio_file
            for audio_file in audio_files
        }
        for future in as_completed(futures):
            audio_file = futures[future]
            try:
                result = future.result()
            except OSError as exc:
                failures.append((audio_file, str(exc)))
                print(f"Failed {audio_file.name}: {exc}", file=sys.stderr)
                continue
            if result.stdout:
                print(result.stdout, end="")
            if result.returncode:
                detail = result.stderr.strip() or f"exit code {result.returncode}"
                failures.append((audio_file, detail))
                print(f"Failed {audio_file.name}: {detail}", file=sys.stderr)
            elif result.stderr:
                print(result.stderr, end="", file=sys.stderr)

    if failures:
        raise SystemExit(f"{len(failures)} of {len(audio_files)} file(s) failed.")


if __name__ == "__main__":
    main()
