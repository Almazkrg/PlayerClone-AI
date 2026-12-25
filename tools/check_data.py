"""Check recorded sessions before training: python -m tools.check_data

Errors mean a file must not be used for training. Warnings mean it is worth
a look. The exit code is 1 when any file has an error.
"""

import argparse
import csv
from dataclasses import dataclass, field
import math
from pathlib import Path

from game.data_logger import TELEMETRY_FIELDS, TELEMETRY_FORMAT
from game.profiles import player_id_from_name
from game.session import SAMPLE_INTERVAL
from game.track import TRACKS
from tools.convert_legacy import ALL_TRACKS, CONVERTED_FORMAT, MAX_GAP


TEXT_FIELDS = {
    "player_id",
    "session_id",
    "track_id",
    "episode_id",
    "telemetry_format",
    "previous_action",
}
SHORT_SECONDS = 30.0
MANY_PARKED = 0.15
MANY_WALL = 0.15


@dataclass
class Report:
    path: Path
    player: str = "?"
    track: str = "?"
    seconds: float = 0.0
    laps: int = 0
    hits: int = 0
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def check_file(path: Path) -> Report:
    report = Report(path)
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        columns = tuple(reader.fieldnames or ())
        rows = list(reader)
    if columns != TELEMETRY_FIELDS:
        missing = [name for name in TELEMETRY_FIELDS if name not in columns]
        report.errors.append(f"old or unknown format, missing {len(missing)} columns")
        return report
    if not rows:
        report.errors.append("no data rows")
        return report

    report.player = rows[0]["player_id"]
    report.track = rows[0]["track_id"]
    report.seconds = len(rows) * SAMPLE_INTERVAL
    for name in ("player_id", "session_id", "track_id", "telemetry_format"):
        if len({row[name] for row in rows}) != 1:
            report.errors.append(f"more than one {name}")
    converted = rows[0]["telemetry_format"] == CONVERTED_FORMAT
    if rows[0]["telemetry_format"] not in (TELEMETRY_FORMAT, CONVERTED_FORMAT):
        report.errors.append(f"telemetry_format is not {TELEMETRY_FORMAT}")
    if report.player != player_id_from_name(report.player):
        report.warnings.append("player_id is not in its standard spelling")

    try:
        numbers = [
            {name: float(row[name]) for name in TELEMETRY_FIELDS if name not in TEXT_FIELDS}
            for row in rows
        ]
    except (TypeError, ValueError):
        report.errors.append("empty or non-numeric values")
        return report
    if not all(math.isfinite(value) for row in numbers for value in row.values()):
        report.errors.append("infinite or missing numbers")
        return report

    if any(row[name] not in (-1, 0, 1) for row in numbers for name in ("steering", "throttle")):
        report.errors.append("steering or throttle outside -1, 0, 1")
    _check_timing(report, rows, numbers, MAX_GAP if converted else None)
    _check_geometry(report, numbers)

    laps_by_episode: dict[str, int] = {}
    for row, values in zip(rows, numbers):
        laps_by_episode[row["episode_id"]] = int(values["lap_number"]) - 1
    report.laps = sum(laps_by_episode.values())
    report.hits = sum(int(row["collision_event"]) for row in numbers)

    parked = sum(row["speed"] == 0 for row in numbers) / len(rows)
    wall = sum(row["collision"] for row in numbers) / len(rows)
    if report.seconds < SHORT_SECONDS:
        report.warnings.append("short session")
    if not report.laps:
        report.warnings.append("no completed lap")
    if parked > MANY_PARKED:
        report.warnings.append(f"parked {parked:.0%} of the time")
    if wall > MANY_WALL:
        report.warnings.append(f"touching a wall {wall:.0%} of the time")
    return report


def _check_timing(
    report: Report,
    rows: list[dict[str, str]],
    numbers: list[dict[str, float]],
    max_gap: float | None = None,
) -> None:
    """Recordings have an exact interval; converted old ones only a bounded gap."""
    for index in range(1, len(rows)):
        interval = numbers[index]["timestamp"] - numbers[index - 1]["timestamp"]
        same_episode = rows[index]["episode_id"] == rows[index - 1]["episode_id"]
        if max_gap is not None:
            irregular = same_episode and interval > max_gap
        else:
            irregular = same_episode and abs(interval - SAMPLE_INTERVAL) > 1e-4
        if interval <= 0 or irregular:
            report.errors.append(f"irregular time step at row {index + 2}")
            return


def _check_geometry(report: Report, numbers: list[dict[str, float]]) -> None:
    """Recompute positions on the track, to catch data from a changed track."""
    track = ALL_TRACKS.get(report.track)
    if track is None:
        report.errors.append(f"unknown track {report.track}")
        return
    for row in numbers[::20]:
        road = track.locate(row["position_x"], row["position_y"])
        if (
            abs(math.remainder(road.progress - row["track_progress"], 1.0)) > 1e-3
            or abs(road.offset - row["distance_from_center"]) > 0.1
        ):
            report.errors.append("recorded on a different version of the track")
            return


def main() -> int:
    parser = argparse.ArgumentParser(description="Check recorded CSV sessions.")
    parser.add_argument(
        "folder", type=Path, nargs="?", default=Path("data/sessions/pre_action")
    )
    folder = parser.parse_args().folder
    reports = [check_file(path) for path in sorted(folder.glob("*.csv"))]
    if not reports:
        print(f"No CSV files in {folder}")
        return 1

    for report in reports:
        status = "ERROR" if report.errors else "WARN" if report.warnings else "OK"
        notes = "; ".join(report.errors + report.warnings)
        print(
            f"{status:<6}{report.path.stem[:8]}  {report.player:<20} {report.track:<8}"
            f" {report.seconds / 60:5.1f} min {report.laps:3d} laps {report.hits:3d} hits  {notes}"
        )

    print("\nUsable data per player and track")
    usable = [report for report in reports if not report.errors]
    for player, track in sorted({(report.player, report.track) for report in usable}):
        own = [r for r in usable if (r.player, r.track) == (player, track)]
        print(
            f"  {player:<20} {track:<8} {len(own):3d} sessions"
            f" {sum(r.seconds for r in own) / 60:6.1f} min {sum(r.laps for r in own):4d} laps"
        )
    failed = len(reports) - len(usable)
    print(f"\n{len(usable)} usable, {failed} with errors")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
