"""Bring the old 17-column recordings into the current format: python -m tools.convert_legacy

The old game wrote each row after applying its action. Here the car's state in
one row is paired with the action in the next row, which is the action chosen
in that state. Track features and sensors are recomputed from the recorded
position. The old car physics cannot be changed, so these files are labelled
post_action_converted and must not be mixed with pre_action recordings.
Files from early prototypes, where the car could leave the road, are skipped.
"""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import uuid

from game.data_logger import TELEMETRY_FIELDS
from game.physics import CarState
from game.profiles import player_id_from_name
from game.session import CHECKPOINTS, NEW_CONTACT_STEPS, STEPS_PER_SAMPLE, LapTracker, action_name
from game.sensors import observe
from game.track import TRACKS, Track


CONVERTED_FORMAT = "post_action_converted"
# oval_01 was removed from the game before it was committed. Its size is
# recovered from the old recordings: the start position (815, 360), the
# recorded curvature there, and the sensor readings, which this shape
# reproduces to within the old 2 px resolution.
LEGACY_TRACKS = (Track("oval_01", "Old Oval", 500.0, 360.0, 391.0, 270.1, 239.0, 119.9),)
ALL_TRACKS = {track.track_id: track for track in TRACKS + LEGACY_TRACKS}

JUMP = 60.0  # px between rows: the car was put back on the start line.
MAX_GAP = 0.15  # s between rows
MAX_OFF_ROAD = 0.01  # Share of rows with the car off the road that marks a prototype file.
NEW_CONTACT_ROWS = math.ceil(NEW_CONTACT_STEPS / STEPS_PER_SAMPLE)


def stretches(rows: list[dict[str, str]]) -> list[list[dict[str, str]]]:
    """Split a file where the track changes, the car jumps, or time skips."""
    parts: list[list[dict[str, str]]] = [[rows[0]]]
    for before, now in zip(rows, rows[1:]):
        jump = math.dist(
            (float(before["position_x"]), float(before["position_y"])),
            (float(now["position_x"]), float(now["position_y"])),
        )
        gap = float(now["timestamp"]) - float(before["timestamp"])
        if now["track_id"] != before["track_id"] or jump > JUMP or not 0 < gap <= MAX_GAP:
            parts.append([])
        parts[-1].append(now)
    return [part for part in parts if len(part) >= 2]


def convert_file(path: Path, output: Path) -> list[dict[str, object]]:
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    record: dict[str, object] = {
        "source_file": path.name,
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "source_rows": len(rows),
    }
    if not rows or len(rows[0]) != 17:
        return [{**record, "skipped": "not a 17-column recording"}]
    unknown = {row["track_id"] for row in rows} - set(ALL_TRACKS)
    if unknown:
        return [{**record, "skipped": f"unknown track {sorted(unknown)}"}]
    off_road = sum(
        not ALL_TRACKS[row["track_id"]].contains_vehicle(
            float(row["position_x"]), float(row["position_y"]), float(row["heading_angle"])
        )
        for row in rows
    )
    if off_road > MAX_OFF_ROAD * len(rows):
        return [{**record, "skipped": f"early prototype: car off the road in {off_road / len(rows):.0%} of rows"}]

    original = rows[0]["session_id"]
    player = player_id_from_name(rows[0]["player_id"])
    by_track: dict[str, list[dict[str, object]]] = {}
    for number, part in enumerate(stretches(rows)):
        track = ALL_TRACKS[part[0]["track_id"]]
        written = by_track.setdefault(track.track_id, [])
        session = str(uuid.uuid5(uuid.NAMESPACE_URL, f"playerclone/legacy/{original}/{track.track_id}"))
        episode = str(uuid.uuid5(uuid.NAMESPACE_URL, f"playerclone/legacy/{original}/{number}"))
        laps = LapTracker()
        laps._progress = observe(track, CarState(float(part[0]["position_x"]), float(part[0]["position_y"]), 0.0)).get("track_progress", 0.0)
        lap_number, lap_start = 1, float(part[0]["timestamp"])
        rows_since_contact = NEW_CONTACT_ROWS
        previous_speed = None
        previous_time = None
        for index, (now, after) in enumerate(zip(part, part[1:])):
            time = float(now["timestamp"])
            speed = float(now["speed"])
            car = CarState(float(now["position_x"]), float(now["position_y"]), float(now["heading_angle"]), speed)
            features = observe(track, car)
            if laps.update(features["track_progress"]):
                lap_number += 1
                lap_start = time
            contact = now["collision"] == "1"
            new_contact = contact and rows_since_contact >= NEW_CONTACT_ROWS
            rows_since_contact = 0 if contact else rows_since_contact + 1
            written.append(
                {
                    **features,
                    "player_id": player,
                    "session_id": session,
                    "track_id": track.track_id,
                    "timestamp": f"{time:.6f}",
                    "acceleration": round((speed - previous_speed) / (time - previous_time), 3)
                    if previous_speed is not None
                    else 0.0,
                    "previous_action": action_name(int(now["throttle"]), speed),
                    "previous_steering": int(now["steering"]) if index else 0,
                    "previous_throttle": int(now["throttle"]) if index else 0,
                    "steering": int(after["steering"]),
                    "throttle": int(after["throttle"]),
                    "collision": int(contact),
                    "collision_event": int(new_contact),
                    "episode_id": episode,
                    "telemetry_format": CONVERTED_FORMAT,
                    "lap_number": lap_number,
                    "lap_time": round(time - lap_start, 3),
                    "reset_event": int(index == 0 and len(written) > 0),
                }
            )
            if index == 0:
                written[-1]["previous_action"] = "neutral"
            previous_speed, previous_time = speed, time

    results = []
    for track_id, written in by_track.items():
        session = written[0]["session_id"]
        target = output / f"{session}.csv"
        with target.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=TELEMETRY_FIELDS)
            writer.writeheader()
            writer.writerows(written)
        results.append(
            {
                **record,
                "original_session_id": original,
                "file": target.name,
                "session_id": session,
                "player_id": player,
                "track_id": track_id,
                "rows": len(written),
                "episodes": len({row["episode_id"] for row in written}),
                "laps": sum(
                    1
                    for a, b in zip(written, written[1:])
                    if b["lap_number"] > a["lap_number"] and a["episode_id"] == b["episode_id"]
                ),
            }
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, default=Path("data/sessions"))
    parser.add_argument("--output", type=Path, default=Path("data/legacy_converted"))
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error(f"{args.output} is not empty; choose a new folder.")
    args.output.mkdir(parents=True, exist_ok=True)

    records = [r for path in sorted(args.input.glob("*.csv")) for r in convert_file(path, args.output)]
    (args.output / "manifest.json").write_text(
        json.dumps(
            {
                "source": "real",
                "telemetry_format": CONVERTED_FORMAT,
                "note": "Old physics. State at row t paired with the action of row t+1. Do not mix with pre_action.",
                "legacy_tracks": {t.track_id: [t.outer_rx, t.outer_ry, t.inner_rx, t.inner_ry] for t in LEGACY_TRACKS},
                "sessions": records,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    kept = [r for r in records if "skipped" not in r]
    for record in records:
        status = record.get("skipped") or (
            f"{record['track_id']}: {record['rows']} rows, {record['episodes']} episodes, {record['laps']} laps"
        )
        print(f"{record['source_file'][:8]}  {status}")
    sources = len({r["source_file"] for r in records})
    used = len({r["source_file"] for r in kept})
    print(f"\nConverted {used} of {sources} files into {len(kept)} files, {sum(r['rows'] for r in kept)} rows -> {args.output}")


if __name__ == "__main__":
    main()
