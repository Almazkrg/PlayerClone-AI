"""Validate session files in recorder order and annotate continuous segments."""
from collections import Counter
import csv
import json
import math
from pathlib import Path

from game.physics import PhysicsConfig
from ml.preprocessing.schema import ACTIONS, NUMERIC, TARGETS, validate_header


def check_values(row):
    issues = []
    values = dict(row)
    for key, raw in row.items():
        if raw is None or not raw.strip():
            issues.append(f"missing:{key}")
            continue
        if key in NUMERIC:
            try:
                number = float(raw)
            except ValueError:
                number = math.nan
            if not math.isfinite(number):
                issues.append(f"invalid_number:{key}")
            elif key in TARGETS and number not in (-1, 0, 1):
                issues.append(f"invalid_target:{key}")
            elif key == "collision" and number not in (0, 1):
                issues.append("invalid:collision")
            elif key == "timestamp" and number < 0:
                issues.append("negative_timestamp")
            elif key.startswith("sensor_") and not 0 <= number <= 300:
                issues.append(f"out_of_range:{key}")
            elif key == "speed" and not -PhysicsConfig.max_reverse_speed <= number <= PhysicsConfig.max_speed:
                issues.append("out_of_range:speed")
            elif key == "track_curvature" and number < 0:
                issues.append("out_of_range:track_curvature")
            else:
                values[key] = int(number) if key in (*TARGETS, "collision") else number
        elif key == "previous_action" and raw not in ACTIONS:
            issues.append("invalid:previous_action")
    return values, issues


def segment_breaks(previous, current, max_gap):
    reasons = []
    for field, reason in (("track_id", "track_change"), ("episode_id", "episode_change")):
        if current.get(field) != previous.get(field):
            reasons.append(reason)
    dt = current["timestamp"] - previous["timestamp"]
    if dt > max_gap + 1e-9:
        reasons.append("time_gap")
    distance = math.hypot(current["position_x"] - previous["position_x"],
                          current["position_y"] - previous["position_y"])
    # Allow one capped physics frame of sampling jitter and coordinate rounding.
    if distance > PhysicsConfig.max_speed * (dt + 0.05) + 0.01:
        reasons.append("position_jump")
    return reasons


def read_session(path, mode, max_gap, manifest_entry=None):
    accepted, rejected, boundaries = [], [], []
    seen_rows, seen_times = set(), set()
    identity = None
    segment = 0
    previous = None
    last_time = None
    total = 0
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle, strict=True)
        header = next(reader, None)
        validate_header(header, mode)
        for total, cells in enumerate(reader, start=1):
            line = reader.line_num
            issues = []
            if len(cells) != len(header):
                issues.append("wrong_field_count")
            row = dict.fromkeys(header)
            row.update(zip(header, cells))
            if "telemetry_format" in header and row.get("telemetry_format") != mode:
                raise ValueError(f"{path}:{line}: missing or conflicting telemetry_format")
            values, value_issues = check_values(row)
            issues.extend(value_issues)
            if tuple(cells) in seen_rows:
                issues.append("duplicate_row")
            seen_rows.add(tuple(cells))
            if isinstance(values.get("timestamp"), float):
                time = values["timestamp"]
                if time in seen_times:
                    issues.append("duplicate_timestamp")
                elif last_time is not None and time < last_time:
                    issues.append("timestamp_regression")
            if issues:
                rejected.append(dict(line=line, reasons=issues))
                previous = None
                continue

            current_identity = values["player_id"], values["session_id"]
            if identity is not None and current_identity != identity:
                raise ValueError(f"{path}:{line}: conflicting player/session identity")
            identity = current_identity
            if manifest_entry and any(values[k] != manifest_entry[k]
                                      for k in ("player_id", "session_id", "track_id")):
                raise ValueError(f"{path}:{line}: session metadata disagrees with manifest")
            if previous is None:
                reasons = ["after_invalid" if rejected else "start"]
            else:
                reasons = segment_breaks(previous, values, max_gap)
            if reasons:
                segment += 1
                boundaries.append(dict(line=line, reasons=reasons))
            values.update(segment_id=segment, source_file=path.name, source_line=line)
            accepted.append(values)
            seen_times.add(time)
            previous, last_time = values, time
    if manifest_entry and total != manifest_entry["rows"]:
        raise ValueError(f"{path}: row count disagrees with manifest")
    return accepted, dict(file=path.name, rows=total, valid=len(accepted), rejected=rejected,
                          segments=segment, boundaries=boundaries)


def load_sessions(directory, mode, source, max_gap=0.15):
    directory = Path(directory)
    if source not in ("real", "synthetic") or not math.isfinite(max_gap) or max_gap <= 0:
        raise ValueError("Expected a declared source and a positive finite maximum gap.")
    files = sorted(directory.glob("*.csv"))
    if not files:
        raise ValueError(f"No CSV sessions in {directory}")
    entries = {}
    manifest_path = directory / "manifest.json"
    if source == "synthetic" or manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (manifest["source"] != source or manifest["telemetry_format"] != mode or
                manifest["is_synthetic"] != (source == "synthetic")):
            raise ValueError("Declared source or telemetry format disagrees with manifest")
        entries = {entry["file"]: entry for entry in manifest["sessions"]}
        if len(entries) != len(manifest["sessions"]) or set(entries) != {p.name for p in files}:
            raise ValueError("CSV inventory disagrees with manifest")
    rows, reports, sessions = [], [], set()
    for path in files:
        accepted, report = read_session(path, mode, max_gap, entries.get(path.name))
        if accepted:
            session = accepted[0]["session_id"]
            if session in sessions:
                raise ValueError(f"Duplicate session_id across files: {session}")
            sessions.add(session)
        rows.extend(accepted)
        reports.append(report)
    counts = Counter(reason for report in reports for row in report["rejected"]
                     for reason in row["reasons"])
    total = sum(report["rows"] for report in reports)
    return rows, dict(source=source, telemetry_format=mode, max_gap_seconds=max_gap,
                      files=reports, rows=total, valid=len(rows), rejected=total-len(rows),
                      reason_counts=dict(counts), segments=sum(r["segments"] for r in reports))
