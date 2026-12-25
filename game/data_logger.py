"""Session-based CSV telemetry logger."""

from collections.abc import Callable
import csv
from pathlib import Path
import time
from typing import TextIO
import uuid


TELEMETRY_FIELDS = (
    "player_id",
    "session_id",
    "track_id",
    "timestamp",
    "position_x",
    "position_y",
    "speed",
    "acceleration",
    "heading_angle",
    "sensor_left",
    "sensor_right",
    "sensor_front",
    "track_curvature",
    "previous_action",
    "steering",
    "throttle",
    "collision",
    "episode_id",
    "telemetry_format",
    "sensor_front_left",
    "sensor_front_right",
    "track_progress",
    "distance_from_center",
    "heading_error",
    "previous_steering",
    "previous_throttle",
    "lap_number",
    "lap_time",
    "collision_event",
    "reset_event",
)
TELEMETRY_FORMAT = "pre_action"


class DataLogger:
    """Writes one CSV per session. The file appears with the first sample."""

    def __init__(
        self,
        player_id: str = "player_1",
        output_dir: Path = Path("data/sessions/pre_action"),
        make_id: Callable[[], str] = lambda: str(uuid.uuid4()),
    ) -> None:
        self.player_id = player_id
        self._make_id = make_id
        self.session_id = make_id()
        self.episode_id = make_id()
        self.started_at = time.monotonic()
        self.path = output_dir / f"{self.session_id}.csv"
        self._file: TextIO | None = None
        self._writer: csv.DictWriter | None = None

    def _open(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open("w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._file, fieldnames=TELEMETRY_FIELDS)
        self._writer.writeheader()

    def start_episode(self) -> str:
        self.episode_id = self._make_id()
        return self.episode_id

    def log(self, sample: dict[str, object]) -> None:
        row = {field: sample.get(field, "") for field in TELEMETRY_FIELDS}
        row["player_id"] = self.player_id
        row["session_id"] = self.session_id
        row["episode_id"] = self.episode_id
        row["telemetry_format"] = TELEMETRY_FORMAT
        timestamp = sample.get("timestamp")
        if timestamp is None:
            timestamp = time.monotonic() - self.started_at
        if not isinstance(timestamp, (int, float)):
            raise TypeError("Telemetry timestamp must be a number of seconds.")
        row["timestamp"] = f"{timestamp:.6f}"
        if self._file is None:
            self._open()
        self._writer.writerow(row)
        self._file.flush()

    def close(self) -> None:
        if self._file is not None:
            self._file.close()

    def __enter__(self) -> "DataLogger":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
