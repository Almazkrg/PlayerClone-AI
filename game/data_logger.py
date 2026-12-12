"""Session-based CSV telemetry logger."""

import csv
from pathlib import Path
import time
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
)


class DataLogger:
    def __init__(
        self,
        player_id: str = "player_1",
        output_dir: Path = Path("data/sessions"),
    ) -> None:
        self.player_id = player_id
        self.session_id = str(uuid.uuid4())
        self.started_at = time.monotonic()
        output_dir.mkdir(parents=True, exist_ok=True)
        self.path = output_dir / f"{self.session_id}.csv"
        self._file = self.path.open("w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._file, fieldnames=TELEMETRY_FIELDS)
        self._writer.writeheader()

    def log(self, sample: dict[str, object]) -> None:
        row = {field: sample.get(field, "") for field in TELEMETRY_FIELDS}
        row["player_id"] = self.player_id
        row["session_id"] = self.session_id
        row["timestamp"] = f"{time.monotonic() - self.started_at:.3f}"
        self._writer.writerow(row)
        self._file.flush()

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> "DataLogger":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
