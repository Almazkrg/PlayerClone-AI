import csv
from pathlib import Path
import tempfile
import unittest

from game.data_logger import DataLogger
from game.session import Controls, RaceSession
from game.track import TRACKS
from tools.check_data import check_file
from tools.convert_legacy import CONVERTED_FORMAT, convert_file

OLD_FIELDS = (
    "player_id", "session_id", "track_id", "timestamp", "position_x", "position_y",
    "speed", "acceleration", "heading_angle", "sensor_left", "sensor_right",
    "sensor_front", "track_curvature", "previous_action", "steering", "throttle",
    "collision",
)


class ConvertLegacyTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def old_file(self) -> tuple[Path, list[dict[str, str]]]:
        """An old-style file: two tracks, a return to the start, changing commands."""
        rows = []
        for track_index, steps in ((0, 150), (0, 90), (1, 120)):
            session = RaceSession(TRACKS[track_index], DataLogger("Almaz", self.folder / "raw"))
            for step in range(steps):
                session.advance(Controls((-1, 0, 1)[step // 20 % 3], 1 if step % 50 < 40 else 0))
            session.logger.close()
            with session.logger.path.open(newline="", encoding="utf-8") as file:
                rows += list(csv.DictReader(file))
        start = float(rows[0]["timestamp"])
        old = []
        for index, row in enumerate(rows):
            row = {name: row[name] for name in OLD_FIELDS}
            row.update(session_id="old-session", player_id="Almaz", timestamp=f"{start + index * 0.05:.3f}")
            old.append(row)
        path = self.folder / "old.csv"
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=OLD_FIELDS)
            writer.writeheader()
            writer.writerows(old)
        return path, old

    def test_states_are_paired_with_the_next_action(self) -> None:
        path, old = self.old_file()
        out = self.folder / "out"
        out.mkdir()
        records = convert_file(path, out)

        self.assertEqual(sorted(r["track_id"] for r in records), ["kart_01", "oval_02"])
        kart = next(r for r in records if r["track_id"] == "kart_01")
        with (out / kart["file"]).open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(kart["episodes"], 2)
        self.assertEqual(rows[0]["position_x"], old[0]["position_x"])
        for index in range(40):
            self.assertEqual(rows[index]["steering"], old[index + 1]["steering"])
            self.assertEqual(rows[index]["throttle"], old[index + 1]["throttle"])
        self.assertEqual({r["player_id"] for r in rows}, {"almaz"})
        self.assertEqual({r["telemetry_format"] for r in rows}, {CONVERTED_FORMAT})
        self.assertEqual(sum(int(r["reset_event"]) for r in rows), 1)
        for record in records:
            self.assertEqual(check_file(out / record["file"]).errors, [])

    def test_prototype_files_with_the_car_off_the_road_are_skipped(self) -> None:
        path, old = self.old_file()
        for row in old[: len(old) // 2]:
            row["position_x"] = "-500"
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=OLD_FIELDS)
            writer.writeheader()
            writer.writerows(old)
        (record,) = convert_file(path, self.folder)
        self.assertIn("early prototype", record["skipped"])


if __name__ == "__main__":
    unittest.main()
