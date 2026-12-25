import csv
from pathlib import Path
import tempfile
import unittest

from game.data_logger import DataLogger
from game.session import Controls, RaceSession
from game.track import TRACKS
from tools.check_data import check_file


class CheckDataTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        session = RaceSession(TRACKS[1], DataLogger("tester", Path(folder.name)))
        for _ in range(90):
            session.advance(Controls(0, 1))
        session.logger.close()
        self.path = session.logger.path

    def change(self, edit) -> list[str]:
        """Edit the rows of a valid file and return the errors found."""
        with self.path.open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        rows = edit(rows) or rows
        with self.path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        return check_file(self.path).errors

    def test_valid_file_has_no_errors(self) -> None:
        self.assertEqual(check_file(self.path).errors, [])

    def test_missing_row_is_found(self) -> None:
        errors = self.change(lambda rows: rows[:10] + rows[11:])
        self.assertEqual(errors, ["irregular time step at row 12"])

    def test_old_format_is_found(self) -> None:
        errors = self.change(lambda rows: [dict(list(row.items())[:17]) for row in rows])
        self.assertIn("old or unknown format", errors[0])

    def test_changed_track_is_found(self) -> None:
        def shift(rows: list[dict[str, str]]) -> None:
            for row in rows:
                row["position_x"] = str(float(row["position_x"]) + 5.0)

        self.assertEqual(self.change(shift), ["recorded on a different version of the track"])

    def test_mixed_players_and_empty_values_are_found(self) -> None:
        def mix(rows: list[dict[str, str]]) -> None:
            rows[3]["player_id"] = "someone_else"
            rows[4]["speed"] = ""

        errors = self.change(mix)
        self.assertIn("more than one player_id", errors)
        self.assertIn("empty or non-numeric values", errors)


class SyntheticDataTests(unittest.TestCase):
    def test_synthetic_sessions_are_valid_labelled_and_repeatable(self) -> None:
        from tools.make_synthetic import make_session

        files = []
        for _ in range(2):
            folder = tempfile.TemporaryDirectory()
            self.addCleanup(folder.cleanup)
            record = make_session((7, "synthetic_player_1", "careful", 0, 0, 5.0, Path(folder.name)))
            files.append((Path(folder.name) / record["file"]).read_bytes())
            report = check_file(Path(folder.name) / record["file"])
            self.assertEqual(report.errors, [])
            self.assertEqual(report.player, "synthetic_player_1")
        self.assertEqual(files[0], files[1])


if __name__ == "__main__":
    unittest.main()
