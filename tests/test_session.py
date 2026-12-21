import csv
import math
from pathlib import Path
import tempfile
import unittest

from game.data_logger import TELEMETRY_FIELDS, DataLogger
from game.physics import CarPhysics, CarState
from game.session import SAMPLE_INTERVAL, STEP, Controls, LapTracker, RaceSession
from game.track import TRACKS
from tests.scripted_driver import ScriptedDriver
from tools.check_data import check_file


GAS = Controls(throttle=1)


class LapTrackerTests(unittest.TestCase):
    def drive(self, *positions: float) -> int:
        """Move through track positions in small steps and count laps."""
        laps = LapTracker()
        count = 0
        here = 0.0
        for target in positions:
            steps = max(1, round(abs(target - here) / 0.01))
            for step in range(1, steps + 1):
                count += laps.update((here + (target - here) * step / steps) % 1.0)
            here = target
        return count

    def test_full_laps_count(self) -> None:
        self.assertEqual(self.drive(1.02), 1)
        self.assertEqual(self.drive(3.02), 3)

    def test_crossing_the_line_back_and_forth_does_not_count(self) -> None:
        self.assertEqual(self.drive(0.05, -0.05, 0.05, -0.05, 0.05), 0)

    def test_turning_back_before_the_line_does_not_count(self) -> None:
        self.assertEqual(self.drive(0.95, 0.02), 0)

    def test_driving_the_wrong_way_does_not_count(self) -> None:
        self.assertEqual(self.drive(-2.5), 0)
        # A real lap after a wrong-way lap still counts.
        self.assertEqual(self.drive(-1.0, 0.02), 1)


class RaceSessionTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def session(self, track_index: int = 1) -> RaceSession:
        session = RaceSession(TRACKS[track_index], DataLogger("tester", self.folder))
        self.addCleanup(session.logger.close)
        return session

    def rows(self, session: RaceSession) -> list[dict[str, str]]:
        with session.logger.path.open(newline="", encoding="utf-8") as file:
            return list(csv.DictReader(file))

    def test_row_holds_the_state_before_its_action(self) -> None:
        session = self.session()
        for _ in range(4):
            session.advance(GAS)
        first, second = self.rows(session)

        self.assertEqual((first["throttle"], float(first["speed"])), ("1", 0.0))
        self.assertEqual(float(first["acceleration"]), 0.0)
        expected = CarState(0.0, 0.0, 0.0)
        for _ in range(3):
            CarPhysics().update(expected, 0.0, 1.0, STEP)
        self.assertAlmostEqual(float(second["speed"]), expected.speed, places=3)
        self.assertEqual(second["previous_throttle"], "1")
        self.assertEqual(second["previous_action"], "accelerate")

    def test_nothing_in_a_row_depends_on_its_own_action(self) -> None:
        states = []
        for action in (Controls(1, -1), Controls(-1, 1)):
            session = self.session()
            for _ in range(30):
                session.advance(GAS)
            session.advance(action)
            row = self.rows(session)[-1]
            self.assertEqual(row["steering"], str(action.steering))
            for name in ("steering", "throttle", "session_id", "episode_id"):
                del row[name]
            states.append(row)
        self.assertEqual(*states)

    def test_rows_have_every_column_and_an_exact_interval(self) -> None:
        session = self.session()
        for _ in range(120):
            session.advance(GAS)
        rows = self.rows(session)

        self.assertEqual(tuple(rows[0]), TELEMETRY_FIELDS)
        self.assertTrue(all(value != "" for row in rows for value in row.values()))
        self.assertEqual(len(rows), 40)
        times = [float(row["timestamp"]) for row in rows]
        for before, after in zip(times, times[1:]):
            self.assertAlmostEqual(after - before, SAMPLE_INTERVAL, places=5)

    def test_recording_waits_for_the_first_pedal(self) -> None:
        session = self.session()
        for _ in range(100):
            session.advance(Controls(steering=1))
        self.assertFalse(session.logger.path.exists())
        self.assertEqual(session.lap_time, 0.0)

    def test_reset_starts_a_clean_episode(self) -> None:
        session = self.session()
        for _ in range(61):
            session.advance(Controls(1, 1))
        session.reset()
        session.reset()
        session.advance(GAS)
        session.advance(GAS)
        rows = self.rows(session)
        before, after = rows[-2], rows[-1]

        self.assertNotEqual(before["episode_id"], after["episode_id"])
        self.assertEqual(before["session_id"], after["session_id"])
        self.assertEqual([row["reset_event"] for row in rows].count("1"), 1)
        self.assertEqual(after["reset_event"], "1")
        self.assertEqual(float(after["acceleration"]), 0.0)
        self.assertEqual(after["previous_throttle"], "0")
        self.assertEqual(after["previous_steering"], "0")
        self.assertEqual(after["lap_number"], "1")

    def test_leaning_on_a_wall_is_one_collision(self) -> None:
        session = self.session()
        for _ in range(180):
            session.advance(GAS)
        rows = self.rows(session)

        self.assertGreater(sum(int(row["collision"]) for row in rows), 5)
        self.assertEqual(sum(int(row["collision_event"]) for row in rows), 1)
        self.assertEqual(session.collisions, 1)

    def test_rocking_over_the_finish_line_earns_no_lap(self) -> None:
        for index in range(len(TRACKS)):
            session = self.session(index)
            for step in range(60 * 30):
                phase = step / 60 % 6
                forward = phase < 0.7 or 3.2 <= phase < 4.4
                session.advance(Controls(throttle=1 if forward else -1))
            self.assertEqual(session.lap_times, [])

    def test_both_tracks_can_be_driven_without_touching_a_wall(self) -> None:
        for index in range(len(TRACKS)):
            session = self.session(index)
            driver = ScriptedDriver(reaction_steps=6)
            while len(session.lap_times) < 2 and session.steps < 60 * 40:
                session.advance(driver.controls(session))
            session.logger.close()

            self.assertEqual(len(session.lap_times), 2)
            self.assertEqual(session.collisions, 0)
            report = check_file(session.logger.path)
            self.assertEqual(report.errors, [])
            self.assertAlmostEqual(report.seconds, session.recorded_seconds)

    def test_car_always_stays_on_the_road(self) -> None:
        for index, track in enumerate(TRACKS):
            session = self.session(index)
            for step in range(60 * 20):
                steering = (-1, 0, 1, 0, 1)[step // 23 % 5]
                session.advance(Controls(steering, 1 if step // 90 % 4 else -1))
                car = session.car
                self.assertTrue(track.contains_vehicle(car.x, car.y, car.heading))
                self.assertTrue(math.isfinite(car.speed))


if __name__ == "__main__":
    unittest.main()
