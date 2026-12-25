import csv
import math
from pathlib import Path
import tempfile
import unittest

from game.data_logger import DataLogger, TELEMETRY_FIELDS, TELEMETRY_FORMAT
from game.physics import CarPhysics, CarState
from game.track import TRACKS, starting_position


class CarPhysicsTests(unittest.TestCase):
    def test_acceleration_and_braking_change_speed(self) -> None:
        physics = CarPhysics()
        car = CarState(0.0, 0.0, 0.0)

        acceleration = physics.update(car, steering=0.0, throttle=1.0, dt=0.1)
        self.assertGreater(car.speed, 0.0)
        self.assertGreater(acceleration, 0.0)

        physics.update(car, steering=0.0, throttle=-1.0, dt=0.1)
        self.assertLess(car.speed, 23.0)

    def test_holding_brake_at_rest_reverses_and_moves_backward(self) -> None:
        physics = CarPhysics()
        car = CarState(100.0, 100.0, 0.0)

        acceleration = physics.update(car, steering=0.0, throttle=-1.0, dt=0.1)

        self.assertLess(car.speed, 0.0)
        self.assertLess(car.x, 100.0)
        self.assertEqual(car.y, 100.0)
        self.assertLess(acceleration, 0.0)

    def test_forward_throttle_can_drive_out_of_reverse(self) -> None:
        physics = CarPhysics()
        car = CarState(0.0, 0.0, 0.0, speed=-20.0)

        physics.update(car, steering=0.0, throttle=1.0, dt=0.1)

        self.assertGreater(car.speed, -20.0)

    def test_steering_turns_only_while_moving(self) -> None:
        physics = CarPhysics()
        stopped = CarState(0.0, 0.0, 0.0)
        physics.update(stopped, steering=1.0, throttle=0.0, dt=0.1)
        self.assertEqual(stopped.heading, 0.0)

        moving = CarState(0.0, 0.0, 0.0, speed=100.0)
        physics.update(moving, steering=1.0, throttle=0.0, dt=0.1)
        self.assertGreater(moving.heading, 0.0)

    def test_turning_circle_is_tight_when_slow_and_wide_when_fast(self) -> None:
        physics = CarPhysics()

        def radius(speed: float) -> float:
            return speed / physics.turn_rate(speed)

        self.assertAlmostEqual(radius(100.0), physics.config.min_turn_radius)
        self.assertGreater(radius(400.0), 3.0 * radius(100.0))
        self.assertLess(physics.turn_rate(-100.0), 0.0)
        self.assertEqual(physics.turn_rate(0.0), 0.0)


class TrackTests(unittest.TestCase):
    def test_start_position_is_on_track_and_sensors_are_finite(self) -> None:
        track = TRACKS[1]
        x, y, heading = starting_position(track)

        self.assertTrue(track.contains(x, y))
        sensors = track.sensors(x, y, heading)
        self.assertEqual(
            set(sensors),
            {
                "sensor_left",
                "sensor_right",
                "sensor_front",
                "sensor_front_left",
                "sensor_front_right",
            },
        )
        self.assertTrue(all(0.0 < value <= 300.0 for value in sensors.values()))

    def test_inside_inner_boundary_is_not_drivable(self) -> None:
        track = TRACKS[1]
        self.assertFalse(track.contains(track.center_x, track.center_y))

    def test_vehicle_footprint_cannot_cross_track_boundary(self) -> None:
        track = TRACKS[1]
        x = track.center_x + track.outer_rx - 5.0
        y = track.center_y

        self.assertTrue(track.contains(x, y))
        self.assertFalse(track.contains_vehicle(x, y, heading=1.57079632679))

    def test_kart_track_start_and_finish_line_follow_route(self) -> None:
        track = TRACKS[0]
        x, y, heading = starting_position(track)
        tangent = (math.cos(heading), math.sin(heading))
        before = track.locate(x - tangent[0] * 4.0, y - tangent[1] * 4.0)
        after = track.locate(x + tangent[0] * 4.0, y + tangent[1] * 4.0)

        self.assertTrue(track.contains(x, y))
        self.assertTrue(track.contains_vehicle(x, y, heading))
        self.assertGreater(before.progress, 0.99)
        self.assertLess(after.progress, 0.01)

    def test_curvature_sign_tells_right_bends_from_left_bends(self) -> None:
        track = TRACKS[0]
        curvatures = [track.locate(x, y).curvature for x, y in track.centerline]

        self.assertGreater(max(curvatures), 0.01)
        self.assertLess(min(curvatures), -0.01)
        # The oval turns right all the way around; its ends have a known radius.
        oval = TRACKS[1]
        x, y, _ = starting_position(oval)
        self.assertAlmostEqual(oval.locate(x, y).curvature, 282.5 / 195.0**2, places=4)
        self.assertTrue(all(oval.locate(*p).curvature > 0 for p in oval.centerline))

    def test_position_is_measured_right_of_the_center_line(self) -> None:
        for track in TRACKS:
            x, y, heading = starting_position(track)
            for offset in (-20.0, 20.0):
                road = track.locate(
                    x - math.sin(heading) * offset, y + math.cos(heading) * offset
                )
                self.assertAlmostEqual(road.offset, offset, delta=0.5)

    def test_progress_grows_steadily_around_the_lap(self) -> None:
        for track in TRACKS:
            progress = [track.locate(x, y).progress for x, y in track.centerline[:-1]]
            self.assertEqual(progress[0], 0.0)
            self.assertEqual(progress, sorted(progress))
            self.assertGreater(progress[-1], 0.99)

    def test_glancing_wall_hit_slides_and_head_on_hit_stops(self) -> None:
        track = TRACKS[1]
        speeds = {}
        for name, heading in (("glancing", math.pi / 2 - 0.1), ("head-on", 0.0)):
            x = track.centerline[0][0]
            while track.contains_vehicle(x + 0.25, track.center_y, heading):
                x += 0.25
            start = (x, track.center_y, heading)
            car = CarState(*start, speed=300.0)
            CarPhysics().update(car, 0.0, 1.0, 1 / 60)
            self.assertTrue(track.resolve_wall_contact(car, start, 1 / 60))
            self.assertTrue(track.contains_vehicle(car.x, car.y, car.heading))
            speeds[name] = car.speed
        self.assertGreater(speeds["glancing"], 250.0)
        self.assertLess(speeds["head-on"], 20.0)

    def test_kart_track_rejects_points_far_from_road(self) -> None:
        track = TRACKS[0]
        x, y, heading = starting_position(track)
        outside_x = x - math.sin(heading) * (track.road_width + 20.0)
        outside_y = y + math.cos(heading) * (track.road_width + 20.0)

        self.assertFalse(track.contains(outside_x, outside_y))
        self.assertLessEqual(track.sensor_distance(x, y, heading + math.pi / 2), 100.0)

class DataLoggerTests(unittest.TestCase):
    def test_logger_writes_pre_action_schema_and_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            with DataLogger("test_player", Path(temp_dir)) as logger:
                episode_id = logger.episode_id
                logger.log(
                    {
                        "track_id": "kart_01",
                        "timestamp": 0.125,
                        "position_x": 12.5,
                        "speed": 31.0,
                        "steering": -1,
                        "throttle": 1,
                        "collision": 0,
                    }
                )
                output_path = logger.path
                session_id = logger.session_id

            with output_path.open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))

            self.assertEqual(len(rows), 1)
            self.assertEqual(tuple(rows[0]), TELEMETRY_FIELDS)
            self.assertEqual(rows[0]["player_id"], "test_player")
            self.assertEqual(rows[0]["session_id"], session_id)
            self.assertEqual(rows[0]["episode_id"], episode_id)
            self.assertEqual(rows[0]["telemetry_format"], TELEMETRY_FORMAT)
            self.assertEqual(rows[0]["timestamp"], "0.125000")
            self.assertEqual(rows[0]["track_id"], "kart_01")
            self.assertEqual(rows[0]["position_x"], "12.5")
            self.assertEqual(rows[0]["speed"], "31.0")
            self.assertEqual(rows[0]["steering"], "-1")
            self.assertEqual(rows[0]["throttle"], "1")

    def test_logger_starts_new_episode_without_changing_session(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            with DataLogger("test_player", Path(temp_dir)) as logger:
                session_id = logger.session_id
                old_episode_id = logger.episode_id

                new_episode_id = logger.start_episode()

                self.assertNotEqual(new_episode_id, old_episode_id)
                self.assertEqual(logger.episode_id, new_episode_id)
                self.assertEqual(logger.session_id, session_id)

    def test_logger_leaves_no_file_when_nothing_was_recorded(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            with DataLogger("test_player", Path(temp_dir) / "new") as logger:
                pass
            self.assertFalse(logger.path.exists())


if __name__ == "__main__":
    unittest.main()
