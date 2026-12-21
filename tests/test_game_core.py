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


class TrackTests(unittest.TestCase):
    def test_start_position_is_on_track_and_sensors_are_finite(self) -> None:
        track = TRACKS[1]
        x, y, heading = starting_position(track)

        self.assertTrue(track.contains(x, y))
        sensors = track.sensors(x, y, heading)
        self.assertEqual(set(sensors), {"sensor_left", "sensor_right", "sensor_front"})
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

    def test_boundary_collision_restores_previous_valid_position(self) -> None:
        track = TRACKS[1]
        previous_position = (
            track.center_x + track.centerline_rx,
            track.center_y,
            1.57079632679,
        )
        outside_position = (
            track.center_x + track.outer_rx - 5.0,
            track.center_y,
            1.57079632679,
        )

        x, y, heading, collided = track.resolve_vehicle_position(
            *outside_position,
            previous_position,
        )

        self.assertTrue(collided)
        self.assertEqual((x, y, heading), previous_position)
        self.assertTrue(track.contains_vehicle(x, y, heading))

    def test_finish_line_counts_forward_crossing_only(self) -> None:
        track = TRACKS[1]
        x = track.center_x + track.centerline_rx

        self.assertTrue(
            track.crossed_finish_line(
                (x, track.center_y - 2.0),
                (x, track.center_y + 2.0),
                speed=100.0,
            )
        )
        self.assertFalse(
            track.crossed_finish_line(
                (x, track.center_y + 2.0),
                (x, track.center_y - 2.0),
                speed=100.0,
            )
        )
        self.assertFalse(
            track.crossed_finish_line(
                (x, track.center_y - 2.0),
                (x, track.center_y + 2.0),
                speed=-100.0,
            )
        )

    def test_finish_line_does_not_count_crossing_outside_road(self) -> None:
        track = TRACKS[1]

        self.assertFalse(
            track.crossed_finish_line(
                (track.center_x, track.center_y - 2.0),
                (track.center_x, track.center_y + 2.0),
                speed=100.0,
            )
        )

    def test_kart_track_start_and_finish_line_follow_route(self) -> None:
        track = TRACKS[0]
        x, y, heading = starting_position(track)
        tangent = (math.cos(heading), math.sin(heading))
        before = (x - tangent[0] * 4.0, y - tangent[1] * 4.0)
        after = (x + tangent[0] * 4.0, y + tangent[1] * 4.0)

        self.assertTrue(track.contains(x, y))
        self.assertTrue(track.contains_vehicle(x, y, heading))
        self.assertTrue(track.crossed_finish_line(before, after, speed=80.0))
        self.assertFalse(track.crossed_finish_line(after, before, speed=80.0))

    def test_kart_track_rejects_points_far_from_road(self) -> None:
        track = TRACKS[0]
        x, y, heading = starting_position(track)
        outside_x = x - math.sin(heading) * (track.road_width + 20.0)
        outside_y = y + math.cos(heading) * (track.road_width + 20.0)

        self.assertFalse(track.contains(outside_x, outside_y))
        self.assertLessEqual(track.sensor_distance(x, y, heading + math.pi / 2), 100.0)

    def test_kart_track_draws_on_game_surface(self) -> None:
        import pygame

        pygame.init()
        try:
            surface = pygame.Surface((1000, 720))
            TRACKS[0].draw(surface, pygame)
            self.assertNotEqual(surface.get_at((82, round(TRACKS[0].centerline[0][1]))), (0, 0, 0, 255))
        finally:
            pygame.quit()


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


if __name__ == "__main__":
    unittest.main()
