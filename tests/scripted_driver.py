"""A simple driver that follows the road, used to exercise whole sessions."""

from bisect import bisect_right
from collections import deque
import math

from game.session import Controls, RaceSession
from game.track import Track, wrap_angle


def point_at(track: Track, progress: float) -> tuple[float, float]:
    distance = progress % 1.0 * track.lap_length
    index = min(bisect_right(track.arc_lengths, distance), len(track.centerline) - 1)
    return track.centerline[index]


class ScriptedDriver:
    """Steers toward a point ahead and slows for bends.

    `reaction_steps` delays every decision, like a person at a keyboard.
    """

    def __init__(self, top_speed: float = 420.0, reaction_steps: int = 0) -> None:
        self.top_speed = top_speed
        self._pending = deque([Controls()] * reaction_steps)

    def controls(self, session: RaceSession) -> Controls:
        track, car = session.track, session.car
        progress = track.locate(car.x, car.y).progress
        reach = 45.0 + 0.22 * max(car.speed, 0.0)
        x, y = point_at(track, progress + reach / track.lap_length)
        error = wrap_angle(math.atan2(y - car.y, x - car.x) - car.heading)
        steering = 0 if abs(error) < 0.07 else (1 if error > 0 else -1)

        config = session.physics.config
        limit = self.top_speed
        for distance in range(0, 240, 12):
            ahead = track.locate(
                *point_at(track, progress + distance / track.lap_length)
            )
            radius = max(1.0 / max(abs(ahead.curvature), 1e-6), 48.0)
            corner = math.sqrt(config.lateral_grip * radius * 0.8)
            limit = min(limit, math.sqrt(corner**2 + 1.6 * config.braking * distance))
        throttle = 1 if car.speed < limit - 8.0 else (-1 if car.speed > limit + 8.0 else 0)

        self._pending.append(Controls(steering, throttle))
        return self._pending.popleft()
