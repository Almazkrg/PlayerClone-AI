"""Scripted drivers for tests and synthetic data. They are programs, not people."""

from bisect import bisect_right
from collections import deque
from dataclasses import dataclass
import math
import random

from game.session import Controls, RaceSession
from game.track import Track, wrap_angle


@dataclass(frozen=True)
class Style:
    """How a scripted driver behaves. 1.0 means the default."""

    top_speed: float = 420.0
    corner_speed: float = 1.0  # Share of the fastest safe cornering speed.
    reaction_steps: int = 0  # Delay before an input takes effect, at 60 Hz.
    lookahead: float = 1.0  # How far ahead the driver aims.
    steering_slack: float = 0.07  # Heading error, in radians, that is ignored.
    late_braking: float = 1.0  # Above 1, brakes later and harder.
    slips: float = 0.0  # Chance per second of a wrong steering input.


def point_at(track: Track, progress: float) -> tuple[float, float]:
    distance = progress % 1.0 * track.lap_length
    index = min(bisect_right(track.arc_lengths, distance), len(track.centerline) - 1)
    return track.centerline[index]


class ScriptedDriver:
    """Steers toward a point ahead and slows for bends."""

    def __init__(
        self,
        top_speed: float = 420.0,
        reaction_steps: int = 0,
        style: Style | None = None,
        seed: int = 0,
    ) -> None:
        self.style = style or Style(top_speed=top_speed, reaction_steps=reaction_steps)
        self.random = random.Random(seed)
        self._pending = deque([Controls()] * self.style.reaction_steps)
        self._slip_steps = 0
        self._slip = 0

    def controls(self, session: RaceSession) -> Controls:
        style = self.style
        track, car = session.track, session.car
        progress = track.locate(car.x, car.y).progress
        reach = (45.0 + 0.22 * max(car.speed, 0.0)) * style.lookahead
        x, y = point_at(track, progress + reach / track.lap_length)
        error = wrap_angle(math.atan2(y - car.y, x - car.x) - car.heading)
        steering = 0 if abs(error) < style.steering_slack else (1 if error > 0 else -1)

        if self._slip_steps:
            self._slip_steps -= 1
            steering = self._slip
        elif self.random.random() < style.slips / 60.0:
            self._slip_steps = self.random.randint(6, 18)
            self._slip = self.random.choice((-1, 1))

        config = session.physics.config
        limit = style.top_speed
        for distance in range(0, 240, 12):
            ahead = track.locate(*point_at(track, progress + distance / track.lap_length))
            radius = max(1.0 / max(abs(ahead.curvature), 1e-6), 48.0)
            corner = math.sqrt(config.lateral_grip * radius * 0.8) * style.corner_speed
            braking = 1.6 * config.braking * distance * style.late_braking
            limit = min(limit, math.sqrt(corner**2 + braking))
        throttle = 1 if car.speed < limit - 8.0 else (-1 if car.speed > limit + 8.0 else 0)

        self._pending.append(Controls(steering, throttle))
        return self._pending.popleft()


def drive(session: RaceSession, driver: ScriptedDriver, samples: int) -> None:
    """Drive until `samples` rows are recorded, returning to the start after a spin."""
    while session.samples < samples:
        session.advance(driver.controls(session))
        car = session.car
        road = session.track.locate(car.x, car.y)
        spun = abs(wrap_angle(car.heading - road.heading)) > 2.0
        if session.started and spun and abs(car.speed) < 5.0:
            session.reset()
