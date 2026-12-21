"""One recorded drive: fixed-step simulation, lap counting, and telemetry.

Nothing here depends on the screen or keyboard, so tests and AI drivers can
run the same code as the game.
"""

from dataclasses import dataclass
import math

from game.data_logger import DataLogger
from game.physics import CarPhysics, CarState
from game.sensors import observe
from game.track import Track, starting_position


STEP = 1.0 / 60.0
STEPS_PER_SAMPLE = 3  # 60 Hz physics, 20 Hz telemetry.
SAMPLE_INTERVAL = STEP * STEPS_PER_SAMPLE
CHECKPOINTS = 8
# A contact counts as a new collision only after this many steps off the wall.
NEW_CONTACT_STEPS = 15


@dataclass(frozen=True)
class Controls:
    steering: int = 0  # -1 left, 0 straight, 1 right
    throttle: int = 0  # -1 brake or reverse, 0 coast, 1 accelerate


class LapTracker:
    """Counts a lap only after the car has driven all the way around.

    Forward progress adds up and backward progress takes away, so crossing
    the finish line repeatedly, or from the wrong side, earns nothing.
    """

    def __init__(self) -> None:
        self.travelled = 0.0
        self.checkpoints_passed = 0
        self._progress = 0.0

    def update(self, progress: float) -> bool:
        """Take the new track position and return True when a lap is completed."""
        change = progress - self._progress
        self.travelled += change - round(change)
        self._progress = progress
        if self.travelled <= -1.0:
            self.travelled += 1.0
        if self.travelled >= 1.0:
            self.travelled -= 1.0
            self.checkpoints_passed = 0
            return True
        self.checkpoints_passed = max(
            self.checkpoints_passed, math.floor(self.travelled * CHECKPOINTS)
        )
        return False


class RaceSession:
    """One player on one track, recorded to one CSV file."""

    def __init__(
        self,
        track: Track,
        logger: DataLogger,
        physics: CarPhysics | None = None,
    ) -> None:
        self.track = track
        self.logger = logger
        self.physics = physics or CarPhysics()
        self.steps = 0
        self.samples = 0
        self.collisions = 0
        self.lap_times: list[float] = []
        self._start_attempt(is_reset=False)

    def _start_attempt(self, is_reset: bool) -> None:
        self.car = CarState(*starting_position(self.track))
        self.laps = LapTracker()
        self.started = False
        self.lap_number = 1
        self.idle_steps = 0
        self.in_contact = False
        self._attempt_steps = 0
        self._lap_steps = 0
        self._steps_since_contact = NEW_CONTACT_STEPS
        self._touched_wall = False
        self._hit_wall = False
        self._is_reset = is_reset
        self._sampled_speed = 0.0
        self._previous = Controls()
        self._previous_action = "neutral"

    @property
    def recorded_seconds(self) -> float:
        return self.samples * SAMPLE_INTERVAL

    @property
    def lap_time(self) -> float:
        return self._lap_steps * STEP

    @property
    def best_lap(self) -> float | None:
        return min(self.lap_times, default=None)

    @property
    def idle_seconds(self) -> float:
        return self.idle_steps * STEP

    def reset(self) -> None:
        """Return to the start line and begin a new episode."""
        if self.started:
            self.logger.start_episode()
            self._start_attempt(is_reset=True)

    def advance(self, controls: Controls) -> bool:
        """Run one 1/60 s step and return True when it completes a lap.

        The clock and the recording wait for the first throttle or brake
        input, so files do not begin with rows of a parked car.
        """
        if not self.started:
            if controls.throttle == 0:
                return False
            self.started = True

        # Record before moving: a row pairs a state with the action chosen in it.
        if self._attempt_steps % STEPS_PER_SAMPLE == 0:
            self._record(controls)

        car = self.car
        previous = (car.x, car.y, car.heading)
        self.physics.update(car, controls.steering, controls.throttle, STEP)
        self.in_contact = self.track.resolve_wall_contact(car, previous, STEP)
        if self.in_contact:
            self._touched_wall = True
            if self._steps_since_contact >= NEW_CONTACT_STEPS:
                self._hit_wall = True
                self.collisions += 1
            self._steps_since_contact = 0
        else:
            self._steps_since_contact += 1

        self.steps += 1
        self._attempt_steps += 1
        self._lap_steps += 1
        parked = car.speed == 0.0 and controls == Controls()
        self.idle_steps = self.idle_steps + 1 if parked else 0

        if not self.laps.update(self.track.locate(car.x, car.y).progress):
            return False
        self.lap_times.append(self.lap_time)
        self.lap_number += 1
        self._lap_steps = 0
        return True

    def _record(self, controls: Controls) -> None:
        car = self.car
        self.logger.log(
            {
                **observe(self.track, car),
                "track_id": self.track.track_id,
                "timestamp": self.steps * STEP,
                "acceleration": round(
                    (car.speed - self._sampled_speed) / SAMPLE_INTERVAL, 3
                ),
                "previous_action": self._previous_action,
                "previous_steering": self._previous.steering,
                "previous_throttle": self._previous.throttle,
                "steering": controls.steering,
                "throttle": controls.throttle,
                "collision": int(self._touched_wall),
                "collision_event": int(self._hit_wall),
                "lap_number": self.lap_number,
                "lap_time": round(self.lap_time, 3),
                "reset_event": int(self._is_reset),
            }
        )
        self.samples += 1
        self._sampled_speed = car.speed
        self._touched_wall = False
        self._hit_wall = False
        self._is_reset = False
        self._previous = controls
        self._previous_action = action_name(controls.throttle, car.speed)


def action_name(throttle: int, speed: float) -> str:
    if throttle > 0:
        return "accelerate"
    if throttle < 0:
        return "brake" if speed > 0.0 else "reverse"
    return "neutral"
