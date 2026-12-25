"""Simple top-down vehicle physics."""

from dataclasses import dataclass
import math


CAR_LENGTH = 46.0
CAR_WIDTH = 26.0


@dataclass(frozen=True)
class PhysicsConfig:
    acceleration: float = 230.0
    reverse_acceleration: float = 150.0
    braking: float = 420.0
    drag: float = 65.0
    max_speed: float = 420.0
    max_reverse_speed: float = 120.0
    min_turn_radius: float = 55.0
    lateral_grip: float = 650.0


@dataclass
class CarState:
    x: float
    y: float
    heading: float
    speed: float = 0.0


class CarPhysics:
    def __init__(self, config: PhysicsConfig | None = None) -> None:
        self.config = config or PhysicsConfig()

    def turn_rate(self, speed: float) -> float:
        """Return the full-lock turn rate in rad/s; negative in reverse.

        Slow cars turn in a tight circle. Above about 190 px/s the tires run
        out of grip and the circle widens, so corners reward braking.
        """
        if speed == 0.0:
            return 0.0
        rate = min(
            abs(speed) / self.config.min_turn_radius,
            self.config.lateral_grip / abs(speed),
        )
        return math.copysign(rate, speed)

    def update(
        self,
        state: CarState,
        steering: float,
        throttle: float,
        dt: float,
    ) -> float:
        """Advance the car and return longitudinal acceleration in px/s²."""
        steering = max(-1.0, min(1.0, steering))
        throttle = max(-1.0, min(1.0, throttle))
        previous_speed = state.speed

        if throttle > 0.0:
            state.speed = min(
                self.config.max_speed,
                state.speed + self.config.acceleration * throttle * dt,
            )
        elif throttle < 0.0:
            if state.speed > 0.0:
                state.speed = max(
                    0.0,
                    state.speed - self.config.braking * -throttle * dt,
                )
            else:
                state.speed = max(
                    -self.config.max_reverse_speed,
                    state.speed
                    - self.config.reverse_acceleration * -throttle * dt,
                )
        else:
            if state.speed > 0.0:
                state.speed = max(0.0, state.speed - self.config.drag * dt)
            elif state.speed < 0.0:
                state.speed = min(0.0, state.speed + self.config.drag * dt)

        if state.speed != 0.0:
            state.heading = (
                state.heading + steering * self.turn_rate(state.speed) * dt
            ) % math.tau

        state.x += math.cos(state.heading) * state.speed * dt
        state.y += math.sin(state.heading) * state.speed * dt
        return (state.speed - previous_speed) / dt if dt > 0 else 0.0
