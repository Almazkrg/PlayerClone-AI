"""What a driver knows about the car and the road at one moment."""

from game.physics import CarState
from game.track import Track, wrap_angle


def observe(track: Track, car: CarState) -> dict[str, float]:
    """Return the current state only, never anything about the chosen action.

    The recorder and any future AI driver must both use this function, so a
    model sees the same features when it races as when it was trained.
    """
    road = track.locate(car.x, car.y)
    sensors = track.sensors(car.x, car.y, car.heading)
    return {
        "position_x": round(car.x, 3),
        "position_y": round(car.y, 3),
        "speed": round(car.speed, 3),
        "heading_angle": round(car.heading, 5),
        **{name: round(distance, 1) for name, distance in sensors.items()},
        "track_curvature": round(road.curvature, 6),
        "track_progress": round(road.progress, 6),
        "distance_from_center": round(road.offset, 2),
        "heading_error": round(wrap_angle(car.heading - road.heading), 5),
    }
