"""Vehicle sensor helpers."""

from game.track import Track


def measure_track_sensors(
    track: Track,
    x: float,
    y: float,
    heading: float,
) -> dict[str, float]:
    return track.sensors(x, y, heading)
