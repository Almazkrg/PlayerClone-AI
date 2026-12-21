"""Race-track geometry: road shape, position along the lap, and distance sensors.

Both tracks run clockwise on screen. Every signed value uses the same
convention as the steering command: positive means right, negative means left.
"""

from dataclasses import dataclass
from functools import cached_property
import math

from game.physics import CAR_LENGTH, CAR_WIDTH, CarState


GRID_CELL = 48.0
OVAL_POINTS = 360

# Wall contact, per physics step at 60 Hz.
WALL_SPEED_KEPT = 0.96
WALL_TURN = 0.05  # Radians the nose is turned back along the wall.
WALL_PUSH = 1.0  # Pixels the car is moved back toward the center line.

# Points around the edge of the car, as (forward, right) offsets from its center.
CAR_OUTLINE = tuple(
    (CAR_LENGTH * forward / 6.0, CAR_WIDTH * side / 4.0)
    for forward in range(-3, 4)
    for side in range(-2, 3)
    if abs(forward) == 3 or abs(side) == 2
)

SENSOR_ANGLES = {
    "sensor_left": -math.pi / 2.0,
    "sensor_right": math.pi / 2.0,
    "sensor_front": 0.0,
    "sensor_front_left": -math.pi / 4.0,
    "sensor_front_right": math.pi / 4.0,
}


def wrap_angle(angle: float) -> float:
    """Return the same angle in the range -pi to pi."""
    return math.remainder(angle, math.tau)


@dataclass(frozen=True)
class TrackPosition:
    """A point described relative to the center line of the road."""

    progress: float  # Share of the lap driven, from 0 up to (not including) 1.
    offset: float  # Pixels from the center line.
    heading: float  # Direction of travel at this point, in radians.
    curvature: float  # Bend of the center line in 1/px; 0 is straight.


@dataclass(frozen=True)
class Track:
    track_id: str
    name: str
    center_x: float
    center_y: float
    outer_rx: float
    outer_ry: float
    inner_rx: float
    inner_ry: float
    route: tuple[tuple[float, float], ...] = ()
    road_width: float = 92.0

    @cached_property
    def centerline(self) -> tuple[tuple[float, float], ...]:
        """Closed line along the middle of the road, starting at the finish line."""
        if not self.route:
            rx = (self.outer_rx + self.inner_rx) / 2.0
            ry = (self.outer_ry + self.inner_ry) / 2.0
            ellipse = [
                (
                    self.center_x + rx * math.cos(math.tau * index / OVAL_POINTS),
                    self.center_y + ry * math.sin(math.tau * index / OVAL_POINTS),
                )
                for index in range(OVAL_POINTS)
            ]
            return (*ellipse, ellipse[0])

        points = tuple(
            (x, self.center_y + (y - self.center_y) * 0.82)
            for x, y in self.route
        )
        samples: list[tuple[float, float]] = []
        point_count = len(points)
        for index in range(point_count):
            p0 = points[(index - 1) % point_count]
            p1 = points[index]
            p2 = points[(index + 1) % point_count]
            p3 = points[(index + 2) % point_count]
            for step in range(12):
                t = step / 12.0
                t2 = t * t
                t3 = t2 * t
                x = 0.5 * (
                    2 * p1[0]
                    + (-p0[0] + p2[0]) * t
                    + (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2
                    + (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3
                )
                y = 0.5 * (
                    2 * p1[1]
                    + (-p0[1] + p2[1]) * t
                    + (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2
                    + (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3
                )
                samples.append((x, y))
        samples.append(samples[0])
        return tuple(samples)

    @cached_property
    def half_width(self) -> float:
        """Largest distance from the center line to the edge of the road."""
        if self.route:
            return self.road_width / 2.0
        return max(self.outer_rx - self.inner_rx, self.outer_ry - self.inner_ry) / 2.0

    @cached_property
    def _segments(self) -> tuple[tuple[float, float, float, float, float], ...]:
        """Center-line segments as (x, y, dx, dy, length squared)."""
        return tuple(
            (
                start[0],
                start[1],
                end[0] - start[0],
                end[1] - start[1],
                (end[0] - start[0]) ** 2 + (end[1] - start[1]) ** 2,
            )
            for start, end in zip(self.centerline, self.centerline[1:])
        )

    @cached_property
    def arc_lengths(self) -> tuple[float, ...]:
        """Distance along the lap at the start of every segment, then the total."""
        lengths = [0.0]
        for *_, length_squared in self._segments:
            lengths.append(lengths[-1] + math.sqrt(length_squared))
        return tuple(lengths)

    @property
    def lap_length(self) -> float:
        return self.arc_lengths[-1]

    @cached_property
    def bends(self) -> tuple[tuple[float, float], ...]:
        """Direction of travel and signed curvature at every center-line point."""
        points = self.centerline[:-1]
        count = len(points)
        bends = []
        for index, (x, y) in enumerate(points):
            behind = points[(index - 2) % count]
            ahead = points[(index + 2) % count]
            arriving = (x - behind[0], y - behind[1])
            leaving = (ahead[0] - x, ahead[1] - y)
            turn = math.atan2(
                arriving[0] * leaving[1] - arriving[1] * leaving[0],
                arriving[0] * leaving[0] + arriving[1] * leaving[1],
            )
            length = (math.hypot(*arriving) + math.hypot(*leaving)) / 2.0
            heading = math.atan2(ahead[1] - behind[1], ahead[0] - behind[0])
            bends.append((heading, turn / length))
        return tuple(bends)

    @cached_property
    def _segment_grid(self) -> dict[tuple[int, int], tuple[int, ...]]:
        """Segments that can be the nearest one for a road point in each grid cell."""
        padding = self.half_width + 4.0
        grid: dict[tuple[int, int], list[int]] = {}
        for index, (x, y, dx, dy, _) in enumerate(self._segments):
            min_x = math.floor((min(x, x + dx) - padding) / GRID_CELL)
            max_x = math.floor((max(x, x + dx) + padding) / GRID_CELL)
            min_y = math.floor((min(y, y + dy) - padding) / GRID_CELL)
            max_y = math.floor((max(y, y + dy) + padding) / GRID_CELL)
            for cell_x in range(min_x, max_x + 1):
                for cell_y in range(min_y, max_y + 1):
                    grid.setdefault((cell_x, cell_y), []).append(index)
        return {cell: tuple(indices) for cell, indices in grid.items()}

    def locate(self, x: float, y: float) -> TrackPosition:
        """Project a point onto the center line."""
        segments = self._segments
        cell = (math.floor(x / GRID_CELL), math.floor(y / GRID_CELL))
        nearest_squared = math.inf
        nearest = 0
        fraction = 0.0
        for index in self._segment_grid.get(cell, range(len(segments))):
            start_x, start_y, dx, dy, length_squared = segments[index]
            along = ((x - start_x) * dx + (y - start_y) * dy) / length_squared
            along = 0.0 if along < 0.0 else 1.0 if along > 1.0 else along
            distance_squared = (x - start_x - along * dx) ** 2 + (
                y - start_y - along * dy
            ) ** 2
            if distance_squared < nearest_squared:
                nearest_squared = distance_squared
                nearest = index
                fraction = along

        start_x, start_y, dx, dy, length_squared = segments[nearest]
        side = dx * (y - start_y) - dy * (x - start_x)
        heading, curvature = self.bends[nearest]
        next_heading, next_curvature = self.bends[(nearest + 1) % len(segments)]
        distance = self.arc_lengths[nearest] + fraction * math.sqrt(length_squared)
        return TrackPosition(
            progress=distance / self.lap_length % 1.0,
            offset=math.copysign(math.sqrt(nearest_squared), side),
            heading=wrap_angle(heading + fraction * wrap_angle(next_heading - heading)),
            curvature=curvature + fraction * (next_curvature - curvature),
        )

    def contains(self, x: float, y: float) -> bool:
        if self.route:
            cell = (math.floor(x / GRID_CELL), math.floor(y / GRID_CELL))
            limit = self.half_width**2
            for index in self._segment_grid.get(cell, ()):
                start_x, start_y, dx, dy, length_squared = self._segments[index]
                along = ((x - start_x) * dx + (y - start_y) * dy) / length_squared
                along = 0.0 if along < 0.0 else 1.0 if along > 1.0 else along
                if (x - start_x - along * dx) ** 2 + (
                    y - start_y - along * dy
                ) ** 2 <= limit:
                    return True
            return False
        dx = x - self.center_x
        dy = y - self.center_y
        outer = (dx / self.outer_rx) ** 2 + (dy / self.outer_ry) ** 2
        inner = (dx / self.inner_rx) ** 2 + (dy / self.inner_ry) ** 2
        return outer <= 1.0 and inner >= 1.0

    def contains_vehicle(self, x: float, y: float, heading: float) -> bool:
        """Check the whole car footprint, not only its center point."""
        cos = math.cos(heading)
        sin = math.sin(heading)
        return all(
            self.contains(
                x + forward * cos - side * sin,
                y + forward * sin + side * cos,
            )
            for forward, side in CAR_OUTLINE
        )

    def resolve_wall_contact(
        self,
        car: CarState,
        previous: tuple[float, float, float],
        dt: float,
    ) -> bool:
        """Keep the car on the road and return whether it touched a wall.

        A glancing hit slides along the wall and costs some speed. A head-on
        hit loses nearly all of it. The car never gets stuck facing a wall.
        """
        if self.contains_vehicle(car.x, car.y, car.heading):
            return False

        x, y, heading = previous
        road = self.locate(x, y)
        along = road.heading
        if math.cos(car.heading - along) < 0.0:
            along += math.pi
        angle = wrap_angle(car.heading - along)
        speed = car.speed * math.cos(angle) * WALL_SPEED_KEPT
        turned = car.heading - max(-WALL_TURN, min(WALL_TURN, angle))
        push = -math.copysign(WALL_PUSH, road.offset)
        slide_x = x + math.cos(along) * speed * dt - math.sin(road.heading) * push
        slide_y = y + math.sin(along) * speed * dt + math.cos(road.heading) * push
        if self.contains_vehicle(slide_x, slide_y, turned):
            car.x, car.y, car.heading = slide_x, slide_y, turned % math.tau
            car.speed = speed
        else:
            car.x, car.y, car.heading = x, y, heading
            car.speed = 0.0
        return True

    def sensor_distance(
        self,
        x: float,
        y: float,
        angle: float,
        max_distance: float = 300.0,
        step: float = 4.0,
    ) -> float:
        """Distance from a point to the edge of the road, to about 0.1 px."""
        cos = math.cos(angle)
        sin = math.sin(angle)
        inside = 0.0
        while inside < max_distance:
            outside = min(inside + step, max_distance)
            if not self.contains(x + cos * outside, y + sin * outside):
                for _ in range(5):
                    middle = (inside + outside) / 2.0
                    if self.contains(x + cos * middle, y + sin * middle):
                        inside = middle
                    else:
                        outside = middle
                return outside
            inside = outside
        return max_distance

    def sensors(self, x: float, y: float, heading: float) -> dict[str, float]:
        return {
            name: self.sensor_distance(x, y, heading + angle)
            for name, angle in SENSOR_ANGLES.items()
        }


TRACKS = (
    Track(
        "kart_01",
        "Sandy Serpentine",
        500.0,
        360.0,
        470.0,
        330.0,
        300.0,
        180.0,
        route=(
            (82.0, 390.0),
            (76.0, 315.0),
            (94.0, 246.0),
            (132.0, 180.0),
            (193.0, 132.0),
            (270.0, 112.0),
            (337.0, 127.0),
            (397.0, 161.0),
            (457.0, 171.0),
            (523.0, 148.0),
            (592.0, 111.0),
            (677.0, 91.0),
            (762.0, 107.0),
            (824.0, 147.0),
            (846.0, 199.0),
            (828.0, 241.0),
            (784.0, 269.0),
            (715.0, 283.0),
            (641.0, 292.0),
            (574.0, 315.0),
            (535.0, 356.0),
            (533.0, 404.0),
            (560.0, 447.0),
            (617.0, 474.0),
            (689.0, 489.0),
            (749.0, 519.0),
            (775.0, 562.0),
            (760.0, 604.0),
            (714.0, 636.0),
            (646.0, 652.0),
            (567.0, 648.0),
            (488.0, 628.0),
            (412.0, 597.0),
            (341.0, 560.0),
            (272.0, 523.0),
            (207.0, 486.0),
            (151.0, 449.0),
            (110.0, 418.0),
        ),
    ),
    Track("oval_02", "Wide Circuit", 500.0, 360.0, 375.0, 285.0, 190.0, 105.0),
)


def starting_position(track: Track) -> tuple[float, float, float]:
    x, y = track.centerline[0]
    return x, y, track.locate(x, y).heading
