"""Archived v1 geometry for reproducing legacy synthetic sessions."""

from dataclasses import dataclass
from functools import cached_property
import math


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
        if not self.route:
            return ()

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

    def _nearest_centerline(
        self,
        x: float,
        y: float,
    ) -> tuple[float, int, float]:
        points = self.centerline
        closest_distance_squared = math.inf
        closest_segment = 0
        closest_fraction = 0.0
        for index, (start, end) in enumerate(zip(points, points[1:])):
            dx = end[0] - start[0]
            dy = end[1] - start[1]
            length_squared = dx * dx + dy * dy
            if length_squared == 0.0:
                continue
            fraction = max(
                0.0,
                min(1.0, ((x - start[0]) * dx + (y - start[1]) * dy) / length_squared),
            )
            nearest_x = start[0] + fraction * dx
            nearest_y = start[1] + fraction * dy
            distance_squared = (x - nearest_x) ** 2 + (y - nearest_y) ** 2
            if distance_squared < closest_distance_squared:
                closest_distance_squared = distance_squared
                closest_segment = index
                closest_fraction = fraction
        return math.sqrt(closest_distance_squared), closest_segment, closest_fraction

    @property
    def centerline_rx(self) -> float:
        return (self.outer_rx + self.inner_rx) / 2.0

    @property
    def centerline_ry(self) -> float:
        return (self.outer_ry + self.inner_ry) / 2.0

    def contains(self, x: float, y: float) -> bool:
        if self.route:
            distance, _, _ = self._nearest_centerline(x, y)
            return distance <= self.road_width / 2.0
        dx = x - self.center_x
        dy = y - self.center_y
        outer = (dx / self.outer_rx) ** 2 + (dy / self.outer_ry) ** 2
        inner = (dx / self.inner_rx) ** 2 + (dy / self.inner_ry) ** 2
        return outer <= 1.0 and inner >= 1.0

    def contains_vehicle(
        self,
        x: float,
        y: float,
        heading: float,
        length: float = 46.0,
        width: float = 26.0,
    ) -> bool:
        """Check the whole car footprint, not only its center point."""
        if self.route:
            for longitudinal in range(-3, 4):
                local_x = longitudinal * length / 6.0
                for lateral in range(-2, 3):
                    local_y = lateral * width / 4.0
                    sample_x = x + local_x * math.cos(heading) - local_y * math.sin(heading)
                    sample_y = y + local_x * math.sin(heading) + local_y * math.cos(heading)
                    if not self.contains(sample_x, sample_y):
                        return False
            return True
        for longitudinal in range(-3, 4):
            local_x = longitudinal * length / 6.0
            for lateral in range(-2, 3):
                local_y = lateral * width / 4.0
                sample_x = x + local_x * math.cos(heading) - local_y * math.sin(heading)
                sample_y = y + local_x * math.sin(heading) + local_y * math.cos(heading)
                if not self.contains(sample_x, sample_y):
                    return False
        return True

    def resolve_vehicle_position(
        self,
        x: float,
        y: float,
        heading: float,
        previous_position: tuple[float, float, float],
    ) -> tuple[float, float, float, bool]:
        if self.contains_vehicle(x, y, heading):
            return x, y, heading, False
        previous_x, previous_y, previous_heading = previous_position
        return previous_x, previous_y, previous_heading, True

    def sensor_distance(
        self,
        x: float,
        y: float,
        angle: float,
        max_distance: float = 300.0,
        step: float = 2.0,
    ) -> float:
        distance = 0.0
        while distance < max_distance:
            sample_distance = min(distance + step, max_distance)
            sample_x = x + math.cos(angle) * sample_distance
            sample_y = y + math.sin(angle) * sample_distance
            if not self.contains(sample_x, sample_y):
                return sample_distance
            distance = sample_distance
        return max_distance

    def sensors(self, x: float, y: float, heading: float) -> dict[str, float]:
        return {
            "sensor_left": self.sensor_distance(x, y, heading - math.pi / 2.0),
            "sensor_right": self.sensor_distance(x, y, heading + math.pi / 2.0),
            "sensor_front": self.sensor_distance(x, y, heading),
        }

    def curvature_at(self, x: float, y: float) -> float:
        if self.route:
            _, index, _ = self._nearest_centerline(x, y)
            points = self.centerline
            before = points[max(0, index - 1)]
            current = points[index]
            after = points[min(len(points) - 1, index + 2)]
            first = (current[0] - before[0], current[1] - before[1])
            second = (after[0] - current[0], after[1] - current[1])
            first_length = math.hypot(*first)
            second_length = math.hypot(*second)
            if first_length == 0.0 or second_length == 0.0:
                return 0.0
            cross = abs(first[0] * second[1] - first[1] * second[0])
            dot = first[0] * second[0] + first[1] * second[1]
            angle = abs(math.atan2(cross, dot))
            return angle / ((first_length + second_length) / 2.0)

        rx = self.centerline_rx
        ry = self.centerline_ry
        theta = math.atan2((y - self.center_y) / ry, (x - self.center_x) / rx)
        denominator = (
            (rx * rx * math.sin(theta) ** 2 + ry * ry * math.cos(theta) ** 2)
            ** 1.5
        )
        return (rx * ry) / denominator if denominator else 0.0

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
    if track.route:
        start = track.centerline[0]
        next_point = track.centerline[1]
        heading = math.atan2(next_point[1] - start[1], next_point[0] - start[0])
        return start[0], start[1], heading
    return (
        track.center_x + track.centerline_rx,
        track.center_y,
        math.pi / 2.0,
    )
