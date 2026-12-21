"""Race-track geometry, drawing, and boundary sensing."""

from dataclasses import dataclass
from functools import cached_property
import math
from typing import Any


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

    @cached_property
    def centerline_segment_grid(self) -> dict[tuple[int, int], tuple[int, ...]]:
        if not self.route:
            return {}
        cell_size = 48.0
        padding = self.road_width / 2.0 + 4.0
        grid: dict[tuple[int, int], list[int]] = {}
        for index, (start, end) in enumerate(zip(self.centerline, self.centerline[1:])):
            min_x = math.floor((min(start[0], end[0]) - padding) / cell_size)
            max_x = math.floor((max(start[0], end[0]) + padding) / cell_size)
            min_y = math.floor((min(start[1], end[1]) - padding) / cell_size)
            max_y = math.floor((max(start[1], end[1]) + padding) / cell_size)
            for cell_x in range(min_x, max_x + 1):
                for cell_y in range(min_y, max_y + 1):
                    grid.setdefault((cell_x, cell_y), []).append(index)
        return {cell: tuple(indices) for cell, indices in grid.items()}

    def _nearest_centerline(
        self,
        x: float,
        y: float,
        segment_indices: tuple[int, ...] | None = None,
    ) -> tuple[float, int, float]:
        points = self.centerline
        closest_distance_squared = math.inf
        closest_segment = 0
        closest_fraction = 0.0
        indices = (
            segment_indices
            if segment_indices is not None
            else range(len(points) - 1)
        )
        for index in indices:
            start, end = points[index], points[index + 1]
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
            cell = (math.floor(x / 48.0), math.floor(y / 48.0))
            segment_indices = self.centerline_segment_grid.get(cell)
            if segment_indices is None:
                return False
            distance, _, _ = self._nearest_centerline(x, y, segment_indices)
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

    def crossed_finish_line(
        self,
        previous_position: tuple[float, float],
        current_position: tuple[float, float],
        speed: float,
    ) -> bool:
        """Return whether the car crossed the finish line forward this frame."""
        previous_x, previous_y = previous_position
        current_x, current_y = current_position
        if self.route:
            start = self.centerline[0]
            next_point = self.centerline[1]
            tangent_x = next_point[0] - start[0]
            tangent_y = next_point[1] - start[1]
            tangent_length = math.hypot(tangent_x, tangent_y)
            tangent_x /= tangent_length
            tangent_y /= tangent_length
            previous_progress = (previous_x - start[0]) * tangent_x + (
                previous_y - start[1]
            ) * tangent_y
            current_progress = (current_x - start[0]) * tangent_x + (
                current_y - start[1]
            ) * tangent_y
            if speed <= 0.0 or not previous_progress < 0.0 <= current_progress:
                return False
            fraction = previous_progress / (previous_progress - current_progress)
            crossing_x = previous_x + (current_x - previous_x) * fraction
            crossing_y = previous_y + (current_y - previous_y) * fraction
            lateral = (crossing_x - start[0]) * -tangent_y + (
                crossing_y - start[1]
            ) * tangent_x
            return abs(lateral) <= self.road_width / 2.0 - 8.0

        finish_y = self.center_y
        if speed <= 0.0 or not previous_y < finish_y <= current_y:
            return False

        fraction = (finish_y - previous_y) / (current_y - previous_y)
        crossing_x = previous_x + (current_x - previous_x) * fraction
        road_inner_x = self.center_x + self.inner_rx + 13.0
        road_outer_x = self.center_x + self.outer_rx - 13.0
        return road_inner_x <= crossing_x <= road_outer_x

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

    def draw(self, surface: Any, pygame: Any) -> None:
        if self.route:
            self._draw_route(surface, pygame)
            return

        outer_rect = (
            round(self.center_x - self.outer_rx),
            round(self.center_y - self.outer_ry),
            round(self.outer_rx * 2),
            round(self.outer_ry * 2),
        )
        inner_rect = (
            round(self.center_x - self.inner_rx),
            round(self.center_y - self.inner_ry),
            round(self.inner_rx * 2),
            round(self.inner_ry * 2),
        )
        pygame.draw.ellipse(surface, (57, 67, 79), outer_rect)
        pygame.draw.ellipse(surface, (45, 115, 68), inner_rect)
        pygame.draw.ellipse(surface, (224, 88, 83), outer_rect, 10)
        pygame.draw.ellipse(surface, (236, 231, 210), outer_rect, 5)
        pygame.draw.ellipse(surface, (236, 231, 210), inner_rect, 5)
        pygame.draw.ellipse(surface, (224, 88, 83), inner_rect, 10)
        pygame.draw.ellipse(
            surface,
            (132, 148, 157),
            (
                round(self.center_x - self.centerline_rx),
                round(self.center_y - self.centerline_ry),
                round(self.centerline_rx * 2),
                round(self.centerline_ry * 2),
            ),
            1,
        )
        for index in range(48):
            angle = math.tau * index / 48
            x = self.center_x + self.centerline_rx * math.cos(angle)
            y = self.center_y + self.centerline_ry * math.sin(angle)
            pygame.draw.circle(surface, (173, 181, 178), (round(x), round(y)), 2)

        # A small checkerboard finish marker at the starting point.
        square = 9
        start_x = round(self.center_x + self.inner_rx)
        for column in range(16):
            for row in range(2):
                color = (
                    (245, 245, 235)
                    if (column + row) % 2 == 0
                    else (37, 42, 48)
                )
                pygame.draw.rect(
                    surface,
                    color,
                    (
                        start_x + column * square,
                        round(self.center_y - square + row * square),
                        square,
                        square,
                    ),
                )

    def _draw_route(self, surface: Any, pygame: Any) -> None:
        points = [(round(x), round(y)) for x, y in self.centerline]
        pygame.draw.lines(surface, (246, 239, 216), False, points, round(self.road_width + 18))
        pygame.draw.lines(surface, (225, 77, 70), False, points, round(self.road_width + 12))
        pygame.draw.lines(surface, (247, 242, 222), False, points, round(self.road_width + 5))
        pygame.draw.lines(surface, (54, 65, 69), False, points, round(self.road_width))

        distance_along = 0.0
        for start, end in zip(self.centerline, self.centerline[1:]):
            dx = end[0] - start[0]
            dy = end[1] - start[1]
            length = math.hypot(dx, dy)
            if length == 0.0:
                continue
            if int(distance_along / 44.0) % 2 == 0:
                pygame.draw.line(
                    surface,
                    (215, 221, 211),
                    (round(start[0]), round(start[1])),
                    (round(end[0]), round(end[1])),
                    3,
                )
            distance_along += length

        curb_offset = self.road_width / 2.0 + 4.0
        for index in range(0, len(self.centerline) - 1, 3):
            start = self.centerline[index]
            end_index = min(index + 3, len(self.centerline) - 1)
            end = self.centerline[end_index]
            dx = end[0] - start[0]
            dy = end[1] - start[1]
            length = math.hypot(dx, dy)
            if length == 0.0:
                continue
            normal_x = -dy / length
            normal_y = dx / length
            stripe = (246, 239, 216) if (index // 3) % 2 == 0 else (225, 77, 70)
            for side in (-1.0, 1.0):
                pygame.draw.line(
                    surface,
                    stripe,
                    (
                        round(start[0] + normal_x * curb_offset * side),
                        round(start[1] + normal_y * curb_offset * side),
                    ),
                    (
                        round(end[0] + normal_x * curb_offset * side),
                        round(end[1] + normal_y * curb_offset * side),
                    ),
                    9,
                )

        start = self.centerline[0]
        next_point = self.centerline[1]
        tangent_x = next_point[0] - start[0]
        tangent_y = next_point[1] - start[1]
        tangent_length = math.hypot(tangent_x, tangent_y)
        tangent_x /= tangent_length
        tangent_y /= tangent_length
        half = self.road_width / 2.0 - 3.0
        finish_start = (start[0] - tangent_y * half, start[1] + tangent_x * half)
        finish_end = (start[0] + tangent_y * half, start[1] - tangent_x * half)
        pygame.draw.line(
            surface,
            (247, 242, 222),
            (round(finish_start[0]), round(finish_start[1])),
            (round(finish_end[0]), round(finish_end[1])),
            8,
        )
        pygame.draw.line(
            surface,
            (54, 65, 69),
            (round(finish_start[0]), round(finish_start[1])),
            (round(finish_end[0]), round(finish_end[1])),
            3,
        )
        for offset in range(5):
            fraction = (offset + 0.5) / 5.0
            checker_x = finish_start[0] + (finish_end[0] - finish_start[0]) * fraction
            checker_y = finish_start[1] + (finish_end[1] - finish_start[1]) * fraction
            pygame.draw.circle(
                surface,
                (246, 239, 216) if offset % 2 == 0 else (54, 65, 69),
                (round(checker_x), round(checker_y)),
                4,
            )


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
