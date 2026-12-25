"""Draws the world: scenery, road, and cars.

The road image is built once per track at a larger size and scaled down for
smooth edges. The dark asphalt ends exactly where the car hits the wall.
"""

import math
import random

import pygame

from game.physics import CAR_LENGTH, CAR_WIDTH
from game.track import Track


WORLD_SIZE = (1000, 720)
SMOOTHING = 3

SAND = (232, 190, 120)
SAND_DARK = (221, 176, 104)
SHOULDER = (214, 168, 98)
ROCK = (190, 145, 84)
GRASS_EDGE = (124, 170, 58)
GRASS = (153, 197, 68)
GRASS_LIGHT = (178, 214, 92)
ASPHALT = (62, 70, 78)
LINE = (246, 243, 232)
CURB_RED = (222, 66, 60)
CHECKER_DARK = (32, 37, 44)

CURB_WIDTH = 11.0
EDGE_WIDTH = 4.0
CURB_BEND = 1.0 / 260.0  # Bends tighter than this radius get curbs.

CAR_COLORS = (
    (38, 184, 190),
    (240, 96, 72),
    (250, 190, 60),
    (128, 110, 232),
    (84, 178, 92),
    (232, 104, 164),
)


def _scaled(value: float) -> int:
    return round(value * SMOOTHING)


def _points(*points: tuple[float, float]) -> list[tuple[int, int]]:
    return [(_scaled(x), _scaled(y)) for x, y in points]


def _beside(track: Track, index: int, side: float) -> tuple[float, float]:
    """Point `side` pixels right of a center-line point."""
    index %= len(track.centerline) - 1
    x, y = track.centerline[index]
    heading = track.bends[index][0]
    return x - math.sin(heading) * side, y + math.cos(heading) * side


def _road_layer(track: Track, grow: float, color: tuple[int, int, int]) -> pygame.Surface:
    """The road shape, widened by `grow` pixels on both sides."""
    width, height = WORLD_SIZE
    layer = pygame.Surface((width * SMOOTHING, height * SMOOTHING), pygame.SRCALPHA)
    if track.route:
        radius = track.half_width + grow
        for (x, y), (next_x, next_y) in zip(track.centerline, track.centerline[1:]):
            length = math.hypot(next_x - x, next_y - y)
            side_x = -(next_y - y) / length * radius
            side_y = (next_x - x) / length * radius
            pygame.draw.polygon(
                layer,
                color,
                _points(
                    (x + side_x, y + side_y),
                    (next_x + side_x, next_y + side_y),
                    (next_x - side_x, next_y - side_y),
                    (x - side_x, y - side_y),
                ),
            )
            pygame.draw.circle(layer, color, (_scaled(x), _scaled(y)), _scaled(radius))
        return layer

    for rx, ry, fill in (
        (track.outer_rx + grow, track.outer_ry + grow, color),
        (track.inner_rx - grow, track.inner_ry - grow, (0, 0, 0, 0)),
    ):
        pygame.draw.ellipse(
            layer,
            fill,
            (
                _scaled(track.center_x - rx),
                _scaled(track.center_y - ry),
                _scaled(rx * 2.0),
                _scaled(ry * 2.0),
            ),
        )
    return layer


def _draw_scenery(world: pygame.Surface, track: Track) -> None:
    """Grass and rocks, placed the same way every time and never on the road."""
    rng = random.Random(track.track_id)
    width, height = WORLD_SIZE
    for _ in range(9):
        x, y = rng.uniform(0, width), rng.uniform(0, height)
        rx, ry = rng.uniform(90, 200), rng.uniform(40, 90)
        pygame.draw.ellipse(
            world,
            SAND_DARK,
            (_scaled(x - rx), _scaled(y - ry), _scaled(rx * 2), _scaled(ry * 2)),
        )

    placed: list[tuple[float, float, float]] = []
    for _ in range(900):
        x, y = rng.uniform(20, width - 20), rng.uniform(80, height - 50)
        room = abs(track.locate(x, y).offset) - track.half_width - 26.0
        radius = min(room, rng.uniform(16.0, 58.0))
        if radius < 14.0 or track.contains(x, y):
            continue
        if any(math.dist((x, y), (px, py)) < radius + pr + 12 for px, py, pr in placed):
            continue
        placed.append((x, y, radius))
        if radius < 22.0 and rng.random() < 0.6:
            _draw_rock(world, x, y, radius * 0.7)
        else:
            _draw_grass(world, rng, x, y, radius)


def _draw_rock(world: pygame.Surface, x: float, y: float, radius: float) -> None:
    pygame.draw.ellipse(
        world,
        ROCK,
        (_scaled(x - radius), _scaled(y - radius * 0.6), _scaled(radius * 2), _scaled(radius * 1.2)),
    )
    pygame.draw.ellipse(
        world,
        SHOULDER,
        (_scaled(x - radius * 0.7), _scaled(y - radius * 0.5), _scaled(radius), _scaled(radius * 0.6)),
    )


def _draw_grass(
    world: pygame.Surface, rng: random.Random, x: float, y: float, radius: float
) -> None:
    lobes = [(x, y, radius * 0.72)]
    for index in range(5):
        angle = math.tau * index / 5 + rng.uniform(-0.4, 0.4)
        size = radius * rng.uniform(0.34, 0.5)
        lobes.append(
            (
                x + math.cos(angle) * (radius - size),
                y + math.sin(angle) * (radius - size),
                size,
            )
        )
    for color, shift in ((GRASS_EDGE, 3.0), (GRASS, 0.0)):
        for lobe_x, lobe_y, size in lobes:
            pygame.draw.circle(
                world, color, (_scaled(lobe_x), _scaled(lobe_y + shift)), _scaled(size)
            )
    for _ in range(round(radius / 5)):
        angle, distance = rng.uniform(0, math.tau), rng.uniform(0, radius * 0.6)
        spot = rng.uniform(1.8, 3.6)
        pygame.draw.circle(
            world,
            GRASS_LIGHT,
            (_scaled(x + math.cos(angle) * distance), _scaled(y + math.sin(angle) * distance)),
            _scaled(spot),
        )


def _draw_curbs(world: pygame.Surface, track: Track) -> None:
    count = len(track.centerline) - 1
    spread = 6
    for index in range(count):
        bend = max(
            abs(track.bends[(index + near) % count][1])
            for near in range(-spread, spread + 1)
        )
        if bend < CURB_BEND:
            continue
        reach = track.half_width + CURB_WIDTH
        stripe = int(track.arc_lengths[index] / 15.0) % 2
        for side in (-reach, reach):
            pygame.draw.polygon(
                world,
                LINE if stripe else CURB_RED,
                _points(
                    track.centerline[index],
                    _beside(track, index, side),
                    _beside(track, index + 1, side),
                    track.centerline[index + 1],
                ),
            )


def _draw_markings(world: pygame.Surface, track: Track) -> None:
    count = len(track.centerline) - 1
    for index in range(count):
        distance = track.arc_lengths[index]
        if 40.0 < distance < track.lap_length - 40.0 and int(distance / 22.0) % 2 == 0:
            pygame.draw.line(
                world,
                (190, 194, 192),
                *_points(track.centerline[index], track.centerline[index + 1]),
                _scaled(2.0),
            )

    # Checkered finish line, across exactly the drivable width.
    x, y = track.centerline[0]
    heading = track.bends[0][0]
    ahead = (math.cos(heading), math.sin(heading))
    right = (-ahead[1], ahead[0])
    columns = 2 * round(track.half_width / 7.0)
    square = 2.0 * track.half_width / columns
    for column in range(columns):
        for row in range(2):
            side = -track.half_width + column * square
            along = (row - 1) * square
            corners = (
                (side, along),
                (side + square, along),
                (side + square, along + square),
                (side, along + square),
            )
            pygame.draw.polygon(
                world,
                LINE if (column + row) % 2 else CHECKER_DARK,
                _points(
                    *(
                        (x + right[0] * s + ahead[0] * a, y + right[1] * s + ahead[1] * a)
                        for s, a in corners
                    )
                ),
            )

    # Arrows show new players which way to drive.
    for distance in (70.0, 100.0, 130.0):
        index = next(i for i, d in enumerate(track.arc_lengths) if d >= distance)
        x, y = track.centerline[index]
        heading = track.bends[index][0]
        tip = (x + math.cos(heading) * 9.0, y + math.sin(heading) * 9.0)
        wings = [
            (tip[0] + math.cos(heading + turn) * 17.0, tip[1] + math.sin(heading + turn) * 17.0)
            for turn in (math.radians(140), math.radians(-140))
        ]
        pygame.draw.lines(world, LINE, False, _points(wings[0], tip, wings[1]), _scaled(3.5))


def build_world(track: Track) -> pygame.Surface:
    """Render everything that never moves."""
    width, height = WORLD_SIZE
    world = pygame.Surface((width * SMOOTHING, height * SMOOTHING))
    world.fill(SAND)
    _draw_scenery(world, track)
    world.blit(_road_layer(track, CURB_WIDTH + 7.0, SHOULDER), (0, 0))
    _draw_curbs(world, track)
    world.blit(_road_layer(track, EDGE_WIDTH, LINE), (0, 0))
    world.blit(_road_layer(track, 0.0, ASPHALT), (0, 0))
    _draw_markings(world, track)
    return pygame.transform.smoothscale(world, WORLD_SIZE)


def build_car(color: tuple[int, int, int]) -> pygame.Surface:
    """A kart facing right, at twice its real size, as large as its collision box."""
    zoom = 8

    def box(x: float, y: float, w: float, h: float) -> tuple[int, int, int, int]:
        return round(x * zoom), round(y * zoom), round(w * zoom), round(h * zoom)

    def shape(*points: tuple[float, float]) -> list[tuple[int, int]]:
        return [(round(x * zoom), round(y * zoom)) for x, y in points]

    dark = tuple(round(channel * 0.68) for channel in color)
    light = tuple(round(channel + (255 - channel) * 0.45) for channel in color)
    sprite = pygame.Surface(
        (round(CAR_LENGTH * zoom), round(CAR_WIDTH * zoom)), pygame.SRCALPHA
    )
    for x, w in ((6, 11), (31, 9)):
        for y in (0, 20):
            pygame.draw.rect(sprite, (30, 33, 38), box(x, y, w, 6), border_radius=2 * zoom)
            pygame.draw.rect(sprite, (84, 90, 96), box(x + 2, y + 2, w - 4, 2))
    pygame.draw.rect(sprite, (52, 58, 66), box(10, 3, 3, 20))
    pygame.draw.rect(sprite, (52, 58, 66), box(34, 3, 3, 20))
    pygame.draw.rect(sprite, dark, box(0, 3, 5, 20), border_radius=zoom)
    pygame.draw.rect(sprite, dark, box(42, 4, 4, 18), border_radius=zoom)
    pygame.draw.polygon(
        sprite,
        color,
        shape((4, 9), (12, 6), (26, 6), (33, 10), (45, 11), (45, 15), (33, 16), (26, 20), (12, 20), (4, 17)),
    )
    pygame.draw.polygon(sprite, light, shape((29, 12), (44, 12.2), (44, 13.8), (29, 14)))
    pygame.draw.ellipse(sprite, (28, 32, 40), box(14, 8, 14, 10))
    pygame.draw.circle(sprite, LINE, (round(20 * zoom), round(13 * zoom)), round(3.8 * zoom))
    pygame.draw.rect(sprite, (28, 32, 40), box(21, 10.6, 2.2, 4.8), border_radius=zoom)
    return pygame.transform.smoothscale(
        sprite, (round(CAR_LENGTH * 2), round(CAR_WIDTH * 2))
    )


def draw_car(
    surface: pygame.Surface,
    sprite: pygame.Surface,
    x: float,
    y: float,
    heading: float,
    alpha: int = 255,
) -> None:
    rotated = pygame.transform.rotozoom(sprite, -math.degrees(heading), 0.5)
    rotated.set_alpha(alpha)
    shadow = pygame.mask.from_surface(rotated, 90).to_surface(
        setcolor=(20, 24, 30, 80), unsetcolor=(0, 0, 0, 0)
    )
    surface.blit(shadow, shadow.get_rect(center=(round(x) + 3, round(y) + 4)))
    surface.blit(rotated, rotated.get_rect(center=(round(x), round(y))))
