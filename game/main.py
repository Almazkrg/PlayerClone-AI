"""Playable 2D racing environment and human demonstration collector."""

import argparse
import math
from pathlib import Path
import time

import pygame

from game.data_logger import DataLogger
from game.physics import CarPhysics, CarState
from game.sensors import measure_track_sensors
from game.track import TRACKS, Track, starting_position


WIDTH = 1000
HEIGHT = 720
SAMPLE_INTERVAL = 1.0 / 20.0
INK = (238, 243, 244)
MUTED = (167, 182, 189)
PANEL = (16, 25, 34, 220)
ACCENT = (100, 226, 190)


def draw_background(surface: pygame.Surface) -> None:
    surface.fill((229, 185, 113))
    patches = (
        (225, 260, 145, 84),
        (360, 385, 82, 50),
        (670, 215, 106, 49),
        (280, 475, 126, 48),
        (640, 390, 95, 55),
        (500, 530, 118, 54),
    )
    for x, y, width, height in patches:
        pygame.draw.ellipse(surface, (123, 170, 61), (x - 3, y + 3, width + 6, height + 4))
        pygame.draw.ellipse(surface, (151, 196, 69), (x, y, width, height))
        for offset in range(7):
            dot_x = x + 12 + (offset * 31) % max(width - 22, 1)
            dot_y = y + 9 + (offset * 17) % max(height - 18, 1)
            pygame.draw.circle(surface, (175, 211, 88), (dot_x, dot_y), 3 + offset % 3)
    for x, y, radius in (
        (34, 180, 14),
        (936, 340, 20),
        (911, 602, 13),
        (72, 612, 12),
        (950, 92, 9),
    ):
        pygame.draw.ellipse(surface, (190, 145, 84), (x - radius, y - radius // 2, radius * 2, radius))
        pygame.draw.ellipse(surface, (201, 158, 95), (x - radius + 3, y - radius // 2 + 2, radius, radius - 4))
    pygame.draw.rect(surface, (218, 172, 103), (0, 0, WIDTH, HEIGHT), 8)


def create_car(track: Track) -> CarState:
    x, y, heading = starting_position(track)
    return CarState(x, y, heading)


def draw_car(surface: pygame.Surface, state: CarState) -> None:
    car_surface = pygame.Surface((58, 38), pygame.SRCALPHA)
    pygame.draw.ellipse(car_surface, (35, 38, 34, 90), (5, 5, 48, 30))
    pygame.draw.rect(car_surface, (28, 31, 32), (11, 3, 10, 9), border_radius=3)
    pygame.draw.rect(car_surface, (28, 31, 32), (11, 26, 10, 9), border_radius=3)
    pygame.draw.rect(car_surface, (28, 31, 32), (38, 3, 10, 9), border_radius=3)
    pygame.draw.rect(car_surface, (28, 31, 32), (38, 26, 10, 9), border_radius=3)
    for wheel_rect in ((13, 5, 6, 5), (13, 28, 6, 5), (40, 5, 6, 5), (40, 28, 6, 5)):
        pygame.draw.rect(car_surface, (104, 109, 105), wheel_rect, border_radius=2)
    pygame.draw.polygon(
        car_surface,
        (35, 175, 183),
        ((55, 19), (46, 9), (15, 8), (5, 13), (3, 19), (5, 25), (15, 30), (46, 29)),
    )
    pygame.draw.polygon(car_surface, (245, 139, 55), ((54, 19), (44, 13), (39, 19), (44, 25)))
    pygame.draw.polygon(car_surface, (47, 67, 76), ((37, 12), (21, 11), (16, 16), (37, 16)))
    pygame.draw.polygon(car_surface, (47, 67, 76), ((37, 22), (16, 22), (21, 27), (37, 26)))
    pygame.draw.line(car_surface, (238, 226, 190), (27, 11), (27, 27), 2)
    pygame.draw.circle(car_surface, (246, 190, 102), (31, 19), 4)
    pygame.draw.circle(car_surface, (255, 240, 178), (49, 13), 2)
    pygame.draw.circle(car_surface, (255, 240, 178), (49, 25), 2)
    rotated = pygame.transform.rotate(car_surface, -math.degrees(state.heading))
    surface.blit(rotated, rotated.get_rect(center=(round(state.x), round(state.y))))


def draw_panel(
    surface: pygame.Surface,
    rect: pygame.Rect,
    border_color: tuple[int, int, int] = (71, 94, 103),
) -> None:
    panel = pygame.Surface(rect.size, pygame.SRCALPHA)
    pygame.draw.rect(panel, PANEL, panel.get_rect(), border_radius=16)
    pygame.draw.rect(panel, (*border_color, 180), panel.get_rect(), width=1, border_radius=16)
    surface.blit(panel, rect.topleft)


def draw_hud(
    surface: pygame.Surface,
    fonts: dict[str, pygame.font.Font],
    track: Track,
    speed: float,
    lap_count: int,
    lap_time: float,
    best_lap: float | None,
    session_id: str,
    collision: bool,
) -> None:
    draw_panel(surface, pygame.Rect(20, 16, 258, 82))
    surface.blit(fonts["title"].render("PLAYERCLONE", True, INK), (36, 27))
    surface.blit(fonts["small"].render(track.name.upper(), True, ACCENT), (38, 57))
    session_text = f"SESSION {session_id[:8].upper()}"
    surface.blit(fonts["label"].render(session_text, True, MUTED), (38, 77))

    draw_panel(surface, pygame.Rect(646, 16, 334, 82))
    metric_xs = (658, 739, 816, 895)
    labels = ("SPEED", "LAP", "CURRENT", "BEST")
    values = (
        f"{speed:03.0f}",
        f"{lap_count:02d}",
        f"{lap_time:04.1f}s",
        f"{best_lap:04.1f}s" if best_lap is not None else "--.-s",
    )
    for index, (x, label, value) in enumerate(zip(metric_xs, labels, values)):
        surface.blit(fonts["label"].render(label, True, MUTED), (x, 29))
        value_color = ACCENT if index == 1 else INK
        surface.blit(fonts["small"].render(value, True, value_color), (x, 54))
        if index:
            pygame.draw.line(surface, (71, 94, 103), (x - 9, 29), (x - 9, 84), 1)

    draw_panel(surface, pygame.Rect(24, HEIGHT - 62, 952, 40))
    controls = "W / UP  ACCELERATE     S / DOWN  BRAKE / REVERSE     A D / ARROWS  STEER     1 / 2  TRACK     R  RESET     ESC  EXIT"
    surface.blit(fonts["tiny"].render(controls, True, MUTED), (42, HEIGHT - 50))
    if collision:
        status = fonts["tiny"].render("BOUNDARY HIT  •  RESET WITH R", True, (255, 150, 126))
        surface.blit(status, status.get_rect(topright=(956, 148)))


def create_fonts() -> dict[str, pygame.font.Font]:
    return {
        "title": pygame.font.SysFont("dejavusans", 23, bold=True),
        "number": pygame.font.SysFont("dejavusans", 35, bold=True),
        "metric": pygame.font.SysFont("dejavusans", 26, bold=True),
        "label": pygame.font.SysFont("dejavusans", 12, bold=True),
        "small": pygame.font.SysFont("dejavusans", 13, bold=True),
        "tiny": pygame.font.SysFont("dejavusans", 11, bold=True),
    }


def run(player_id: str, data_dir: Path) -> None:
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("PlayerClone AI — Human Data Collection")
    clock = pygame.time.Clock()
    fonts = create_fonts()

    track_index = 0
    track = TRACKS[track_index]
    car = create_car(track)
    physics = CarPhysics()
    logger = DataLogger(player_id=player_id, output_dir=data_dir)
    lap_start = time.monotonic()
    best_lap: float | None = None
    lap_count = 0
    collision = False
    collision_since_sample = False
    acceleration = 0.0
    steering = 0.0
    throttle = 0.0
    previous_action = "neutral"
    next_sample_at = logger.started_at
    running = True

    try:
        while running:
            dt = min(clock.tick(60) / 1000.0, 0.05)
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key in (pygame.K_1, pygame.K_2):
                        track_index = event.key - pygame.K_1
                        track = TRACKS[track_index]
                        car = create_car(track)
                        lap_start = time.monotonic()
                        lap_count = 0
                        best_lap = None
                        collision = False
                        collision_since_sample = False
                        previous_action = "neutral"
                        logger.start_episode()
                    elif event.key == pygame.K_r:
                        car = create_car(track)
                        lap_start = time.monotonic()
                        collision = False
                        collision_since_sample = False
                        previous_action = "neutral"
                        logger.start_episode()

            keys = pygame.key.get_pressed()
            steering = float(keys[pygame.K_RIGHT] or keys[pygame.K_d]) - float(
                keys[pygame.K_LEFT] or keys[pygame.K_a]
            )
            accelerating = keys[pygame.K_UP] or keys[pygame.K_w]
            braking = keys[pygame.K_DOWN] or keys[pygame.K_s]
            throttle = 1.0 if accelerating else (-1.0 if braking else 0.0)

            sample_time = time.monotonic()
            if sample_time >= next_sample_at:
                sensors = measure_track_sensors(track, car.x, car.y, car.heading)
                action = (
                    "accelerate"
                    if throttle > 0
                    else "reverse"
                    if throttle < 0 and car.speed < 0
                    else "brake"
                    if throttle < 0
                    else "neutral"
                )
                logger.log(
                    {
                        "track_id": track.track_id,
                        "timestamp": sample_time - logger.started_at,
                        "position_x": round(car.x, 3),
                        "position_y": round(car.y, 3),
                        "speed": round(car.speed, 3),
                        "acceleration": round(acceleration, 3),
                        "heading_angle": round(car.heading, 5),
                        **sensors,
                        "track_curvature": round(track.curvature_at(car.x, car.y), 7),
                        "previous_action": previous_action,
                        "steering": int(steering),
                        "throttle": int(throttle),
                        "collision": int(collision_since_sample),
                    }
                )
                collision_since_sample = False
                previous_action = action
                next_sample_at += SAMPLE_INTERVAL
                if next_sample_at <= sample_time:
                    next_sample_at = sample_time + SAMPLE_INTERVAL

            speed_before_update = car.speed
            previous_position = (car.x, car.y, car.heading)
            acceleration = physics.update(car, steering, throttle, dt)

            car.x, car.y, car.heading, collision = track.resolve_vehicle_position(
                car.x,
                car.y,
                car.heading,
                previous_position,
            )
            if collision:
                collision_since_sample = True
                car.speed = 0.0
                acceleration = (car.speed - speed_before_update) / dt if dt else 0.0

            crossed_finish = track.crossed_finish_line(
                (previous_position[0], previous_position[1]),
                (car.x, car.y),
                car.speed,
            )
            if crossed_finish:
                lap_time = time.monotonic() - lap_start
                if lap_time > 5.0:
                    lap_count += 1
                    best_lap = lap_time if best_lap is None else min(best_lap, lap_time)
                    lap_start = time.monotonic()

            draw_background(screen)
            track.draw(screen, pygame)
            draw_car(screen, car)
            elapsed = time.monotonic() - lap_start
            draw_hud(
                screen,
                fonts,
                track,
                car.speed,
                lap_count,
                elapsed,
                best_lap,
                logger.session_id,
                collision,
            )
            pygame.display.flip()
    finally:
        logger.close()
        pygame.quit()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--player-id", default="player_1")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/sessions/pre_action"),
        help="Directory for pre_action CSV recordings.",
    )
    args = parser.parse_args()
    run(args.player_id, args.data_dir)


if __name__ == "__main__":
    main()
