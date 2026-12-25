"""Generate deterministic, post-action telemetry with the game's headless physics."""
import argparse
import csv
from dataclasses import fields
import math
from pathlib import Path
import random
import uuid

from ml.synthetic.legacy_physics import CarPhysics, CarState
from ml.synthetic.legacy_track import TRACKS, starting_position
from ml.preprocessing.schema import POST, TELEMETRY_FIELDS
from ml.storage import publish_directory, write_json
from ml.synthetic.geometry import IndexedTrack

SEED = 42
HZ = 20
SECONDS = 30


def desired_heading(track, car, lookahead):
    if track.route:
        _, index, _ = track._nearest_centerline(car.x, car.y)
        points = track.centerline
        x, y = points[(index + lookahead) % (len(points) - 1)]
    else:
        angle = math.atan2((car.y - track.center_y) / track.centerline_ry,
                           (car.x - track.center_x) / track.centerline_rx)
        angle += lookahead * 0.014
        x = track.center_x + track.centerline_rx * math.cos(angle)
        y = track.center_y + track.centerline_ry * math.sin(angle)
    return math.atan2(y - car.y, x - car.x)


def session_rows(player, session, track, profile, seed, samples):
    rng = random.Random(seed)
    physics = CarPhysics()
    car = CarState(*starting_position(track))
    previous_action = "neutral"
    reverse_steps = 0
    cruise = 95 + profile * 15 + rng.uniform(-8, 8)
    lookahead = 8 + profile + rng.randrange(4)
    for tick in range(1, samples + 1):
        desired = desired_heading(track, car, lookahead)
        error = math.remainder(desired - car.heading, math.tau) + rng.uniform(-0.06, 0.06)
        steering = int(error > 0.035) - int(error < -0.035)
        target_speed = cruise * (1 - 0.35 * min(abs(error), 1))
        throttle = int(car.speed < target_speed) - int(car.speed > target_speed + 7)
        if reverse_steps:
            reverse_steps -= 1
            throttle = -1
            steering = -steering
        collided = False
        for _ in range(3):
            pose = car.x, car.y, car.heading
            old_speed = car.speed
            acceleration = physics.update(car, steering, throttle, 1 / 60)
            car.x, car.y, car.heading, hit = track.resolve_vehicle_position(
                car.x, car.y, car.heading, pose)
            if hit:
                collided = True
                acceleration = -old_speed * 60
                car.speed = 0
        if collided and throttle >= 0:
            reverse_steps = rng.randint(6, 14)
        sensors = track.sensors(car.x, car.y, car.heading)
        yield (player, session, track.track_id, f"{tick / HZ:.3f}", round(car.x, 3),
               round(car.y, 3), round(car.speed, 3), round(acceleration, 3),
               round(car.heading, 5), sensors["sensor_left"], sensors["sensor_right"],
               sensors["sensor_front"], round(track.curvature_at(car.x, car.y), 7),
               previous_action, steering, throttle, int(collided))
        previous_action = ("accelerate" if throttle > 0 else "reverse" if throttle < 0
                           and car.speed < 0 else "brake" if throttle < 0 else "neutral")


def generate(output, seed=SEED, seconds=SECONDS):
    if seconds < 1:
        raise ValueError("Duration must be positive.")
    records = []
    tracks = [IndexedTrack(**{f.name: getattr(t, f.name) for f in fields(t)}) for t in TRACKS]
    with publish_directory(output) as directory:
        for profile in range(4):
            player = f"synthetic_player_{profile + 1}"
            for track in tracks:
                for repeat in range(3):
                    key = f"playerclone/v1/{seed}/{player}/{track.track_id}/{repeat}"
                    identifier = uuid.uuid5(uuid.NAMESPACE_URL, key)
                    session = str(identifier)
                    session_seed = identifier.int & ((1 << 64) - 1)
                    filename = f"{session}.csv"
                    with (directory / filename).open("w", newline="", encoding="utf-8") as handle:
                        writer = csv.writer(handle)
                        writer.writerow(TELEMETRY_FIELDS)
                        writer.writerows(session_rows(player, session, track, profile, session_seed,
                                                      seconds * HZ))
                    records.append(dict(file=filename, player_id=player, session_id=session,
                                        track_id=track.track_id, replicate=repeat + 1,
                                        session_seed=session_seed, rows=seconds * HZ))
        write_json(directory / "manifest.json",
                   dict(generator_version=1, source="synthetic", is_synthetic=True,
                        telemetry_format=POST, seed=seed, sampling_hz=HZ, physics_hz=60,
                        duration_seconds=seconds, schema=list(TELEMETRY_FIELDS), sessions=records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/synthetic"))
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    generate(args.output, args.seed)
