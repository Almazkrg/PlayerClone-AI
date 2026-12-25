"""Make clearly labelled synthetic sessions: python -m tools.make_synthetic

Scripted drivers with different styles drive the real game code, so the files
have exactly the format of human recordings. They are for testing the ML code
only. Never mix them with human data or present them as human driving.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import random
import uuid

from game.data_logger import TELEMETRY_FIELDS, TELEMETRY_FORMAT, DataLogger
from game.session import SAMPLE_INTERVAL, RaceSession
from game.track import TRACKS
from tools.driver import ScriptedDriver, Style, drive


STYLES = {
    "careful": Style(corner_speed=0.75, top_speed=300.0, reaction_steps=12, late_braking=0.6),
    "aggressive": Style(corner_speed=1.08, reaction_steps=6, late_braking=1.6, slips=0.15),
    "smooth": Style(corner_speed=0.92, reaction_steps=8, lookahead=1.3, steering_slack=0.03),
    "erratic": Style(corner_speed=1.0, reaction_steps=15, steering_slack=0.16, slips=0.6),
}


def session_id(seed: int, *parts: object) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"playerclone/synthetic/{seed}/" + "/".join(map(str, parts))))


def make_session(job: tuple[int, str, str, int, int, float, Path]) -> dict[str, object]:
    seed, player, style_name, track_index, repeat, seconds, folder = job
    track = TRACKS[track_index]
    key = (player, track.track_id, repeat)
    rng = random.Random(session_id(seed, *key))
    base = STYLES[style_name]
    # Every session drives a little differently, as a person would.
    style = replace(
        base,
        corner_speed=base.corner_speed * rng.uniform(0.95, 1.05),
        reaction_steps=max(0, base.reaction_steps + rng.randint(-2, 2)),
    )
    ids = iter(session_id(seed, *key, number) for number in range(10_000))
    logger = DataLogger(player, folder, make_id=lambda: next(ids))
    session = RaceSession(track, logger)
    drive(session, ScriptedDriver(style=style, seed=rng.randrange(2**32)), round(seconds / SAMPLE_INTERVAL))
    logger.close()
    return {
        "file": logger.path.name,
        "player_id": player,
        "style": style_name,
        "session_id": logger.session_id,
        "track_id": track.track_id,
        "replicate": repeat + 1,
        "rows": session.samples,
        "laps": len(session.lap_times),
        "wall_hits": session.collisions,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=Path("data/synthetic/pre_action"))
    parser.add_argument("--sessions", type=int, default=5, help="Per player and track.")
    parser.add_argument("--seconds", type=float, default=180.0, help="Length of each session.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.output.exists() and any(args.output.iterdir()):
        parser.error(f"{args.output} is not empty; choose a new folder.")
    args.output.mkdir(parents=True, exist_ok=True)
    jobs = [
        (args.seed, f"synthetic_player_{number}", style, track, repeat, args.seconds, args.output)
        for number, style in enumerate(STYLES, start=1)
        for track in range(len(TRACKS))
        for repeat in range(args.sessions)
    ]
    workers = max(1, min(8, (os.cpu_count() or 2) - 1))
    with ProcessPoolExecutor(workers) as pool:
        records = list(pool.map(make_session, jobs))

    manifest = {
        "source": "synthetic",
        "is_synthetic": True,
        "telemetry_format": TELEMETRY_FORMAT,
        "seed": args.seed,
        "sampling_hz": round(1 / SAMPLE_INTERVAL),
        "physics_hz": 60,
        "duration_seconds": args.seconds,
        "schema": list(TELEMETRY_FIELDS),
        "styles": {name: asdict(style) for name, style in STYLES.items()},
        "sessions": records,
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    for name in STYLES:
        own = [r for r in records if r["style"] == name]
        print(
            f"{own[0]['player_id']:<20} {name:<11} {len(own)} sessions"
            f" {sum(r['laps'] for r in own):4d} laps {sum(r['wall_hits'] for r in own):4d} wall hits"
        )
    print(f"Wrote {len(records)} synthetic sessions to {args.output}")


if __name__ == "__main__":
    main()
