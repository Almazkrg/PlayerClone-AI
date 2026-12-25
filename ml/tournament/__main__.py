"""One lap per track, with a fixed simulation-time deadline and independent ghost lanes."""
import argparse
import json
from pathlib import Path

import pandas as pd
from game.session import SAMPLE_INTERVAL
from game.track import TRACKS
from ml.cloning.policy import Policy, ROOT
from ml.storage import publish_directory
from ml.tournament.race import Lane

OUTPUT = Path("data/processed/tournament")


def run(seconds, output, policies=ROOT):
    if seconds < 1:
        raise ValueError("Expected a positive timeout")
    rows = []
    configs = json.loads((policies/"metrics.json").read_text())["validation"]
    for name in sorted(configs):
        profiles = Policy.load(name, directory=policies).bundle["profiles"]
        for player in (sorted(profiles["players"]) if name.startswith("personalized") else [None]):
            policy = Policy.load(name, player, policies)
            for track in TRACKS:
                lane = Lane(track)
                for _ in range(round(seconds/SAMPLE_INTERVAL)):
                    lane.advance(lane.decision(policy))
                    if lane.session.lap_times:
                        break
                rows.append(dict(model=name, profile=player or "general", **lane.result()))
    board = pd.DataFrame(rows).sort_values(["track","completed","seconds","progress","collisions"],
                                          ascending=[True,False,True,False,True])
    with publish_directory(output) as dest:
        board.to_csv(dest/"leaderboard.csv", index=False)
    return board


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=int, default=30)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--policies", type=Path, default=ROOT)
    args = parser.parse_args()
    print(run(args.seconds, args.output, args.policies).to_string(index=False))
