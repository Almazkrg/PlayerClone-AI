"""Train one AI driver per player on pre_action recordings: python -m experiments.train_drivers

For every player the script reports how well the model predicts actions in
sessions it never saw, then lets it drive the game by itself on both tracks.
Models are saved to models/<player_id>.pkl for the Human vs AI mode.
"""

import argparse
from collections import defaultdict
import csv
from pathlib import Path
import pickle

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GroupKFold

from game.ai import MODEL_DIR, AIDriver, NoRecording
from game.data_logger import TELEMETRY_FORMAT
from game.session import RaceSession
from game.track import TRACKS

SOURCES = [
    Path("data/sessions/pre_action"),
    Path("data/synthetic/pre_action"),
    Path("data/synthetic/pilot_pre_action/sessions"),
]
FEATURES = [
    "speed", "sensor_left", "sensor_right", "sensor_front", "sensor_front_left",
    "sensor_front_right", "track_curvature", "distance_from_center", "heading_error",
    "previous_steering", "previous_throttle",
]
TEST_DRIVE_SECONDS = 60


def classifier() -> RandomForestClassifier:
    # Small enough to answer within a frame when the game asks 20 times a second.
    return RandomForestClassifier(
        n_estimators=40, max_depth=14, min_samples_leaf=4, class_weight="balanced", random_state=0, n_jobs=4
    )


def load(sources: list[Path]) -> dict[str, dict[str, list]]:
    players: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for folder in sources:
        for path in sorted(folder.glob("*.csv")):
            with path.open(newline="", encoding="utf-8") as file:
                for row in csv.DictReader(file):
                    if row.get("telemetry_format") != TELEMETRY_FORMAT:
                        break
                    data = players[row["player_id"]]
                    data["x"].append([float(row[name]) for name in FEATURES])
                    data["y"].append([int(row["steering"]), int(row["throttle"])])
                    data["session"].append(row["session_id"])
    return players


def test_drive(model: dict[str, object]) -> list[tuple[str, int, int]]:
    results = []
    for track in TRACKS:
        session = RaceSession(track, NoRecording())
        driver = AIDriver(model)
        while session.steps < TEST_DRIVE_SECONDS * 60:
            session.advance(driver.controls(session))
        results.append((track.track_id, len(session.lap_times), session.collisions))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, nargs="*", default=SOURCES)
    parser.add_argument("--output", type=Path, default=MODEL_DIR)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    print(f"{'player':<22}{'data':>8}{'sessions':>9}{'steer':>8}{'throttle':>9}   test drive, {TEST_DRIVE_SECONDS} s per track")
    for player, data in sorted(load(args.data).items()):
        x, y, groups = np.array(data["x"]), np.array(data["y"]), np.array(data["session"])
        sessions = len(set(groups))
        accuracy = ["  -  ", "  -  "]
        if sessions >= 3:
            for target in (0, 1):
                guess = np.zeros(len(y), dtype=int)
                for train, test in GroupKFold(min(5, sessions)).split(x, groups=groups):
                    guess[test] = classifier().fit(x[train], y[train, target]).predict(x[test])
                accuracy[target] = f"{accuracy_score(y[:, target], guess):.0%}"
        model = {
            "player_id": player,
            "features": FEATURES,
            "steering": classifier().fit(x, y[:, 0]),
            "throttle": classifier().fit(x, y[:, 1]),
            "rows": len(x),
            "sessions": sessions,
            "unseen_session_accuracy": accuracy,
        }
        for part in ("steering", "throttle"):
            model[part].n_jobs = 1
        drive = test_drive(model)
        model["test_drive"] = drive
        with (args.output / f"{player}.pkl").open("wb") as file:
            pickle.dump(model, file)
        driving = "   ".join(f"{track}: {laps} laps, {hits} hits" for track, laps, hits in drive)
        print(f"{player:<22}{len(x) * 0.05 / 60:6.1f}m{sessions:>9}{accuracy[0]:>8}{accuracy[1]:>9}   {driving}")
    print(f"\nSaved to {args.output}/")


if __name__ == "__main__":
    main()
