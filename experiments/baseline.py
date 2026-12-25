"""First models on all data we have: python -m experiments.baseline

1. Cloning: predict a person's next steering and throttle from the car's state.
   Uses the older human recordings. They were written after the action, so the
   state in one row is paired with the action in the NEXT row.
2. Personal models: does a model of one player predict that player best?
3. Styles: can K-Means and GMM find driving styles? Uses the synthetic sessions,
   where the true style is known, then places the new human sessions among them.

Models are always tested on whole sessions they never saw.
"""

import csv
import json
import math
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, adjusted_rand_score, f1_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

LEGACY = Path("data/sessions")
HUMAN = Path("data/sessions/pre_action")
SYNTHETIC = Path("data/synthetic/pre_action")
REPORT = Path("reports/baseline/results.md")

STATE = ["speed", "sensor_left", "sensor_right", "sensor_front", "track_curvature"]
TARGETS = ["steering", "throttle"]
JUMP = 60.0  # px between rows: the car was put back on the start line.

lines: list[str] = []


def say(text: str = "") -> None:
    print(text)
    lines.append(text)


def read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def legacy_pairs() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """State at row t with the action at row t+1, inside unbroken stretches."""
    states, last_actions, targets, sessions, players = [], [], [], [], []
    for path in sorted(LEGACY.glob("*.csv")):
        rows = read(path)
        if len(rows[0]) != 17:
            continue
        for now, after in zip(rows, rows[1:]):
            jump = math.dist(
                (float(now["position_x"]), float(now["position_y"])),
                (float(after["position_x"]), float(after["position_y"])),
            )
            if now["track_id"] != after["track_id"] or jump > JUMP:
                continue
            states.append([float(now[name]) for name in STATE])
            last_actions.append([int(now["steering"]), int(now["throttle"])])
            targets.append([int(after["steering"]), int(after["throttle"])])
            sessions.append(now["session_id"])
            players.append(now["player_id"].casefold())
    return (
        np.array(states),
        np.array(last_actions),
        np.array(targets),
        np.array(sessions),
        np.array(players),
    )


def models() -> dict[str, object]:
    return {
        "Random Forest": RandomForestClassifier(
            n_estimators=150, min_samples_leaf=5, class_weight="balanced", n_jobs=8, random_state=0
        ),
        "MLP": make_pipeline(
            StandardScaler(),
            MLPClassifier((64, 32), max_iter=300, early_stopping=True, random_state=0),
        ),
    }


def score(truth: np.ndarray, guess: np.ndarray) -> tuple[float, float]:
    return accuracy_score(truth, guess), f1_score(truth, guess, average="macro")


def cloning(states, last, targets, sessions) -> None:
    say("## 1. Predicting the next action (older human recordings)")
    say()
    say(f"{len(states)} state-action pairs from {len(set(sessions))} sessions; 5-fold split by session.")
    say("Accuracy / macro-F1. Macro-F1 counts rare actions (left, brake) as much as common ones.")
    say()
    say("| Model | Inputs | Steering | Throttle |")
    say("|---|---|---|---|")
    folds = list(GroupKFold(5).split(states, groups=sessions))
    rows = {}
    for index, target in enumerate(TARGETS):
        y = targets[:, index]
        common = np.zeros_like(y)
        repeat = np.zeros_like(y)
        guesses = {key: np.zeros_like(y) for key in ("rf", "mlp", "rf+last", "mlp+last")}
        for train, test in folds:
            values, counts = np.unique(y[train], return_counts=True)
            common[test] = values[counts.argmax()]
            repeat[test] = last[test, index]
            for inputs, suffix in ((states, ""), (np.hstack([states, last]), "+last")):
                for name, model in zip(("rf", "mlp"), models().values()):
                    model.fit(inputs[train], y[train])
                    guesses[name + suffix][test] = model.predict(inputs[test])
        rows.setdefault("Most common action", ["none"]).append(score(y, common))
        rows.setdefault("Repeat the last action", ["last action"]).append(score(y, repeat))
        for key, label, inputs in (
            ("rf", "Random Forest", "state"),
            ("mlp", "MLP", "state"),
            ("rf+last", "Random Forest", "state + last action"),
            ("mlp+last", "MLP", "state + last action"),
        ):
            rows.setdefault(f"{label}|{inputs}", [inputs]).append(score(y, guesses[key]))
    for name, (inputs, *results) in rows.items():
        cells = " | ".join(f"{a:.1%} / {f:.2f}" for a, f in results)
        say(f"| {name.split('|')[0]} | {inputs} | {cells} |")
    say()


def personal(states, targets, sessions, players) -> None:
    names = [p for p in sorted(set(players)) if len(set(sessions[players == p])) >= 3]
    say("## 2. Personal models (Random Forest, state only)")
    say()
    if len(names) < 2:
        say("Fewer than two players with 3+ sessions: skipped.")
        return
    say("Rows: whose sessions the model learned. Columns: whose unseen sessions it predicts.")
    say("Accuracy for steering / throttle. A clone should score best on the diagonal.")
    say()
    say("| Trained on \\ tested on | " + " | ".join(names) + " |")
    say("|---|" + "---|" * len(names))
    for owner in names:
        own = players == owner
        cells = {name: [] for name in names}
        for train, test in GroupKFold(3).split(states[own], groups=sessions[own]):
            train_rows = np.flatnonzero(own)[train]
            test_rows = np.flatnonzero(own)[test]
            fitted = [models()["Random Forest"].fit(states[train_rows], targets[train_rows, i]) for i in (0, 1)]
            for name in names:
                rows = test_rows if name == owner else np.flatnonzero(players == name)
                cells[name].append([accuracy_score(targets[rows, i], fitted[i].predict(states[rows])) for i in (0, 1)])
        say(f"| {owner} | " + " | ".join(
            "{:.1%} / {:.1%}".format(*np.mean(cells[name], axis=0)) for name in names
        ) + " |")
    say()
    for name in names:
        mask = players == name
        say(f"- {name}: {len(set(sessions[mask]))} sessions, {mask.sum() * 0.05 / 60:.1f} min")
    say()


def session_profile(rows: list[dict[str, str]]) -> list[float]:
    """How one session was driven, in numbers that do not depend on its length."""
    speed = np.array([float(r["speed"]) for r in rows])
    steering = np.array([int(r["steering"]) for r in rows])
    throttle = np.array([int(r["throttle"]) for r in rows])
    minutes = len(rows) * 0.05 / 60
    return [
        speed.mean(),
        speed.std(),
        (throttle == -1).mean(),
        (throttle == 0).mean(),
        (np.diff(steering) != 0).sum() / minutes,
        np.mean([abs(float(r["distance_from_center"])) for r in rows]),
        np.mean([abs(float(r["heading_error"])) for r in rows]),
        sum(int(r["collision_event"]) for r in rows) / minutes,
    ]


PROFILE = [
    "mean speed", "speed spread", "brake share", "coast share",
    "steering changes/min", "distance from center", "heading error", "wall hits/min",
]


def styles() -> None:
    say("## 3. Finding driving styles (synthetic sessions, true style known)")
    say()
    manifest = json.loads((SYNTHETIC / "manifest.json").read_text(encoding="utf-8"))
    entries = manifest["sessions"]
    profiles = np.array([session_profile(read(SYNTHETIC / e["file"])) for e in entries])
    tracks = np.array([e["track_id"] for e in entries])
    truth = [e["style"] for e in entries]

    # Each track changes speed and hits by itself, so compare sessions within a track.
    centers = {t: (profiles[tracks == t].mean(0), profiles[tracks == t].std(0) + 1e-9) for t in set(tracks)}
    scaled = np.array([(p - centers[t][0]) / centers[t][1] for p, t in zip(profiles, tracks)])
    pca = PCA(2).fit(scaled)
    kmeans = KMeans(4, n_init=20, random_state=0).fit(scaled)
    gmm = GaussianMixture(4, n_init=10, random_state=0).fit(scaled)
    say(f"{len(entries)} sessions, 4 styles, 2 tracks. Adjusted Rand index: 1.00 = styles found perfectly, 0 = chance.")
    say()
    say(f"- K-Means: **{adjusted_rand_score(truth, kmeans.labels_):.2f}**")
    say(f"- GMM: **{adjusted_rand_score(truth, gmm.predict(scaled)):.2f}**")
    say(f"- PCA: two components keep {pca.explained_variance_ratio_.sum():.0%} of the differences between sessions")
    say()
    say("| Style | " + " | ".join(PROFILE) + " |")
    say("|---|" + "---|" * len(PROFILE))
    for style in sorted(set(truth)):
        mean = profiles[[t == style for t in truth]].mean(0)
        say(f"| {style} | " + " | ".join(f"{v:.2f}" if v < 10 else f"{v:.0f}" for v in mean) + " |")
    say()

    humans = [(p, read(p)) for p in sorted(HUMAN.glob("*.csv"))]
    if humans:
        say("New human sessions, placed by K-Means among the synthetic styles (very little data):")
        say()
        named = {}
        for cluster in range(4):
            members = [t for t, c in zip(truth, kmeans.labels_) if c == cluster]
            named[cluster] = max(set(members), key=members.count) if members else "?"
        for path, rows in humans:
            track = rows[0]["track_id"]
            point = (np.array(session_profile(rows)) - centers[track][0]) / centers[track][1]
            say(f"- {rows[0]['player_id']} on {track} ({len(rows) * 0.05 / 60:.1f} min): closest to **{named[kmeans.predict([point])[0]]}**")
        say()


def main() -> None:
    say("# PlayerClone AI: first results")
    say()
    states, last, targets, sessions, players = legacy_pairs()
    cloning(states, last, targets, sessions)
    personal(states, targets, sessions, players)
    styles()
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved to {REPORT}")


if __name__ == "__main__":
    main()
