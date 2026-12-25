"""AI rivals in the game, driven by the cloning policies from ``ml.cloning``.

The game does not train anything. Run the ML pipeline (see README) first; its
frozen policies are then offered as rivals in the menu.
"""

from dataclasses import dataclass, field
import json
import math
from pathlib import Path

from game.sensors import observe
from game.session import SAMPLE_INTERVAL, STEP, STEPS_PER_SAMPLE, Controls, RaceSession

STUCK_SECONDS = 3.0
STUCK_PROGRESS = 0.02  # Share of a lap the AI must cover in STUCK_SECONDS.
POLICY_DIR = Path("data/processed/cloning/synthetic/pre_action")
REAL_POLICY_DIR = Path("data/processed/cloning/real/pre_action")
LEADERBOARD = Path("data/processed/tournament/leaderboard.csv")


class NoRecording:
    """Stands in for the data logger, so an AI car records nothing."""

    player_id = "ai"

    def log(self, sample: dict[str, object]) -> None:
        pass

    def start_episode(self) -> str:
        return ""

    def close(self) -> None:
        pass


@dataclass
class Opponent:
    """One frozen policy, personalised with one player's profile or general.

    ``source`` is the data it learned from: "synthetic" drivers or "real" people.
    """

    model: str
    profile: str | None
    bundle: dict | None = field(default=None, repr=False)
    # Set only for "Best AI": the fastest policy on each track in the tournament.
    per_track: dict[str, "Opponent"] | None = None
    source: str = "synthetic"

    @property
    def label(self) -> str:
        if self.per_track is not None:
            return "Best AI"
        name = self.model.replace("personalized_", "").replace("general_", "").upper()
        if self.profile:
            return f"{name} {self.profile}"
        return f"{name} human data" if self.source == "real" else f"{name} general"


class AIDriver:
    """Decides 20 times a second, exactly as ``ml.tournament.race.Lane`` does."""

    def __init__(self, opponent: Opponent) -> None:
        from ml.cloning.policy import Policy

        self.policy = Policy(opponent.bundle, opponent.profile)
        self._held = Controls()
        self._sample_speed = 0.0
        self._window_steps = 0
        self._window_progress = 0.0
        self.respawns = 0

    def controls(self, session: RaceSession) -> Controls:
        car = session.car
        if session.started:
            self._window_steps += 1
            if self._window_steps >= STUCK_SECONDS / STEP:
                progress = len(session.lap_times) + session.laps.travelled
                if progress - self._window_progress < STUCK_PROGRESS:
                    self._respawn(session)
                self._window_steps = 0
                self._window_progress = progress
        if session.started and session._attempt_steps % STEPS_PER_SAMPLE:
            return self._held
        state = observe(session.track, car)
        state.update(
            acceleration=round((car.speed - self._sample_speed) / SAMPLE_INTERVAL, 3),
            previous_steering=self._held.steering,
            previous_throttle=self._held.throttle,
        )
        self._sample_speed = car.speed
        controls = self.policy.act(state)
        if car.speed == 0.0 and controls.throttle != 1:
            # Recordings begin with the first pedal press and no policy has seen a car
            # standing still, at the line or after a respawn. A stopped AI sets off.
            controls = Controls(controls.steering, 1)
        self._held = controls
        return self._held

    def _respawn(self, session: RaceSession) -> None:
        """Put a car that made no headway for STUCK_SECONDS back on the center line.

        Policies never learned to back away from a wall, so without this a race
        could end with the AI parked against one. Its lap progress is kept.
        """
        car = session.car
        place = session.track.locate(car.x, car.y)
        car.x += place.offset * math.sin(place.heading)
        car.y -= place.offset * math.cos(place.heading)
        car.heading = place.heading
        car.speed = 0.0
        self.respawns += 1


def load_opponents(folder: Path = POLICY_DIR, source: str = "synthetic") -> list[Opponent]:
    """Every policy the pipeline selected; personalised ones once per known player."""
    import joblib

    metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    opponents = []
    for name in sorted(metrics["validation"]):
        bundle = joblib.load(folder / f"{name}.joblib")
        profiles = sorted(bundle["profiles"]["players"]) if bundle["personalized"] else [None]
        opponents.extend(Opponent(name, profile, bundle, source=source) for profile in profiles)
    return opponents


def best_per_track(opponents: list[Opponent], leaderboard: Path = LEADERBOARD) -> Opponent | None:
    """The fastest policy on each track that completed its lap in ``ml.tournament``."""
    import csv

    known = {(o.model, o.profile or "general"): o for o in opponents if o.source == "synthetic"}
    best: dict[str, tuple[float, Opponent]] = {}
    with leaderboard.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            opponent = known.get((row["model"], row["profile"]))
            if row["completed"] != "True" or opponent is None:
                continue
            seconds = float(row["seconds"])
            if row["track"] not in best or seconds < best[row["track"]][0]:
                best[row["track"]] = seconds, opponent
    if not best:
        return None
    return Opponent("best", None, per_track={track: o for track, (_, o) in best.items()})
