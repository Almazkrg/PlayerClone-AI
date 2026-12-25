"""AI rivals in the game, driven by the cloning policies from ``ml.cloning``.

The game does not train anything. Run the ML pipeline (see README) first; its
frozen policies are then offered as rivals in the menu.
"""

from dataclasses import dataclass, field
import json
from pathlib import Path

from game.sensors import observe
from game.session import SAMPLE_INTERVAL, STEPS_PER_SAMPLE, Controls, RaceSession

POLICY_DIR = Path("data/processed/cloning/synthetic/pre_action")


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
    """One frozen policy, personalised with one player's profile or general."""

    model: str
    profile: str | None
    bundle: dict = field(repr=False)

    @property
    def label(self) -> str:
        name = self.model.replace("personalized_", "").replace("general_", "").upper()
        return f"{name} {self.profile}" if self.profile else f"{name} general"


class AIDriver:
    """Decides 20 times a second, exactly as ``ml.tournament.race.Lane`` does."""

    def __init__(self, opponent: Opponent) -> None:
        from ml.cloning.policy import Policy

        self.policy = Policy(opponent.bundle, opponent.profile)
        self._held = Controls()
        self._sample_speed = 0.0

    def controls(self, session: RaceSession) -> Controls:
        if session.started and session._attempt_steps % STEPS_PER_SAMPLE:
            return self._held
        car = session.car
        state = observe(session.track, car)
        state.update(
            acceleration=round((car.speed - self._sample_speed) / SAMPLE_INTERVAL, 3),
            previous_steering=self._held.steering,
            previous_throttle=self._held.throttle,
        )
        self._sample_speed = car.speed
        self._held = self.policy.act(state)
        return self._held


def load_opponents(folder: Path = POLICY_DIR) -> list[Opponent]:
    """Every policy the pipeline selected; personalised ones once per known player."""
    import joblib

    metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    opponents = []
    for name in sorted(metrics["validation"]):
        bundle = joblib.load(folder / f"{name}.joblib")
        profiles = sorted(bundle["profiles"]["players"]) if bundle["personalized"] else [None]
        opponents.extend(Opponent(name, profile, bundle) for profile in profiles)
    return opponents
