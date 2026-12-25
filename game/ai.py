"""AI drivers trained on recordings. They see exactly what the recorder saw."""

from pathlib import Path
import pickle

from game.sensors import observe
from game.session import STEPS_PER_SAMPLE, Controls, RaceSession

MODEL_DIR = Path("models")


class NoRecording:
    """Stands in for the data logger, so an AI car records nothing."""

    player_id = "ai"

    def log(self, sample: dict[str, object]) -> None:
        pass

    def start_episode(self) -> str:
        return ""

    def close(self) -> None:
        pass


class AIDriver:
    """Chooses an action 20 times a second, like the recordings it learned from."""

    def __init__(self, model: dict[str, object]) -> None:
        self.model = model
        self.player_id: str = model["player_id"]
        self.features: list[str] = model["features"]
        self._held = Controls()
        self._last = Controls()

    def controls(self, session: RaceSession) -> Controls:
        if session.started and session._attempt_steps % STEPS_PER_SAMPLE:
            return self._held
        state = {
            **observe(session.track, session.car),
            "previous_steering": self._last.steering,
            "previous_throttle": self._last.throttle,
        }
        row = [[state[name] for name in self.features]]
        steering = int(self.model["steering"].predict(row)[0])
        throttle = int(self.model["throttle"].predict(row)[0])
        if not session.started:
            throttle = 1  # Every recording starts with a pedal press.
        self._last = self._held = Controls(steering, throttle)
        return self._held


def load_model(path: Path) -> dict[str, object]:
    with path.open("rb") as file:
        return pickle.load(file)


def available_models(folder: Path = MODEL_DIR) -> list[Path]:
    return sorted(folder.glob("*.pkl"))
