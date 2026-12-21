"""Player profiles, best laps, and how much each player has recorded."""

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import re
import unicodedata

from game.session import SAMPLE_INTERVAL


MAX_NAME_LENGTH = 20


@dataclass
class Player:
    player_id: str
    name: str
    best_laps: dict[str, float] = field(default_factory=dict)


def player_id_from_name(name: str) -> str:
    """Give every spelling of a name one ID: "Almaz" and " almaz " both become "almaz"."""
    text = unicodedata.normalize("NFKC", name).casefold()
    return re.sub(r"\W+", "_", text).strip("_")


class ProfileStore:
    """Profiles kept in a small JSON file."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.players: list[Player] = []
        if path.exists():
            try:
                saved = json.loads(path.read_text(encoding="utf-8"))
                self.players = [Player(**player) for player in saved["players"]]
            except (ValueError, KeyError, TypeError):
                # Keep the unreadable file for inspection and start a new list.
                path.replace(path.with_suffix(".broken.json"))

    def get(self, player_id: str) -> Player | None:
        return next((p for p in self.players if p.player_id == player_id), None)

    def add(self, name: str) -> Player:
        name = " ".join(name.split())
        player_id = player_id_from_name(name)
        if not player_id:
            raise ValueError("Enter a name with at least one letter or number.")
        if len(name) > MAX_NAME_LENGTH:
            raise ValueError(f"Use at most {MAX_NAME_LENGTH} characters.")
        existing = self.get(player_id)
        if existing:
            raise ValueError(f"{existing.name} already exists. Choose that player instead.")
        player = Player(player_id, name)
        self.players.append(player)
        self._save()
        return player

    def record_lap(self, player: Player, track_id: str, seconds: float) -> bool:
        """Save a lap time if it is the player's best, and return whether it was."""
        best = player.best_laps.get(track_id)
        if best is not None and best <= seconds:
            return False
        player.best_laps[track_id] = round(seconds, 3)
        self._save()
        return True

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = {"players": [asdict(player) for player in self.players]}
        unfinished = self.path.with_suffix(".tmp")
        unfinished.write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        unfinished.replace(self.path)


@dataclass
class Recorded:
    sessions: int = 0
    seconds: float = 0.0


def recorded_totals(directory: Path) -> dict[tuple[str, str], Recorded]:
    """Recorded time per (player ID, track ID), read from the CSV files themselves.

    Each file holds one player on one track at a fixed rate, so its first row
    and its number of lines are enough.
    """
    totals: dict[tuple[str, str], Recorded] = {}
    for path in directory.glob("*.csv"):
        with path.open(encoding="utf-8") as file:
            header = file.readline().rstrip("\r\n").split(",")
            first = file.readline().rstrip("\r\n").split(",")
            rows = 1 + sum(1 for _ in file)
        if len(first) != len(header) or not {"player_id", "track_id"} <= set(header):
            continue
        row = dict(zip(header, first))
        total = totals.setdefault((row["player_id"], row["track_id"]), Recorded())
        total.sessions += 1
        total.seconds += rows * SAMPLE_INTERVAL
    return totals
