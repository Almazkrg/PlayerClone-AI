"""Start the game: python -m game.main"""

import argparse
from pathlib import Path

import pygame

from game.app import App
from game.profiles import ProfileStore, player_id_from_name


def main() -> None:
    parser = argparse.ArgumentParser(description="Drive and record PlayerClone AI sessions.")
    parser.add_argument("--player-id", help="Select this player, creating it if needed.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/sessions/pre_action"),
        help="Folder for the recorded CSV files.",
    )
    parser.add_argument(
        "--profiles",
        type=Path,
        default=Path("data/profiles.json"),
        help="File with the player profiles.",
    )
    args = parser.parse_args()

    profiles = ProfileStore(args.profiles)
    player = None
    if args.player_id:
        player = profiles.get(player_id_from_name(args.player_id))
        if player is None:
            try:
                player = profiles.add(args.player_id)
            except ValueError as error:
                parser.error(str(error))

    pygame.init()
    try:
        App(args.data_dir, profiles, player).run()
    finally:
        pygame.quit()


if __name__ == "__main__":
    main()
