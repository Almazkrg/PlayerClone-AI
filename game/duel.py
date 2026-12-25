"""Drive against a frozen cloning policy in an independent ghost lane."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import pygame

from game.render import WORLD_SIZE, build_car, build_world, draw_car
from game.session import Controls, SAMPLE_INTERVAL
from game.track import TRACKS
from ml.cloning.policy import Policy, ROOT
from ml.storage import write_json
from ml.tournament.race import Lane


def play(track, policy, name, player, seconds=30):
    screen = pygame.display.set_mode(WORLD_SIZE)
    pygame.display.set_caption("PlayerClone | Human vs AI")
    clock = pygame.time.Clock()
    world = build_world(track)
    sprites = [build_car((64, 214, 255)), build_car((255, 116, 64))]
    font = pygame.font.Font(None, 26)
    human, ai = Lane(track), Lane(track)
    for tick in range(round(seconds/SAMPLE_INTERVAL)):
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                return None
        keys = pygame.key.get_pressed()
        human.advance(Controls(int(keys[pygame.K_RIGHT])-int(keys[pygame.K_LEFT]),
                               int(keys[pygame.K_UP])-int(keys[pygame.K_DOWN])))
        if not ai.session.lap_times:
            ai.advance(ai.decision(policy))
        screen.blit(world,(0,0))
        for lane, sprite in ((ai,sprites[1]), (human,sprites[0])):
            car = lane.session.car
            draw_car(screen,sprite,car.x,car.y,car.heading)
        text = f"Arrows · Blue: you   Orange: AI   |   {seconds-tick*SAMPLE_INTERVAL:.1f}s   |   Laps {len(human.session.lap_times)} – {len(ai.session.lap_times)}"
        screen.blit(font.render(text, True, "white", "#181c24"),(14,12))
        pygame.display.flip()
        clock.tick(20)
        if human.session.lap_times and ai.session.lap_times:
            break
    return dict(model=name, profile=player, human=human.result(), ai=ai.result())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["general_rf","personalized_rf","general_mlp","personalized_mlp"])
    parser.add_argument("--profile", default="synthetic_driver_01")
    parser.add_argument("--track", choices=[t.track_id for t in TRACKS], default=TRACKS[0].track_id)
    args = parser.parse_args()
    name = args.model or json.loads((ROOT/"metrics.json").read_text())["winner"]
    pygame.init()
    try:
        result = play(next(t for t in TRACKS if t.track_id==args.track), Policy.load(name,args.profile),name,args.profile)
        if result:
            folder = Path("data/local/duels")
            folder.mkdir(parents=True,exist_ok=True)
            path = folder / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")+".json")
            write_json(path,result)
            print(json.dumps(result,indent=2))
    finally:
        pygame.quit()
