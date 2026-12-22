from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pygame

from game.config import load_config
from game.environment import Environment, GameState
from game.physics import Action
from visualization.renderer import Renderer

OUTPUT = ROOT / "docs" / "screenshots"


def place_player(env: Environment, form: str, x: float) -> None:
    env.player.set_form(form)
    env.player.x = x
    env.player.y = env.level.ground_top - env.player.height
    env.player.vx = 0.0
    env.player.vy = 0.0
    env.player.facing = 1
    env.player.on_ground = True
    env.camera.update(env.player.center_x)


def main() -> int:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    config = load_config()
    env = Environment(config)
    renderer = Renderer(config)

    renderer.draw_menu(0, True, True, 0.6, time=1.2)
    pygame.image.save(renderer.screen, str(OUTPUT / "menu.png"))

    renderer.draw_instructions(time=1.2)
    pygame.image.save(renderer.screen, str(OUTPUT / "instructions.png"))

    env.reset()
    env.score = 800
    env.coins = 5
    env.time = 1.2
    place_player(env, "small", 290)
    renderer.draw(env)
    pygame.image.save(renderer.screen, str(OUTPUT / "stage1.png"))

    env._start_level(2, keep_form=True)
    env.level_index = 2
    env.score = 4200
    env.coins = 12
    env.time = 1.4
    place_player(env, "fire", 900)
    env.player.vx = 300.0
    env._handle_attack(Action(fire=True))
    renderer.draw(env)
    pygame.image.save(renderer.screen, str(OUTPUT / "stage2.png"))

    renderer.draw_pause(env, True, True, 0.6)
    pygame.image.save(renderer.screen, str(OUTPUT / "pause.png"))

    env._start_level(3, keep_form=True)
    env.level_index = 3
    env.score = 9800
    env.coins = 20
    env.time = 1.7
    place_player(env, "fire", 880)
    env.player.vx = 180.0
    env._handle_attack(Action(fire=True))
    renderer.draw(env)
    pygame.image.save(renderer.screen, str(OUTPUT / "stage3.png"))

    env.time = 2.2
    env.lives = 0
    env.state = GameState.GAME_OVER
    env.player.alive = False
    env.score = 7300
    renderer.draw(env)
    pygame.image.save(renderer.screen, str(OUTPUT / "game_over.png"))

    env.state = GameState.GAME_COMPLETE
    env.time = 1.4
    env.score = 16400
    env.coins = 31
    env.lives = 3
    renderer.draw(env)
    pygame.image.save(renderer.screen, str(OUTPUT / "game_complete.png"))

    pygame.display.quit()
    print(f"saved screenshots to {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
