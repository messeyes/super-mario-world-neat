import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame

from game.config import load_config
from game.environment import Environment
from visualization.renderer import Renderer


def test_renderer_draws_world_and_menu_without_a_window():
    config = load_config()
    renderer = Renderer(config)
    env = Environment(config)

    renderer.screen.fill((0, 0, 0))
    renderer.draw(env)
    assert renderer.screen.get_at((480, 270))[:3] != (0, 0, 0)

    renderer.screen.fill((0, 0, 0))
    renderer.draw_menu(0, True, True, 0.6, time=0.5)
    assert renderer.screen.get_at((480, 270))[:3] != (0, 0, 0)

    renderer.draw_instructions(time=0.5)
    renderer.draw_pause(env, True, True, 0.6)
    pygame.display.quit()
