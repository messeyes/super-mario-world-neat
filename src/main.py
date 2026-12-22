from __future__ import annotations

import pygame

from game.config import load_config
from game.environment import Environment
from game.physics import Action
from visualization.renderer import Renderer


def main() -> int:
    config = load_config()
    env = Environment(config)
    renderer = Renderer(config)

    running = True
    accumulator = 0.0
    fixed_step = config.physics.fixed_timestep

    while running:
        frame_time = min(renderer.clock.tick(config.window.fps) / 1000.0, 0.25)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_r:
                    env.reset()
                    accumulator = 0.0

        keys = pygame.key.get_pressed()
        action = Action(
            left=keys[pygame.K_LEFT],
            right=keys[pygame.K_RIGHT],
            jump=keys[pygame.K_SPACE],
            run=keys[pygame.K_LSHIFT] or keys[pygame.K_RSHIFT],
        )

        accumulator += frame_time
        while accumulator >= fixed_step:
            env.step(action)
            accumulator -= fixed_step

        renderer.draw(env)

    pygame.quit()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
