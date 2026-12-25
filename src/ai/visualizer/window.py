from __future__ import annotations

import pygame

from game.config import GameConfig
from visualization.renderer import Renderer

PANEL_WIDTH = 320
SPEEDS = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
DEFAULT_SPEED_INDEX = 2
DEFAULT_FPS = 60
DEFAULT_TITLE = "Super Mario World NEAT - Visualizer"


class VisualWindow:
    def __init__(
        self,
        config: GameConfig,
        *,
        fps: int = DEFAULT_FPS,
        title: str = DEFAULT_TITLE,
        panel_width: int = PANEL_WIDTH,
    ):
        if isinstance(fps, bool) or not isinstance(fps, int):
            raise TypeError("fps must be an int")
        if fps <= 0:
            raise ValueError("fps must be positive")
        if isinstance(panel_width, bool) or not isinstance(panel_width, int):
            raise TypeError("panel_width must be an int")
        if panel_width <= 0:
            raise ValueError("panel_width must be positive")
        self.config = config
        self.fps = fps
        self.width = config.window.width + panel_width
        self.height = config.window.height
        self.panel_x = config.window.width
        self.panel_width = panel_width
        self.speeds = SPEEDS
        self.speed_index = DEFAULT_SPEED_INDEX
        self.paused = False
        self.closed = False
        self.key_callback = None
        pygame.init()
        self.screen = pygame.display.set_mode((self.width, self.height))
        pygame.display.set_caption(title)
        self.renderer = Renderer(config, screen=self.screen, auto_flip=False)
        self.clock = pygame.time.Clock()

    @property
    def speed(self) -> float:
        return self.speeds[self.speed_index]

    def handle_event(self, event: pygame.event.Event) -> None:
        if event.type == pygame.QUIT:
            raise KeyboardInterrupt
        if event.type != pygame.KEYDOWN:
            return
        if event.key == pygame.K_ESCAPE:
            raise KeyboardInterrupt
        if self.key_callback is not None and self.key_callback(event.key):
            return
        if event.key == pygame.K_SPACE:
            self.paused = not self.paused
        elif event.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
            self.increase_speed()
        elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS, pygame.K_UNDERSCORE):
            self.decrease_speed()

    def process_events(self) -> None:
        for event in pygame.event.get():
            self.handle_event(event)

    def increase_speed(self) -> None:
        self.speed_index = min(len(self.speeds) - 1, self.speed_index + 1)

    def decrease_speed(self) -> None:
        self.speed_index = max(0, self.speed_index - 1)

    def wait_if_paused(self, draw_callback) -> None:
        while self.paused and not self.closed:
            draw_callback()
            self.present()
            self.clock.tick(self.fps)
            self.process_events()

    def pace_step(self) -> None:
        if not self.closed:
            self.clock.tick(max(1.0, self.fps * self.speed))

    def present(self) -> None:
        if not self.closed:
            pygame.display.flip()

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self.renderer = None
        self.screen = None
        self.clock = None
        pygame.display.quit()
        pygame.quit()

    def __enter__(self) -> "VisualWindow":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
