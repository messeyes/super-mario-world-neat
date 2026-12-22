from __future__ import annotations

import warnings

import pygame

from game.config import GameConfig
from game.environment import Environment, GameState

try:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from pygame import font as _pygame_font

        _pygame_font.Font

    _USE_PYGAME_FONT = True
except (ImportError, NotImplementedError):
    from pygame import _freetype

    _freetype.init()
    _pygame_font = _freetype
    _USE_PYGAME_FONT = False


class _TextFont:
    def __init__(self, size: int):
        self._font = _pygame_font.Font(None, size)

    def render(self, text: str, color: tuple[int, int, int]) -> pygame.Surface:
        if _USE_PYGAME_FONT:
            return self._font.render(text, True, color)
        surface, _ = self._font.render(text, color)
        return surface

SKY = (135, 206, 235)
GROUND_DIRT = (139, 69, 19)
GROUND_GRASS = (52, 168, 83)
PLATFORM_BODY = (180, 95, 50)
PLATFORM_TOP = (238, 190, 110)
OBSTACLE_BODY = (105, 105, 105)
OBSTACLE_EDGE = (45, 45, 45)
PLAYER_BODY = (220, 45, 45)
PLAYER_OVERALLS = (40, 90, 205)
PLAYER_EDGE = (95, 20, 20)


class Renderer:
    def __init__(self, config: GameConfig):
        self.config = config
        pygame.init()
        self.screen = pygame.display.set_mode(
            (config.window.width, config.window.height)
        )
        pygame.display.set_caption(config.window.title)
        self.clock = pygame.time.Clock()
        self.title_font = _TextFont(72)
        self.subtitle_font = _TextFont(34)
        self.small_font = _TextFont(24)

    def draw(self, env: Environment) -> None:
        self.screen.fill(SKY)
        self._draw_platforms(env)
        self._draw_obstacles(env)
        self._draw_finish_line(env)
        self._draw_player(env)
        self._draw_hud(env)
        pygame.display.flip()

    def _draw_platforms(self, env: Environment) -> None:
        camera = env.camera
        for platform in env.level.platforms:
            rect = pygame.Rect(
                round(camera.world_to_screen(platform.x)),
                round(platform.y),
                round(platform.width),
                round(platform.height),
            )
            if platform.kind == "ground":
                pygame.draw.rect(self.screen, GROUND_DIRT, rect)
                grass_height = min(8, rect.height)
                pygame.draw.rect(
                    self.screen,
                    GROUND_GRASS,
                    pygame.Rect(rect.x, rect.y, rect.width, grass_height),
                )
            else:
                pygame.draw.rect(self.screen, PLATFORM_BODY, rect)
                pygame.draw.rect(
                    self.screen,
                    PLATFORM_TOP,
                    pygame.Rect(rect.x, rect.y, rect.width, min(6, rect.height)),
                )
                pygame.draw.rect(self.screen, OBSTACLE_EDGE, rect, 2)

    def _draw_obstacles(self, env: Environment) -> None:
        camera = env.camera
        for obstacle in env.level.obstacles:
            rect = pygame.Rect(
                round(camera.world_to_screen(obstacle.x)),
                round(obstacle.y),
                round(obstacle.width),
                round(obstacle.height),
            )
            pygame.draw.rect(self.screen, OBSTACLE_BODY, rect)
            pygame.draw.rect(self.screen, OBSTACLE_EDGE, rect, 3)

    def _draw_finish_line(self, env: Environment) -> None:
        camera = env.camera
        x = round(camera.world_to_screen(env.level.finish_x))
        if x < -40 or x > self.config.window.width + 40:
            return

        pole_height = env.level.ground_top - 120
        pygame.draw.rect(self.screen, (70, 70, 70), (x, 120, 4, pole_height))

        cell = 12
        for row in range(0, 15):
            for col in range(2):
                cell_rect = pygame.Rect(x + 4 + col * cell, 132 + row * cell, cell, cell)
                color = (250, 250, 250) if (row + col) % 2 == 0 else (30, 160, 70)
                pygame.draw.rect(self.screen, color, cell_rect)

    def _draw_player(self, env: Environment) -> None:
        player = env.player
        camera = env.camera
        rect = pygame.Rect(
            round(camera.world_to_screen(player.x)),
            round(player.y),
            player.width,
            player.height,
        )
        body_color = PLAYER_BODY if player.alive else (120, 60, 60)
        pygame.draw.rect(self.screen, body_color, rect, border_radius=4)

        overalls = pygame.Rect(
            rect.x + 2,
            rect.y + rect.height // 2,
            rect.width - 4,
            rect.height // 2 - 2,
        )
        pygame.draw.rect(self.screen, PLAYER_OVERALLS, overalls)
        pygame.draw.rect(self.screen, PLAYER_EDGE, rect, 2, border_radius=4)

        eye_size = 5
        eye_y = rect.y + 8
        pygame.draw.rect(
            self.screen,
            (255, 255, 255),
            (rect.x + rect.width - 14, eye_y, eye_size, eye_size),
        )
        pygame.draw.rect(
            self.screen,
            (25, 25, 25),
            (rect.x + rect.width - 12, eye_y + 1, 2, 3),
        )

    def _draw_hud(self, env: Environment) -> None:
        width = self.config.window.width
        height = self.config.window.height

        bar_width = 220
        bar_x = width - bar_width - 20
        bar_y = 24
        pygame.draw.rect(
            self.screen, (30, 30, 30), (bar_x - 3, bar_y - 3, bar_width + 6, 16), border_radius=4
        )
        pygame.draw.rect(self.screen, (245, 245, 245), (bar_x, bar_y, bar_width, 10))
        fill_width = round(bar_width * env.progress)
        if fill_width > 0:
            pygame.draw.rect(
                self.screen, (55, 190, 90), (bar_x, bar_y, fill_width, 10)
            )

        hint_text = (
            "Move: Left/Right   Jump: Space   Run: Shift   Restart: R   Quit: Esc"
        )
        hint = self.small_font.render(hint_text, (255, 255, 255))
        hint_shadow = self.small_font.render(hint_text, (20, 20, 20))
        self.screen.blit(hint_shadow, (11, height - 31))
        self.screen.blit(hint, (10, height - 32))

        if env.state is GameState.PLAYING:
            return

        overlay = pygame.Surface((width, height), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 130))
        self.screen.blit(overlay, (0, 0))

        if env.state is GameState.DEAD:
            title_text = "Game Over"
            title_color = (255, 95, 95)
        else:
            title_text = "Level Complete!"
            title_color = (255, 225, 90)

        title = self.title_font.render(title_text, title_color)
        subtitle = self.subtitle_font.render("Press R to restart", (255, 255, 255))
        self.screen.blit(
            title, title.get_rect(center=(width // 2, height // 2 - 30))
        )
        self.screen.blit(
            subtitle, subtitle.get_rect(center=(width // 2, height // 2 + 35))
        )
