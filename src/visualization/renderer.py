from __future__ import annotations

import math

import pygame

from game.config import GameConfig
from game.environment import Environment, GameState
from visualization.pixel_font import PixelFont
from visualization.sprites import (
    PLAYER_SHEETS,
    SpriteBank,
    animation_frame,
    enemy_frame,
    player_pose,
)

GOLD = (255, 214, 90)
CREAM = (255, 246, 206)
INK = (24, 18, 34)
SHADOW = (30, 18, 36)
RED = (232, 70, 70)
GREEN = (112, 220, 118)
CYAN = (132, 230, 255)


class Renderer:
    def __init__(
        self,
        config: GameConfig,
        *,
        screen: pygame.Surface | None = None,
        auto_flip: bool = True,
    ):
        self.config = config
        self.width = config.window.width
        self.height = config.window.height
        if screen is None:
            pygame.init()
            self.screen = pygame.display.set_mode((self.width, self.height))
            pygame.display.set_caption(config.window.title)
        else:
            self.screen = screen
        self.auto_flip = auto_flip
        self.clock = pygame.time.Clock()
        self.sprites = SpriteBank()
        self.fonts = {scale: PixelFont(scale) for scale in range(1, 6)}

    def _text(
        self,
        text: str,
        x: int,
        y: int,
        color: tuple[int, int, int],
        scale: int = 2,
        center: bool = False,
        shadow: tuple[int, int, int] | None = SHADOW,
    ) -> pygame.Rect:
        return self.fonts[scale].draw(
            self.screen, text, x, y, color, scale=scale, shadow=shadow, center=center
        )

    def _panel(
        self,
        rect: pygame.Rect,
        fill: tuple[int, int, int, int] = (28, 22, 44, 232),
        border: tuple[int, int, int] = GOLD,
    ) -> None:
        shadow = pygame.Surface(rect.size, pygame.SRCALPHA)
        shadow.fill((0, 0, 0, 120))
        self.screen.blit(shadow, (rect.x + 4, rect.y + 5))
        surface = pygame.Surface(rect.size, pygame.SRCALPHA)
        surface.fill(fill)
        pygame.draw.rect(surface, border, surface.get_rect(), 2)
        pygame.draw.rect(surface, (255, 248, 190), (2, 2, rect.width - 4, 2))
        self.screen.blit(surface, rect.topleft)

    def draw(self, env: Environment) -> None:
        self._draw_world(env)
        self._draw_hud(env)
        if env.state is GameState.DEAD:
            self._draw_dead(env)
        elif env.state is GameState.COMPLETED:
            self._draw_level_complete(env)
        elif env.state is GameState.GAME_OVER:
            self._draw_game_over(env)
        elif env.state is GameState.GAME_COMPLETE:
            self._draw_game_complete(env)
        if self.auto_flip:
            pygame.display.flip()

    def _draw_world(self, env: Environment) -> None:
        self._draw_background(env)
        self._draw_tiles(env)
        self._draw_blocks(env)
        self._draw_goal(env)
        self._draw_coins(env)
        self._draw_powerups(env)
        self._draw_projectiles(env)
        self._draw_enemies(env)
        self._draw_player(env)
        self._draw_effects(env)
        self._draw_popups(env)

    def _draw_background(self, env: Environment) -> None:
        theme = env.level.theme
        self.screen.blit(
            self.sprites.scaled_background(f"{theme}_sky", self.width, self.height),
            (0, 0),
        )
        camera_x = env.camera.x
        for layer, factor in (
            ("clouds", 0.15),
            ("far", 0.25),
            ("mid", 0.42),
            ("near", 0.62),
        ):
            image = self.sprites.scaled_background(
                f"{theme}_{layer}", self.width, self.height
            )
            offset = int(camera_x * factor) % self.width
            self.screen.blit(image, (-offset, 0))
            if offset:
                self.screen.blit(image, (self.width - offset, 0))

    def _draw_tiles(self, env: Environment) -> None:
        level = env.level
        camera_x = env.camera.x
        tile_size = level.tile_size
        first_col = max(0, int(camera_x // tile_size))
        last_col = min(
            len(level.tile_map[0]) if level.tile_map else 0,
            int((camera_x + self.width) // tile_size) + 1,
        )
        static_tiles = {
            "#": (0, 11),
            "D": (1, 12),
            "S": (2,),
            "=": (3,),
            "1": (7,),
            "2": (8,),
            "3": (9,),
            "4": (10,),
            ",": (13,),
            '"': (14,),
            "^": (15,),
        }
        for row_index, row in enumerate(level.tile_map):
            y = row_index * tile_size
            if y > self.height + tile_size:
                break
            for col in range(first_col, min(last_col, len(row))):
                choices = static_tiles.get(row[col])
                if not choices:
                    continue
                index = choices[(col * 7 + row_index * 3) % len(choices)]
                self.screen.blit(
                    self.sprites.tile(index, tile_size),
                    (round(col * tile_size - camera_x), y),
                )

    def _draw_blocks(self, env: Environment) -> None:
        camera_x = env.camera.x
        for block in env.blocks:
            if block.broken:
                continue
            screen_x = round(block.x - camera_x)
            if screen_x < -block.width or screen_x > self.width:
                continue
            if block.used:
                index = 6
            elif block.kind.startswith("question"):
                index = 5
            else:
                index = 4
            offset = 0.0
            if block.bump_timer > 0.0:
                progress = 1.0 - block.bump_timer / 0.22
                offset = -math.sin(max(0.0, min(1.0, progress)) * math.pi) * 8.0
            self.screen.blit(
                self.sprites.tile(index, env.level.tile_size),
                (screen_x, round(block.y + offset)),
            )

    def _draw_goal(self, env: Environment) -> None:
        camera_x = env.camera.x
        screen_x = round(env.level.finish_x - camera_x)
        if screen_x < -90 or screen_x > self.width + 90:
            return
        frame = int(env.time * 5.0) % 2
        image = self.sprites.scaled_frame("goal", frame * 32, 0, 32, 112, 2)
        bottom = round(env.level.ground_top)
        self.screen.blit(image, (screen_x - 29, bottom - image.get_height()))

    def _draw_coins(self, env: Environment) -> None:
        camera_x = env.camera.x
        frame = int(env.time * 10.0) % 4
        image = self.sprites.scaled_frame("items", frame * 16, 0, 16, 16, 1.5)
        for coin in env.coins_collectible:
            if not coin.alive:
                continue
            screen_x = round(coin.x - camera_x)
            if screen_x < -30 or screen_x > self.width + 30:
                continue
            bob = round(math.sin(env.time * 4.0 + coin.x * 0.04) * 2.0)
            self.screen.blit(image, (screen_x - 2, round(coin.y) - 3 + bob))

    def _draw_powerups(self, env: Environment) -> None:
        camera_x = env.camera.x
        for item in env.powerups:
            if not item.alive:
                continue
            screen_x = round(item.x - camera_x)
            if screen_x < -30 or screen_x > self.width + 30:
                continue
            if item.kind == "mushroom":
                frame = int(env.time * 5.0) % 2
                image = self.sprites.scaled_frame("items", frame * 16, 16, 16, 16, 1.5)
            else:
                frame = int(env.time * 8.0) % 4
                image = self.sprites.scaled_frame("items", frame * 16, 32, 16, 16, 1.5)
            bob = round(math.sin(env.time * 5.0 + item.x * 0.05) * 2.0)
            self.screen.blit(image, (screen_x, round(item.y) + bob))

    def _draw_projectiles(self, env: Environment) -> None:
        camera_x = env.camera.x
        frame = int(env.time * 14.0) % 2
        image = self.sprites.scaled_frame("items", frame * 16, 48, 16, 16, 1.5)
        for shot in env.projectiles:
            if not shot.alive:
                continue
            screen_x = round(shot.x - camera_x)
            if screen_x < -30 or screen_x > self.width + 30:
                continue
            sprite = image
            if shot.direction < 0:
                sprite = pygame.transform.flip(sprite, True, False)
            self.screen.blit(sprite, (screen_x - 6, round(shot.y) - 6))

    def _draw_enemies(self, env: Environment) -> None:
        camera_x = env.camera.x
        for enemy in env.enemies:
            if not enemy.alive:
                continue
            screen_x = round(enemy.x - camera_x)
            if screen_x < -40 or screen_x > self.width + 40:
                continue
            frame_x, frame_y = enemy_frame(enemy.kind, env.time)
            sprite = self.sprites.scaled_frame(
                "enemies", frame_x, frame_y, 16, 16, 1.5
            )
            if enemy.facing < 0:
                sprite = pygame.transform.flip(sprite, True, False)
            draw_x = round(enemy.x - camera_x + enemy.width / 2.0 - 12)
            draw_y = round(enemy.bottom - 24)
            self.screen.blit(sprite, (draw_x, draw_y))

    def _draw_player(self, env: Environment) -> None:
        player = env.player
        camera_x = env.camera.x
        screen_x = round(player.x - camera_x)
        if screen_x < -60 or screen_x > self.width + 60:
            return
        pose = player_pose(player, env.time, env.state.value)
        frame = animation_frame(pose, env.time)
        sheet = PLAYER_SHEETS.get(player.form, "player_small")
        sprite = self.sprites.player_frame(sheet, frame, 2)
        if player.facing < 0:
            sprite = pygame.transform.flip(sprite, True, False)
        if (
            env.state is GameState.PLAYING
            and player.invulnerable > 0.0
            and player.hurt_timer <= 0.0
            and int(env.time * 20.0) % 2 == 0
        ):
            return
        draw_x = round(player.x - camera_x + player.width / 2.0 - sprite.get_width() / 2.0)
        draw_y = round(player.bottom - sprite.get_height())
        self.screen.blit(sprite, (draw_x, draw_y))

    def _draw_effects(self, env: Environment) -> None:
        camera_x = env.camera.x
        for effect in env.effects:
            progress = max(0.0, min(1.0, effect["age"] / 0.5))
            x = round(effect["x"] - camera_x)
            y = round(effect["y"])
            size = max(1, round(4 * (1.0 - progress)))
            if effect["kind"] == "sparkle":
                for ray in range(6):
                    angle = ray * math.tau / 6.0 + effect["age"] * 4.0
                    distance = 5.0 + progress * 20.0
                    px = round(x + math.cos(angle) * distance)
                    py = round(y + math.sin(angle) * distance)
                    color = (255, 246, 170) if ray % 2 == 0 else (255, 198, 72)
                    pygame.draw.rect(self.screen, color, (px, py, size, size))
            else:
                for puff in range(6):
                    angle = puff * math.tau / 6.0
                    distance = progress * 20.0
                    px = round(x + math.cos(angle) * distance)
                    py = round(y + math.sin(angle) * distance - progress * 10.0)
                    shade = 245 - puff * 18
                    pygame.draw.rect(
                        self.screen,
                        (shade, shade, shade),
                        (px, py, size + 2, size + 2),
                    )

    def _draw_popups(self, env: Environment) -> None:
        camera_x = env.camera.x
        for popup in env.popups:
            x = round(popup["x"] - camera_x)
            y = round(popup["y"] - popup["age"] * 38.0)
            if x < -80 or x > self.width + 80:
                continue
            self._text(
                popup["text"],
                x,
                y,
                (255, 240, 150),
                scale=2,
                center=True,
                shadow=(80, 34, 18),
            )

    def _draw_hud(self, env: Environment) -> None:
        self._panel(pygame.Rect(12, 10, 288, 68))
        self._panel(pygame.Rect(316, 8, 330, 78))
        self._panel(pygame.Rect(660, 10, 288, 68))

        self._text(f"SCORE {env.score:06d}", 24, 19, CREAM, scale=2)
        coin_icon = self.sprites.scaled_frame("items", 0, 0, 16, 16, 1.25)
        self.screen.blit(coin_icon, (24, 40))
        self._text(f"x{env.coins:02d}", 50, 43, GOLD, scale=2)
        self._text("COINS", 108, 43, CREAM, scale=2)

        self._text(
            f"STAGE {env.level_index}-{env.total_levels}",
            self.width // 2,
            16,
            GOLD,
            scale=2,
            center=True,
        )
        self._text(
            env.level.name,
            self.width // 2,
            35,
            CYAN,
            scale=1,
            center=True,
        )
        self._draw_progress(392, 65, 178, env.progress)

        self._text(f"LIVES x{env.lives}", 674, 19, CREAM, scale=2)
        self._text(f"FORM {env.player.form.upper()}", 674, 43, GREEN, scale=2)

    def _draw_progress(self, x: int, y: int, width: int, progress: float) -> None:
        pygame.draw.rect(self.screen, (84, 62, 48), (x, y + 3, width, 2))
        for dot in range(0, width, 12):
            pygame.draw.rect(self.screen, (220, 186, 112), (x + dot, y + 2, 5, 4))
        flag_x = x + width + 6
        pygame.draw.rect(self.screen, (235, 235, 235), (flag_x, y - 6, 2, 16))
        pygame.draw.polygon(
            self.screen,
            GOLD,
            [(flag_x + 2, y - 6), (flag_x + 12, y - 2), (flag_x + 2, y + 2)],
        )
        marker_x = x + round((width - 8) * max(0.0, min(1.0, progress)))
        pygame.draw.rect(self.screen, SHADOW, (marker_x + 1, y - 4, 9, 11))
        pygame.draw.rect(self.screen, RED, (marker_x, y - 4, 8, 4))
        pygame.draw.rect(self.screen, (255, 220, 178), (marker_x, y, 8, 3))
        pygame.draw.rect(self.screen, (52, 108, 220), (marker_x, y + 3, 8, 4))

    def _overlay(self, alpha: int = 150) -> None:
        overlay = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
        overlay.fill((10, 8, 24, alpha))
        self.screen.blit(overlay, (0, 0))

    def _draw_dead(self, env: Environment) -> None:
        self._overlay(90)
        self._text("OUCH!", self.width // 2, 150, RED, scale=4, center=True)
        self._text(
            f"LIVES LEFT: {env.lives}",
            self.width // 2,
            200,
            CREAM,
            scale=2,
            center=True,
        )

    def _draw_level_complete(self, env: Environment) -> None:
        self._overlay(155)
        panel = pygame.Rect(self.width // 2 - 290, 120, 580, 320)
        self._panel(panel)
        self._text("STAGE CLEAR!", self.width // 2, 142, GOLD, scale=4, center=True)
        self._text(env.level.name, self.width // 2, 186, CYAN, scale=2, center=True)
        self._text(
            f"SCORE {env.score:06d}   COINS x{env.coins:02d}",
            self.width // 2,
            230,
            CREAM,
            scale=2,
            center=True,
        )
        next_name = (
            env.levels[env.level_index].name
            if env.level_index < len(env.levels)
            else "THE END"
        )
        self._text(
            f"NEXT: {next_name}", self.width // 2, 274, GREEN, scale=2, center=True
        )
        if int(env.time * 3.0) % 2 == 0:
            self._text(
                "PRESS ENTER FOR NEXT STAGE",
                self.width // 2,
                354,
                (255, 248, 200),
                scale=2,
                center=True,
            )

    def _draw_game_over(self, env: Environment) -> None:
        self._overlay(175)
        panel = pygame.Rect(self.width // 2 - 280, 130, 560, 300)
        self._panel(panel, border=RED)
        self._text("GAME OVER", self.width // 2, 154, RED, scale=4, center=True)
        self._text(
            f"FINAL SCORE {env.score:06d}",
            self.width // 2,
            208,
            CREAM,
            scale=2,
            center=True,
        )
        self._text(
            f"STAGE {env.level_index}-{env.total_levels}",
            self.width // 2,
            246,
            CYAN,
            scale=2,
            center=True,
        )
        self._text(
            "ENTER: NEW ADVENTURE",
            self.width // 2,
            310,
            GOLD,
            scale=2,
            center=True,
        )
        self._text(
            "ESC: MAIN MENU", self.width // 2, 348, CREAM, scale=2, center=True
        )

    def _draw_game_complete(self, env: Environment) -> None:
        self._overlay(175)
        panel = pygame.Rect(self.width // 2 - 330, 100, 660, 370)
        self._panel(panel)
        self._text(
            "CONGRATULATIONS!", self.width // 2, 122, GOLD, scale=3, center=True
        )
        self._text(
            "YOU CLEARED ALL STAGES",
            self.width // 2,
            160,
            CYAN,
            scale=2,
            center=True,
        )
        victory = self.sprites.player_frame("player_big", 15, 4)
        self.screen.blit(
            victory,
            (self.width // 2 - victory.get_width() // 2, 190),
        )
        self._text(
            f"FINAL SCORE {env.score:06d}",
            self.width // 2,
            300,
            CREAM,
            scale=2,
            center=True,
        )
        self._text(
            f"COINS x{env.coins:02d}   LIVES x{env.lives}",
            self.width // 2,
            336,
            CREAM,
            scale=2,
            center=True,
        )
        if int(env.time * 3.0) % 2 == 0:
            self._text(
                "ENTER: PLAY AGAIN",
                self.width // 2,
                398,
                (255, 248, 200),
                scale=2,
                center=True,
            )
        self._text(
            "ESC: MAIN MENU", self.width // 2, 434, CYAN, scale=2, center=True
        )

    def _draw_menu_scene(self, time: float) -> None:
        theme = "day"
        self.screen.blit(
            self.sprites.scaled_background(f"{theme}_sky", self.width, self.height),
            (0, 0),
        )
        for layer, speed in (("clouds", 14), ("far", 8), ("mid", 5), ("near", 3)):
            image = self.sprites.scaled_background(
                f"{theme}_{layer}", self.width, self.height
            )
            offset = int(time * speed) % self.width
            self.screen.blit(image, (-offset, 0))
            if offset:
                self.screen.blit(image, (self.width - offset, 0))
        player = self.sprites.scaled_frame("player_big", 0, 0, 12, 24, 4)
        self.screen.blit(player, (150, 360))
        walker = self.sprites.scaled_frame("enemies", 0, 0, 16, 16, 3)
        self.screen.blit(walker, (700, 412))

    def draw_menu(
        self,
        selected: int,
        music_enabled: bool,
        sfx_enabled: bool,
        volume: float,
        time: float = 0.0,
    ) -> None:
        self._draw_menu_scene(time)
        self._overlay(40)
        self._text(
            "SUPER MARIO WORLD",
            self.width // 2,
            54,
            GOLD,
            scale=5,
            center=True,
            shadow=(82, 28, 30),
        )
        self._text(
            "NEAT ADVENTURE",
            self.width // 2,
            108,
            CYAN,
            scale=2,
            center=True,
        )
        items = [
            "START ADVENTURE",
            "INSTRUCTIONS",
            f"MUSIC: {'ON' if music_enabled else 'OFF'}",
            f"SFX: {'ON' if sfx_enabled else 'OFF'}",
            f"VOLUME: {round(volume * 100)}%",
            "QUIT",
        ]
        panel = pygame.Rect(self.width // 2 - 230, 160, 460, 286)
        self._panel(panel)
        for index, label in enumerate(items):
            y = 184 + index * 40
            chosen = index == selected
            if chosen:
                pygame.draw.rect(self.screen, (92, 68, 116), (panel.x + 16, y - 8, panel.width - 32, 30))
                pygame.draw.rect(self.screen, GOLD, (panel.x + 16, y - 8, panel.width - 32, 30), 1)
                self._text(">", panel.x + 36, y, GOLD, scale=2)
            color = (255, 244, 160) if chosen else CREAM
            self._text(label, self.width // 2, y, color, scale=2, center=True)
        self._text(
            "UP/DOWN SELECT   LEFT/RIGHT ADJUST   ENTER CONFIRM",
            self.width // 2,
            self.height - 28,
            CREAM,
            scale=1,
            center=True,
        )
        pygame.display.flip()

    def draw_instructions(self, time: float = 0.0) -> None:
        self._draw_menu_scene(time)
        self._overlay(175)
        panel = pygame.Rect(112, 46, 736, 448)
        self._panel(panel)
        self._text("INSTRUCTIONS", self.width // 2, 68, GOLD, scale=4, center=True)
        lines = [
            "MOVE: ARROW KEYS OR A/D",
            "JUMP: SPACE, W OR UP",
            "RUN: SHIFT",
            "FIREBALL: F WITH FIRE FLOWER",
            "STOMP ENEMIES OR HIT BRICKS FROM BELOW",
            "COLLECT COINS, MUSHROOMS AND FLOWERS",
            "REACH THE FLAG TO CLEAR EACH STAGE",
            "ESC: PAUSE     R: RESTART STAGE",
        ]
        for index, line in enumerate(lines):
            self._text(
                line,
                self.width // 2,
                126 + index * 34,
                CREAM,
                scale=2,
                center=True,
            )
        self._text(
            "ENTER / BACKSPACE: BACK",
            self.width // 2,
            430,
            CYAN,
            scale=2,
            center=True,
        )
        pygame.display.flip()

    def draw_pause(
        self,
        env: Environment,
        music_enabled: bool,
        sfx_enabled: bool,
        volume: float,
    ) -> None:
        self._draw_world(env)
        self._draw_hud(env)
        self._overlay(165)
        panel = pygame.Rect(self.width // 2 - 280, 96, 560, 350)
        self._panel(panel)
        self._text("PAUSED", self.width // 2, 118, GOLD, scale=4, center=True)
        lines = [
            "ENTER / ESC: RESUME",
            "R: RESTART STAGE",
            f"M: MUSIC {'ON' if music_enabled else 'OFF'}",
            f"S: SFX {'ON' if sfx_enabled else 'OFF'}",
            f"LEFT/RIGHT: VOLUME {round(volume * 100)}%",
            "Q: MAIN MENU",
        ]
        for index, line in enumerate(lines):
            self._text(
                line,
                self.width // 2,
                178 + index * 38,
                CREAM,
                scale=2,
                center=True,
            )
        pygame.display.flip()
