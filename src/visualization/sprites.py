from __future__ import annotations

from pathlib import Path

import pygame

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ART_ROOT = ROOT / "assets"

PLAYER_SHEETS = {
    "small": "player_small",
    "big": "player_big",
    "fire": "player_fire",
}
PLAYER_FRAMES = {
    "idle": (0, 1),
    "walk": (2, 3, 4, 5),
    "run": (6, 7, 8, 9),
    "jump": (10,),
    "fall": (11,),
    "hurt": (12,),
    "death": (13, 14),
    "victory": (15,),
}
PLAYER_FPS = {
    "idle": 3.0,
    "walk": 10.0,
    "run": 14.0,
    "jump": 1.0,
    "fall": 1.0,
    "hurt": 1.0,
    "death": 6.0,
    "victory": 4.0,
}
ENEMY_FRAMES = {
    "walker": ((0, 0), (16, 0)),
    "flyer": ((0, 16), (16, 16)),
}
ENEMY_FPS = {"walker": 7.0, "flyer": 9.0}
RUN_THRESHOLD = 240.0
WALK_THRESHOLD = 10.0


def player_pose(player: object, _time: float, state: str) -> str:
    if state in ("completed", "game_complete"):
        return "victory"
    if not getattr(player, "alive", True):
        return "death"
    if getattr(player, "hurt_timer", 0.0) > 0.0:
        return "hurt"
    if not getattr(player, "on_ground", True):
        return "jump" if getattr(player, "vy", 0.0) < 0.0 else "fall"
    speed = abs(getattr(player, "vx", 0.0))
    if speed > RUN_THRESHOLD:
        return "run"
    if speed > WALK_THRESHOLD:
        return "walk"
    return "idle"


def animation_frame(anim: str, time: float) -> int:
    frames = PLAYER_FRAMES[anim]
    fps = PLAYER_FPS[anim]
    return frames[int(time * fps) % len(frames)]


def enemy_frame(kind: str, time: float) -> tuple[int, int]:
    frames = ENEMY_FRAMES[kind]
    fps = ENEMY_FPS[kind]
    return frames[int(time * fps) % len(frames)]


class SpriteBank:
    def __init__(self, art_root: str | Path | None = None):
        self.art_root = Path(art_root) if art_root is not None else DEFAULT_ART_ROOT
        self._raw: dict[str, pygame.Surface] = {}
        self._scaled: dict[tuple, pygame.Surface] = {}

    def _path_for(self, name: str) -> Path:
        if name == "tileset":
            return self.art_root / "tiles" / "tileset.png"
        if "_" in name and name.split("_")[0] in ("day", "sunset", "night"):
            path = self.art_root / "backgrounds" / f"{name}.png"
            if path.exists():
                return path
        path = self.art_root / "sprites" / f"{name}.png"
        if path.exists():
            return path
        return self.art_root / "backgrounds" / f"{name}.png"

    def raw(self, name: str) -> pygame.Surface:
        if name not in self._raw:
            self._raw[name] = pygame.image.load(str(self._path_for(name)))
        return self._raw[name]

    def frame(self, name: str, x: int, y: int, width: int, height: int) -> pygame.Surface:
        return self.raw(name).subsurface(pygame.Rect(x, y, width, height)).copy()

    def scaled_frame(
        self,
        name: str,
        x: int,
        y: int,
        width: int,
        height: int,
        scale: int | float,
    ) -> pygame.Surface:
        key = ("frame", name, x, y, width, height, scale)
        if key not in self._scaled:
            surface = self.frame(name, x, y, width, height)
            size = (round(width * scale), round(height * scale))
            self._scaled[key] = pygame.transform.scale(surface, size)
        return self._scaled[key]

    def player_frame(self, name: str, index: int, scale: int | float) -> pygame.Surface:
        frame_height = 16 if name == "player_small" else 24
        col, row = index % 4, index // 4
        return self.scaled_frame(
            name, col * 12, row * frame_height, 12, frame_height, scale
        )

    def tile(self, index: int, size: int) -> pygame.Surface:
        key = ("tile", index, size)
        if key not in self._scaled:
            col, row = index % 4, index // 4
            self._scaled[key] = self.scaled_frame(
                "tileset", col * 16, row * 16, 16, 16, size / 16.0
            )
        return self._scaled[key]

    def scaled_background(self, name: str, width: int, height: int) -> pygame.Surface:
        key = ("bg", name, width, height)
        if key not in self._scaled:
            self._scaled[key] = pygame.transform.scale(self.raw(name), (width, height))
        return self._scaled[key]
