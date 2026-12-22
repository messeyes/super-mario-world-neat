from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

PROJECTILE_SPEED = 380.0
PROJECTILE_GRAVITY = 1200.0
PROJECTILE_BOUNCE = 300.0
PROJECTILE_LIFETIME = 2.5


@dataclass
class Coin:
    x: float
    y: float
    width: int = 20
    height: int = 20
    alive: bool = True

    @property
    def left(self) -> float:
        return self.x

    @property
    def right(self) -> float:
        return self.x + self.width

    @property
    def top(self) -> float:
        return self.y

    @property
    def bottom(self) -> float:
        return self.y + self.height


@dataclass
class PowerUp:
    kind: str
    x: float
    y: float
    width: int = 24
    height: int = 24
    alive: bool = True
    base_y: float = 0.0
    age: float = 0.0

    def __post_init__(self) -> None:
        self.base_y = self.y

    @property
    def left(self) -> float:
        return self.x

    @property
    def right(self) -> float:
        return self.x + self.width

    @property
    def top(self) -> float:
        return self.y

    @property
    def bottom(self) -> float:
        return self.y + self.height


@dataclass
class Projectile:
    x: float
    y: float
    vx: float
    vy: float = 0.0
    width: int = 12
    height: int = 12
    alive: bool = True
    age: float = 0.0
    direction: int = 1

    @property
    def left(self) -> float:
        return self.x

    @property
    def right(self) -> float:
        return self.x + self.width

    @property
    def top(self) -> float:
        return self.y

    @property
    def bottom(self) -> float:
        return self.y + self.height


def rects_overlap(a: object, b: object) -> bool:
    return (
        getattr(a, "left") < getattr(b, "right")
        and getattr(a, "right") > getattr(b, "left")
        and getattr(a, "top") < getattr(b, "bottom")
        and getattr(a, "bottom") > getattr(b, "top")
    )


def update_projectile(
    shot: Projectile,
    solids: Sequence[object],
    enemies: Sequence[object],
    dt: float,
) -> object | None:
    if not shot.alive:
        return None
    shot.age += dt
    if shot.age > PROJECTILE_LIFETIME:
        shot.alive = False
        return None

    shot.x += shot.vx * dt
    for solid in solids:
        if rects_overlap(shot, solid):
            shot.alive = False
            return None

    shot.vy += PROJECTILE_GRAVITY * dt
    shot.y += shot.vy * dt
    for solid in solids:
        if rects_overlap(shot, solid):
            if shot.vy > 0:
                shot.y = getattr(solid, "top") - shot.height
                shot.vy = -PROJECTILE_BOUNCE
            else:
                shot.y = getattr(solid, "bottom")
                shot.vy = 0.0

    for enemy in enemies:
        if getattr(enemy, "alive", False) and rects_overlap(shot, enemy):
            shot.alive = False
            return enemy
    return None
