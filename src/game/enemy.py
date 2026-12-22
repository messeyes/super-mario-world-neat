from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from game.config import PhysicsConfig

WALKER_SPEED = 68.0
FLYER_SPEED = 72.0
FLYER_RANGE = 90.0
FLYER_BOB = 24.0


@dataclass
class Enemy:
    kind: str
    x: float
    y: float
    width: int = 26
    height: int = 20
    vx: float = 0.0
    vy: float = 0.0
    alive: bool = True
    on_ground: bool = False
    spawn_x: float = 0.0
    base_y: float = 0.0
    phase: float = 0.0
    facing: int = 1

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

    @property
    def center_x(self) -> float:
        return self.x + self.width / 2.0


def spawn_enemy(spec: dict, ground_top: float) -> Enemy:
    kind = str(spec["kind"])
    x = float(spec["x"])
    y = float(spec.get("y", ground_top - 20.0))
    if kind == "flyer":
        base_y = min(y, ground_top - 80.0)
        return Enemy(
            kind="flyer",
            x=x,
            y=base_y,
            vx=FLYER_SPEED,
            spawn_x=x,
            base_y=base_y,
            phase=(x * 0.02) % math.tau,
        )
    height = 20
    y = ground_top - height
    return Enemy(
        kind="walker",
        x=x,
        y=y,
        vx=WALKER_SPEED,
        on_ground=True,
        spawn_x=x,
        base_y=y,
    )


def _overlaps(a: Enemy, solid: object) -> bool:
    return (
        a.left < getattr(solid, "right")
        and a.right > getattr(solid, "left")
        and a.top < getattr(solid, "bottom")
        and a.bottom > getattr(solid, "top")
    )


def _point_in_solids(x: float, y: float, solids: Sequence[object]) -> bool:
    for solid in solids:
        if (
            getattr(solid, "left") <= x <= getattr(solid, "right")
            and getattr(solid, "top") <= y <= getattr(solid, "bottom")
        ):
            return True
    return False


def update_enemy(enemy: Enemy, solids: Sequence[object], dt: float, physics: PhysicsConfig) -> None:
    if not enemy.alive:
        return
    if enemy.kind == "flyer":
        enemy.x += enemy.vx * dt
        low = enemy.spawn_x - FLYER_RANGE
        high = enemy.spawn_x + FLYER_RANGE
        if enemy.x <= low:
            enemy.x = low
            enemy.vx = abs(enemy.vx)
        elif enemy.x >= high:
            enemy.x = high
            enemy.vx = -abs(enemy.vx)
        enemy.facing = 1 if enemy.vx >= 0 else -1
        enemy.phase += dt * 2.4
        enemy.vy = math.cos(enemy.phase) * FLYER_BOB * 2.4
        enemy.y = enemy.base_y + math.sin(enemy.phase) * FLYER_BOB
        return

    if enemy.on_ground:
        probe_x = enemy.right + 2.0 if enemy.vx > 0 else enemy.left - 2.0
        probe_y = enemy.bottom + 4.0
        if not _point_in_solids(probe_x, probe_y, solids):
            enemy.vx = -enemy.vx

    enemy.x += enemy.vx * dt
    for solid in solids:
        if _overlaps(enemy, solid):
            if enemy.vx > 0:
                enemy.x = getattr(solid, "left") - enemy.width
            else:
                enemy.x = getattr(solid, "right")
            enemy.vx = -enemy.vx
    enemy.facing = 1 if enemy.vx >= 0 else -1

    enemy.vy = min(enemy.vy + physics.gravity * dt, physics.max_fall_speed)
    enemy.on_ground = False
    enemy.y += enemy.vy * dt
    for solid in solids:
        if _overlaps(enemy, solid):
            if enemy.vy > 0:
                enemy.y = getattr(solid, "top") - enemy.height
                enemy.on_ground = True
            else:
                enemy.y = getattr(solid, "bottom")
            enemy.vy = 0.0
