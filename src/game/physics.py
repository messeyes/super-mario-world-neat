from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol, Sequence

from game.config import PhysicsConfig
from game.mario import Player


class _Bounds(Protocol):
    @property
    def left(self) -> float: ...

    @property
    def right(self) -> float: ...

    @property
    def top(self) -> float: ...

    @property
    def bottom(self) -> float: ...


@dataclass(frozen=True)
class Action:
    left: bool = False
    right: bool = False
    jump: bool = False
    run: bool = False
    fire: bool = False


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def move_toward(current: float, target: float, max_delta: float) -> float:
    if current < target:
        return min(current + max_delta, target)
    if current > target:
        return max(current - max_delta, target)
    return current


def apply_gravity(player: Player, dt: float, physics: PhysicsConfig) -> None:
    player.vy = min(player.vy + physics.gravity * dt, physics.max_fall_speed)


def apply_horizontal_movement(
    player: Player, action: Action, dt: float, physics: PhysicsConfig
) -> None:
    direction = int(action.right) - int(action.left)
    max_speed = physics.run_max_speed if action.run else physics.walk_max_speed

    if direction != 0:
        player.vx += direction * physics.walk_acceleration * dt
        if abs(player.vx) > max_speed:
            player.vx = math.copysign(max_speed, player.vx)
    else:
        deceleration = (
            physics.ground_deceleration
            if player.on_ground
            else physics.air_deceleration
        )
        player.vx = move_toward(player.vx, 0.0, deceleration * dt)


def jump(player: Player, physics: PhysicsConfig) -> bool:
    if not player.on_ground:
        return False
    player.vy = -physics.jump_speed
    player.on_ground = False
    return True


def overlaps(a: _Bounds, b: _Bounds) -> bool:
    return (
        a.left < b.right
        and a.right > b.left
        and a.top < b.bottom
        and a.bottom > b.top
    )


def move_x(player: Player, solids: Sequence[_Bounds], dx: float) -> None:
    if dx == 0:
        return
    player.x += dx
    for solid in solids:
        if overlaps(player, solid):
            if dx > 0:
                player.x = solid.left - player.width
            else:
                player.x = solid.right
            player.vx = 0.0


def move_y(player: Player, solids: Sequence[_Bounds], dy: float) -> list[_Bounds]:
    player.on_ground = False
    if dy == 0:
        return []
    player.y += dy
    hits = [solid for solid in solids if overlaps(player, solid)]
    if not hits:
        return hits
    if dy > 0:
        landing_top = min(solid.top for solid in hits)
        player.y = landing_top - player.height
        player.vy = 0.0
        player.on_ground = True
    else:
        ceiling_bottom = max(solid.bottom for solid in hits)
        player.y = ceiling_bottom
        player.vy = 0.0
    return hits
