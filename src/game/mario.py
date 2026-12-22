from __future__ import annotations

from dataclasses import dataclass


PLAYER_FORM_SIZES: dict[str, tuple[int, int]] = {
    "small": (32, 40),
    "big": (32, 56),
    "fire": (32, 56),
}


@dataclass
class Player:
    x: float
    y: float
    width: int
    height: int
    vx: float = 0.0
    vy: float = 0.0
    on_ground: bool = False
    alive: bool = True
    form: str = "small"
    facing: int = 1
    invulnerable: float = 0.0
    hurt_timer: float = 0.0
    attack_cooldown: float = 0.0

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

    def reset(self, x: float, y: float) -> None:
        self.x = x
        self.y = y
        self.vx = 0.0
        self.vy = 0.0
        self.on_ground = False
        self.alive = True
        self.form = "small"
        self.width, self.height = PLAYER_FORM_SIZES["small"]
        self.facing = 1
        self.invulnerable = 0.0
        self.hurt_timer = 0.0
        self.attack_cooldown = 0.0

    def set_form(self, form: str) -> None:
        if form not in PLAYER_FORM_SIZES:
            raise ValueError(f"unknown player form: {form}")
        bottom = self.bottom
        self.form = form
        self.width, self.height = PLAYER_FORM_SIZES[form]
        self.y = bottom - self.height
