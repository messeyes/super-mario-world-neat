from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Block:
    kind: str
    x: float
    y: float
    width: int = 20
    height: int = 20
    used: bool = False
    broken: bool = False
    bump_timer: float = 0.0

    def __post_init__(self) -> None:
        if self.kind == "used":
            self.used = True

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
