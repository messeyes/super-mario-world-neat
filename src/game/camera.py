from __future__ import annotations

from game.physics import clamp


class Camera:
    def __init__(self, viewport_width: float, level_width: float):
        self.viewport_width = viewport_width
        self.max_x = max(0.0, level_width - viewport_width)
        self.x = 0.0

    def reset(self) -> None:
        self.x = 0.0

    def update(self, target_center_x: float) -> float:
        self.x = clamp(
            target_center_x - self.viewport_width / 2.0,
            0.0,
            self.max_x,
        )
        return self.x

    def world_to_screen(self, world_x: float) -> float:
        return world_x - self.x
