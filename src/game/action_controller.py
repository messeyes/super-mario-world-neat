from __future__ import annotations

import math
from enum import Enum
from typing import Sequence

from game.physics import Action

ACTION_NAMES: tuple[str, ...] = ("right", "left", "jump", "run")
ACTION_COUNT = len(ACTION_NAMES)


class JumpState(Enum):
    RELEASED = "released"
    PRESSED = "pressed"
    HELD = "held"


class ActionController:
    def __init__(self, threshold: float = 0.5):
        threshold = float(threshold)
        if not math.isfinite(threshold):
            raise ValueError("threshold must be finite")
        self.threshold = threshold
        self.jump_state = JumpState.RELEASED

    def reset(self) -> None:
        self.jump_state = JumpState.RELEASED

    def to_action(self, outputs: Sequence[float]) -> Action:
        values = tuple(float(value) for value in outputs)
        if len(values) != ACTION_COUNT:
            raise ValueError(
                f"expected {ACTION_COUNT} outputs, got {len(values)}"
            )
        if not all(math.isfinite(value) for value in values):
            raise ValueError("action outputs must be finite")
        right, left, jump, run = (
            value >= self.threshold for value in values
        )
        if right and left:
            right = False
            left = False
        if jump:
            state = (
                JumpState.HELD
                if self.jump_state is not JumpState.RELEASED
                else JumpState.PRESSED
            )
        else:
            state = JumpState.RELEASED
        self.jump_state = state
        return Action(left=left, right=right, jump=jump, run=run)

    @property
    def jump_pressed(self) -> bool:
        return self.jump_state is JumpState.PRESSED

    @property
    def jump_held(self) -> bool:
        return self.jump_state in (JumpState.PRESSED, JumpState.HELD)
