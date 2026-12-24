from __future__ import annotations

import math
from dataclasses import dataclass

from ai.behavior.models import (
    BehaviorValidationError,
    EpisodeBehavior,
    event_to_dict,
)
from ai.behavior.reader import validate_event_order

DEFAULT_PLAYBACK_SPEEDS = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
DEFAULT_BASE_STEPS_PER_SECOND = 30.0


@dataclass(frozen=True)
class ReplayMarker:
    index: int
    kind: str
    step: int
    label: str
    event: object


def _marker_label(event) -> str:
    kind = event.kind
    if kind == "jump_start":
        return "JUMP START"
    if kind == "jump_release":
        return "JUMP RELEASE"
    if kind == "jump_landing":
        return "JUMP LANDING"
    if kind == "obstacle_encounter":
        return f"OBSTACLE {str(event.outcome).upper()}"
    if kind == "enemy_encounter":
        return f"ENEMY {str(event.outcome).upper()}"
    if kind == "episode_death":
        return "DEATH"
    if kind == "episode_completion":
        return "STAGE COMPLETE"
    if kind == "episode_termination":
        reason = f" ({event.reason})" if event.reason else ""
        return f"TERMINATED{reason}"
    return str(kind).upper()


class EpisodeReplay:
    def __init__(
        self,
        behavior: EpisodeBehavior,
        *,
        base_steps_per_second: float = DEFAULT_BASE_STEPS_PER_SECOND,
    ):
        if not isinstance(behavior, EpisodeBehavior):
            raise TypeError("behavior must be an EpisodeBehavior")
        validate_event_order(behavior.events)
        if isinstance(base_steps_per_second, bool) or not isinstance(
            base_steps_per_second, (int, float)
        ):
            raise TypeError("base_steps_per_second must be a number")
        if not math.isfinite(float(base_steps_per_second)) or base_steps_per_second <= 0:
            raise ValueError("base_steps_per_second must be finite and positive")
        self.behavior = behavior
        self.total_steps = int(behavior.timesteps)
        if self.total_steps < 0:
            raise ValueError("behavior timesteps must be non-negative")
        self.base_steps_per_second = float(base_steps_per_second)
        self.speeds = DEFAULT_PLAYBACK_SPEEDS
        self.speed_index = 2
        self.speed = 1.0
        self.current_step = 0
        self.playing = False
        self.selected_event_index: int | None = None
        self._accumulator = 0.0
        self._movement_by_step = {}
        self._positions_by_step = {}
        samples = []
        markers = []
        for event in behavior.events:
            if event.kind == "movement":
                self._movement_by_step[event.step] = event
                self._positions_by_step[event.step] = (float(event.x), float(event.y))
                samples.append(event)
            else:
                markers.append(
                    ReplayMarker(
                        index=len(markers),
                        kind=event.kind,
                        step=int(event.step),
                        label=_marker_label(event),
                        event=event,
                    )
                )
        self.samples = tuple(samples)
        self.markers = tuple(markers)
        self.trajectory = (
            ((0, float(behavior.start_x), float(behavior.start_y)),)
            + tuple(
                (int(event.step), float(event.x), float(event.y))
                for event in self.samples
            )
        )
        self.velocity_series = tuple(
            (int(event.step), float(event.vx), float(event.vy))
            for event in self.samples
        )
        self.events_by_step: dict[int, tuple] = {}
        for event in behavior.events:
            self.events_by_step[event.step] = (
                *self.events_by_step.get(event.step, ()),
                event,
            )

    @property
    def progress(self) -> float | None:
        if self.total_steps <= 0:
            return None
        return self.current_step / self.total_steps

    @property
    def selected_marker(self) -> ReplayMarker | None:
        for marker in self.markers:
            if marker.step == self.current_step:
                return marker
        return None

    def play(self) -> None:
        if self.total_steps <= 0:
            self.playing = False
            return
        if self.current_step >= self.total_steps:
            self.current_step = 0
            self._accumulator = 0.0
        self.playing = True

    def pause(self) -> None:
        self.playing = False

    def toggle_play(self) -> bool:
        if self.playing:
            self.pause()
        else:
            self.play()
        return self.playing

    def restart(self) -> None:
        self.current_step = 0
        self.playing = False
        self.selected_event_index: int | None = None
        self._accumulator = 0.0

    def _clamp_step(self, step: int) -> int:
        return min(self.total_steps, max(0, int(step)))

    def seek(self, step: int) -> int:
        if isinstance(step, bool) or not isinstance(step, int):
            raise TypeError("step must be an int")
        self.current_step = self._clamp_step(step)
        self.selected_event_index = None
        if self.current_step >= self.total_steps:
            self.playing = False
        return self.current_step

    def step_forward(self, count: int = 1) -> int:
        if isinstance(count, bool) or not isinstance(count, int):
            raise TypeError("count must be an int")
        if count < 0:
            raise ValueError("count must be non-negative")
        self.playing = False
        self._accumulator = 0.0
        self.current_step = self._clamp_step(self.current_step + count)
        self.selected_event_index = None
        return self.current_step

    def step_backward(self, count: int = 1) -> int:
        if isinstance(count, bool) or not isinstance(count, int):
            raise TypeError("count must be an int")
        if count < 0:
            raise ValueError("count must be non-negative")
        self.playing = False
        self._accumulator = 0.0
        self.current_step = self._clamp_step(self.current_step - count)
        self.selected_event_index = None
        return self.current_step

    def set_speed(self, speed: float) -> float:
        if isinstance(speed, bool) or not isinstance(speed, (int, float)):
            raise TypeError("speed must be a number")
        value = float(speed)
        if not math.isfinite(value) or value <= 0:
            raise ValueError("speed must be finite and positive")
        self.speed = value
        if value in self.speeds:
            self.speed_index = self.speeds.index(value)
        return self.speed

    def increase_speed(self) -> float:
        greater = [value for value in self.speeds if value > self.speed]
        self.speed = min(greater) if greater else self.speeds[-1]
        self.speed_index = self.speeds.index(self.speed)
        return self.speed

    def decrease_speed(self) -> float:
        lesser = [value for value in self.speeds if value < self.speed]
        self.speed = max(lesser) if lesser else self.speeds[0]
        self.speed_index = self.speeds.index(self.speed)
        return self.speed

    def update(self, elapsed_seconds: float) -> int:
        if isinstance(elapsed_seconds, bool) or not isinstance(
            elapsed_seconds, (int, float)
        ):
            raise TypeError("elapsed_seconds must be a number")
        elapsed = float(elapsed_seconds)
        if not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError("elapsed_seconds must be finite and non-negative")
        if not self.playing or self.total_steps <= 0:
            return self.current_step
        self._accumulator += (
            elapsed * self.base_steps_per_second * self.speed
        )
        whole_steps = int(self._accumulator)
        if whole_steps <= 0:
            return self.current_step
        self._accumulator -= whole_steps
        self.current_step = self._clamp_step(self.current_step + whole_steps)
        if self.current_step >= self.total_steps:
            self.playing = False
            self._accumulator = 0.0
        return self.current_step

    def select_event(self, index: int) -> ReplayMarker:
        if isinstance(index, bool) or not isinstance(index, int):
            raise TypeError("marker index must be an int")
        if index < 0 or index >= len(self.markers):
            raise IndexError(f"marker index out of range: {index}")
        marker = self.markers[index]
        self.playing = False
        self._accumulator = 0.0
        self.current_step = self._clamp_step(marker.step)
        self.selected_event_index = index
        return marker

    def marker_details(self, index: int) -> dict:
        if isinstance(index, bool) or not isinstance(index, int):
            raise TypeError("marker index must be an int")
        if index < 0 or index >= len(self.markers):
            raise IndexError(f"marker index out of range: {index}")
        marker = self.markers[index]
        return {
            "index": marker.index,
            "label": marker.label,
            "kind": marker.kind,
            "step": marker.step,
            "event": event_to_dict(marker.event),
        }

    def position_at(self, step: int) -> dict | None:
        if step == 0:
            return {
                "step": 0,
                "x": float(self.behavior.start_x),
                "y": float(self.behavior.start_y),
                "source": "recorded_start",
                "vx": None,
                "vy": None,
                "direction": None,
                "grounded": None,
                "running": None,
            }
        event = self._movement_by_step.get(step)
        if event is None:
            return None
        return {
            "step": event.step,
            "x": float(event.x),
            "y": float(event.y),
            "source": "recorded_movement",
            "vx": float(event.vx),
            "vy": float(event.vy),
            "direction": event.direction,
            "grounded": bool(event.grounded),
            "running": bool(event.running),
        }

    def current_position(self) -> dict | None:
        return self.position_at(self.current_step)

    def snapshot(self) -> dict:
        return {
            "step": self.current_step,
            "total_steps": self.total_steps,
            "progress": self.progress,
            "playing": self.playing,
            "speed": self.speed,
            "position": self.current_position(),
            "current_events": tuple(self.events_by_step.get(self.current_step, ())),
            "marker_count": len(self.markers),
        }


__all__ = [
    "DEFAULT_PLAYBACK_SPEEDS",
    "EpisodeReplay",
    "ReplayMarker",
]
