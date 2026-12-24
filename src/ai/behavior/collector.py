from __future__ import annotations

import math
from typing import Any

from ai.behavior.analysis import analyze_events
from ai.behavior.models import (
    BehaviorThresholds,
    EnemyEvent,
    EpisodeEvent,
    EpisodeBehavior,
    JumpEvent,
    MovementEvent,
    ObstacleEvent,
    coerce_thresholds,
)

_EVENT_PRIORITY = {
    "movement": 0,
    "jump_start": 1,
    "jump_release": 1,
    "jump_landing": 1,
    "obstacle_encounter": 2,
    "enemy_encounter": 3,
    "episode_death": 4,
    "episode_completion": 4,
    "episode_termination": 4,
}


def _number(value, default: float = 0.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    result = float(value)
    return result if math.isfinite(result) else default


class BehaviorCollector:
    def __init__(self, thresholds: BehaviorThresholds | dict | None = None):
        self.thresholds = coerce_thresholds(thresholds)
        self._started = False
        self._events: list[tuple[int, int, int, Any]] = []
        self._order = 0
        self._max_steps = 0
        self._seed = None
        self._start_x = 0.0
        self._start_y = 0.0
        self._timesteps = 0
        self._event_cursor = 0
        self._prev_on_ground = False
        self._prev_player_rect = (0.0, 0.0, 0.0, 0.0)
        self._prev_died = False
        self._prev_completed = False
        self._jump_held = False
        self._active_jump = None
        self._next_jump_id = 1
        self._obstacle_specs = []
        self._seen_obstacles = set()
        self._active_obstacles = {}
        self._enemy_kinds = []
        self._prev_enemies = {}
        self._seen_enemies = set()
        self._active_enemies = {}
        self._death_recorded = False
        self._completion_recorded = False

    def reset(self) -> None:
        self._started = False
        self._events = []
        self._order = 0
        self._active_jump = None
        self._active_obstacles = {}
        self._active_enemies = {}
        self._seen_obstacles = set()
        self._seen_enemies = set()
        self._death_recorded = False
        self._completion_recorded = False

    def _next_order(self) -> int:
        value = self._order
        self._order += 1
        return value

    def _record(self, event, *, order: int | None = None) -> None:
        if order is None:
            order = self._next_order()
        self._events.append(
            (event.step, _EVENT_PRIORITY.get(event.kind, 9), order, event)
        )

    @staticmethod
    def _player_rect(env):
        player = env.player
        x = _number(getattr(player, "x", 0.0))
        y = _number(getattr(player, "y", 0.0))
        width = _number(getattr(player, "width", 0.0))
        height = _number(getattr(player, "height", 0.0))
        return (x, y, x + width, y + height)

    @staticmethod
    def _overlaps(rect_a, rect_b) -> bool:
        return (
            rect_a[0] < rect_b[2]
            and rect_a[2] > rect_b[0]
            and rect_a[1] < rect_b[3]
            and rect_a[3] > rect_b[1]
        )

    @staticmethod
    def _horizontal_gap(rect_a, rect_b) -> float:
        if rect_a[2] < rect_b[0]:
            return rect_b[0] - rect_a[2]
        if rect_b[2] < rect_a[0]:
            return rect_a[0] - rect_b[2]
        return 0.0

    def _bounds(self, entity):
        if hasattr(entity, "left") and hasattr(entity, "right"):
            left = _number(entity.left)
            right = _number(entity.right)
        else:
            left = _number(getattr(entity, "x", 0.0))
            right = left + _number(getattr(entity, "width", 0.0))
        if hasattr(entity, "top") and hasattr(entity, "bottom"):
            top = _number(entity.top)
            bottom = _number(entity.bottom)
        else:
            top = _number(getattr(entity, "y", 0.0))
            bottom = top + _number(getattr(entity, "height", 0.0))
        return (left, top, right, bottom)

    @staticmethod
    def _enemy_rect(enemy):
        left = _number(getattr(enemy, "left", getattr(enemy, "x", 0.0)))
        if hasattr(enemy, "right"):
            right = _number(enemy.right)
        else:
            right = left + _number(getattr(enemy, "width", 0.0))
        top = _number(getattr(enemy, "top", getattr(enemy, "y", 0.0)))
        if hasattr(enemy, "bottom"):
            bottom = _number(enemy.bottom)
        else:
            bottom = top + _number(getattr(enemy, "height", 0.0))
        return (left, top, right, bottom)

    def _is_running(self, env, action) -> bool:
        physics = getattr(getattr(env, "config", None), "physics", None)
        if physics is not None and hasattr(physics, "walk_max_speed"):
            return abs(_number(env.player.vx)) > _number(physics.walk_max_speed)
        if action is not None:
            return bool(getattr(action, "run", False))
        return False

    def start(self, env, *, max_steps: int, seed: int | None = None) -> None:
        if isinstance(max_steps, bool) or not isinstance(max_steps, int):
            raise TypeError("max_steps must be an int")
        if max_steps <= 0:
            raise ValueError("max_steps must be positive")
        self.reset()
        self._started = True
        self._max_steps = max_steps
        self._seed = seed if seed is not None else getattr(env, "seed", None)
        player = env.player
        self._start_x = _number(getattr(player, "x", 0.0))
        self._start_y = _number(getattr(player, "y", 0.0))
        self._prev_on_ground = bool(getattr(player, "on_ground", False))
        self._prev_player_rect = self._player_rect(env)
        self._prev_died = bool(getattr(env, "is_dead", False))
        self._prev_completed = bool(getattr(env, "is_completed", False))
        environment_events = getattr(env, "events", None)
        self._event_cursor = (
            len(environment_events)
            if isinstance(environment_events, list)
            else 0
        )
        self._jump_held = False
        self._prepare_level(env)
        self._snapshot_enemies(env)

    begin = start

    def _prepare_level(self, env) -> None:
        level = getattr(env, "level", None)
        obstacles = list(getattr(level, "obstacles", ()) or ())
        holes = list(getattr(level, "holes", ()) or ())
        ground_top = _number(getattr(level, "ground_top", 0.0))
        specs = []
        for index, obstacle in enumerate(obstacles):
            left, top, right, bottom = self._bounds(obstacle)
            specs.append(
                {
                    "id": f"obstacle-{index}",
                    "kind": str(getattr(obstacle, "kind", "obstacle")),
                    "rect": (left, top, right, bottom),
                    "is_gap": False,
                    "ground_top": ground_top,
                }
            )
        for index, hole in enumerate(holes):
            if isinstance(hole, (tuple, list)) and len(hole) >= 2:
                left, right = _number(hole[0]), _number(hole[1])
            else:
                left = _number(getattr(hole, "start", getattr(hole, "x", 0.0)))
                right = _number(
                    getattr(hole, "end", left + _number(getattr(hole, "width", 0.0)))
                )
            specs.append(
                {
                    "id": f"gap-{index}",
                    "kind": "gap",
                    "rect": (left, ground_top, right, ground_top),
                    "is_gap": True,
                    "ground_top": ground_top,
                }
            )
        self._obstacle_specs = specs

    def _enemy_snapshots(self, env):
        enemies = list(getattr(env, "enemies", ()) or ())
        snapshots = []
        for index, enemy in enumerate(enemies):
            snapshots.append(
                {
                    "id": f"enemy-{index}",
                    "kind": str(getattr(enemy, "kind", "enemy")),
                    "alive": bool(getattr(enemy, "alive", True)),
                    "rect": self._enemy_rect(enemy),
                }
            )
        return snapshots

    def _snapshot_enemies(self, env) -> None:
        snapshots = self._enemy_snapshots(env)
        self._enemy_kinds = [item["kind"] for item in snapshots]
        self._prev_enemies = {item["id"]: item for item in snapshots}

    def _new_environment_events(self, env) -> list[str]:
        environment_events = getattr(env, "events", None)
        if not isinstance(environment_events, list):
            return []
        if len(environment_events) < self._event_cursor:
            self._event_cursor = 0
        new_events = list(environment_events[self._event_cursor :])
        self._event_cursor = len(environment_events)
        return [str(item) for item in new_events]

    def _record_jump_events(self, env, step, x, y, action, new_events) -> None:
        player = env.player
        current_on_ground = bool(getattr(player, "on_ground", False))
        vy = _number(getattr(player, "vy", 0.0))
        emitted_jump = "jump" in new_events
        fallback_jump = (
            action is not None
            and bool(getattr(action, "jump", False))
            and self._prev_on_ground
            and not current_on_ground
            and vy < 0.0
        )
        started = False
        if self._active_jump is None and (emitted_jump or fallback_jump):
            jump_id = self._next_jump_id
            self._next_jump_id += 1
            self._active_jump = {
                "jump_id": jump_id,
                "start_step": step,
                "start_x": x,
                "start_y": y,
                "released": False,
            }
            self._record(
                JumpEvent(
                    kind="jump_start",
                    step=step,
                    x=x,
                    y=y,
                    jump_id=jump_id,
                    start_step=step,
                    start_x=x,
                    start_y=y,
                )
            )
            started = True
        if action is not None:
            jump_pressed = bool(getattr(action, "jump", False))
            if (
                self._active_jump is not None
                and not started
                and self._jump_held
                and not jump_pressed
                and not self._active_jump["released"]
            ):
                active = self._active_jump
                self._active_jump["released"] = True
                self._record(
                    JumpEvent(
                        kind="jump_release",
                        step=step,
                        x=x,
                        y=y,
                        jump_id=active["jump_id"],
                        start_step=active["start_step"],
                        start_x=active["start_x"],
                        start_y=active["start_y"],
                        end_x=x,
                        end_y=y,
                        duration=max(0, step - active["start_step"]),
                        horizontal_displacement=x - active["start_x"],
                    )
                )
            self._jump_held = jump_pressed
        if (
            self._active_jump is not None
            and not self._prev_on_ground
            and current_on_ground
        ):
            active = self._active_jump
            duration = max(0, step - active["start_step"])
            displacement = x - active["start_x"]
            self._record(
                JumpEvent(
                    kind="jump_landing",
                    step=step,
                    x=x,
                    y=y,
                    jump_id=active["jump_id"],
                    start_step=active["start_step"],
                    start_x=active["start_x"],
                    start_y=active["start_y"],
                    end_x=x,
                    end_y=y,
                    duration=duration,
                    horizontal_displacement=displacement,
                )
            )
            self._active_jump = None
        self._prev_on_ground = current_on_ground

    def _obstacle_outcome(self, spec, player_rect) -> tuple[str | None, tuple]:
        left, top, right, bottom = spec["rect"]
        player_x, player_y, player_right, player_bottom = player_rect
        if player_x >= right:
            return "passed", (player_x, player_y)
        if spec["is_gap"]:
            ground = spec["ground_top"]
            horizontally_inside = player_right > left and player_x < right
            if horizontally_inside and player_y > ground + 1.0:
                return "collided", (player_x, player_y)
            return None, (player_x, player_y)
        horizontally_touching = (
            player_right >= left - 0.5
            and player_x < right
            and player_bottom > top + 1.0
            and player_y < bottom
        )
        if horizontally_touching:
            return "collided", (player_x, player_y)
        return None, (player_x, player_y)

    def _record_obstacle_event(
        self,
        spec,
        pending,
        outcome,
        *,
        step,
        resolved_x,
        resolved_y,
    ) -> None:
        self._record(
            ObstacleEvent(
                step=pending["step"],
                x=pending["x"],
                y=pending["y"],
                obstacle_id=spec["id"],
                obstacle_kind=spec["kind"],
                distance=pending["distance"],
                outcome=outcome,
                resolved_step=step if outcome != "unresolved" else None,
                resolved_x=resolved_x if outcome != "unresolved" else None,
                resolved_y=resolved_y if outcome != "unresolved" else None,
            ),
            order=pending["order"],
        )

    def _observe_obstacles(self, env, step, player_rect) -> None:
        x, y = player_rect[0], player_rect[1]
        for spec in self._obstacle_specs:
            spec_id = spec["id"]
            if spec_id in self._seen_obstacles:
                continue
            left, top, right, bottom = spec["rect"]
            if right <= player_rect[0]:
                continue
            distance = max(0.0, left - player_rect[2])
            if distance <= self.thresholds.obstacle_encounter_distance:
                self._seen_obstacles.add(spec_id)
                self._active_obstacles[spec_id] = {
                    "step": step,
                    "x": x,
                    "y": y,
                    "distance": distance,
                    "order": self._next_order(),
                }
        for spec in self._obstacle_specs:
            spec_id = spec["id"]
            pending = self._active_obstacles.get(spec_id)
            if pending is None:
                continue
            outcome, position = self._obstacle_outcome(spec, player_rect)
            if outcome is None:
                continue
            self._record_obstacle_event(
                spec,
                pending,
                outcome,
                step=step,
                resolved_x=position[0],
                resolved_y=position[1],
            )
            del self._active_obstacles[spec_id]

    def _finalize_enemy(
        self,
        pending,
        outcome,
        *,
        step,
        resolved_x,
        resolved_y,
        collision,
        interaction=None,
    ) -> None:
        self._record(
            EnemyEvent(
                step=pending["step"],
                x=pending["x"],
                y=pending["y"],
                enemy_id=pending["id"],
                enemy_kind=pending["kind"],
                distance=pending["distance"],
                relative_vertical=pending["relative_vertical"],
                outcome=outcome,
                collision=collision,
                interaction=interaction,
                resolved_step=step,
                resolved_x=resolved_x,
                resolved_y=resolved_y,
            ),
            order=pending["order"],
        )

    def _discover_enemies(self, env, step, player_rect) -> None:
        for item in self._enemy_snapshots(env):
            enemy_id = item["id"]
            if not item["alive"] or enemy_id in self._seen_enemies:
                continue
            enemy_rect = item["rect"]
            if enemy_rect[2] <= player_rect[0]:
                continue
            distance = self._horizontal_gap(player_rect, enemy_rect)
            if distance <= self.thresholds.enemy_encounter_distance:
                self._seen_enemies.add(enemy_id)
                relative_vertical = (
                    (enemy_rect[1] + enemy_rect[3]) / 2.0
                    - (player_rect[1] + player_rect[3]) / 2.0
                )
                self._active_enemies[enemy_id] = {
                    "id": enemy_id,
                    "kind": item["kind"],
                    "step": step,
                    "x": player_rect[0],
                    "y": player_rect[1],
                    "distance": distance,
                    "relative_vertical": relative_vertical,
                    "order": self._next_order(),
                }

    def _observe_enemies(
        self, env, step, player_rect, previous_player_rect, new_events
    ) -> None:
        snapshots = self._enemy_snapshots(env)
        current_by_id = {item["id"]: item for item in snapshots}
        stomp_seen = "stomp" in new_events
        damage_seen = "hurt" in new_events or "death" in new_events
        for item in snapshots:
            enemy_id = item["id"]
            prev = self._prev_enemies.get(enemy_id)
            if enemy_id in self._seen_enemies:
                continue
            if stomp_seen and prev is not None and prev["alive"] and not item["alive"]:
                if (
                    self._overlaps(previous_player_rect, prev["rect"])
                    or self._overlaps(player_rect, item["rect"])
                    or self._horizontal_gap(previous_player_rect, prev["rect"])
                    <= self.thresholds.enemy_encounter_distance
                ):
                    relative_vertical = (
                        (prev["rect"][1] + prev["rect"][3]) / 2.0
                        - (previous_player_rect[1] + previous_player_rect[3]) / 2.0
                    )
                    self._seen_enemies.add(enemy_id)
                    self._active_enemies[enemy_id] = {
                        "id": enemy_id,
                        "kind": prev["kind"],
                        "step": step,
                        "x": previous_player_rect[0],
                        "y": previous_player_rect[1],
                        "distance": self._horizontal_gap(previous_player_rect, prev["rect"]),
                        "relative_vertical": relative_vertical,
                        "order": self._next_order(),
                    }
        self._discover_enemies(env, step, player_rect)

        for item in snapshots:
            enemy_id = item["id"]
            pending = self._active_enemies.get(enemy_id)
            if pending is None:
                continue
            current = item
            prev = self._prev_enemies.get(enemy_id, current)
            overlap_now = self._overlaps(player_rect, current["rect"])
            overlap_prev = self._overlaps(previous_player_rect, prev["rect"])
            gap_now = self._horizontal_gap(player_rect, current["rect"])
            gap_prev = self._horizontal_gap(previous_player_rect, prev["rect"])
            proximity = overlap_now or overlap_prev
            if (
                stomp_seen
                and prev["alive"]
                and not current["alive"]
                and proximity
            ):
                self._finalize_enemy(
                    pending,
                    "stomp",
                    step=step,
                    resolved_x=player_rect[0],
                    resolved_y=player_rect[1],
                    collision=True,
                    interaction="stomp",
                )
                del self._active_enemies[enemy_id]
            elif damage_seen and proximity:
                interaction = "hurt" if "hurt" in new_events else "death"
                self._finalize_enemy(
                    pending,
                    "damage",
                    step=step,
                    resolved_x=player_rect[0],
                    resolved_y=player_rect[1],
                    collision=True,
                    interaction=interaction,
                )
                del self._active_enemies[enemy_id]
            elif (
                stomp_seen
                and prev["alive"]
                and not current["alive"]
                and "hurt" not in new_events
                and "death" not in new_events
            ):
                self._finalize_enemy(
                    pending,
                    "other_interaction",
                    step=step,
                    resolved_x=player_rect[0],
                    resolved_y=player_rect[1],
                    collision=False,
                    interaction="stomp",
                )
                del self._active_enemies[enemy_id]
            elif current["alive"] and player_rect[0] >= current["rect"][2]:
                self._finalize_enemy(
                    pending,
                    "no_collision",
                    step=step,
                    resolved_x=player_rect[0],
                    resolved_y=player_rect[1],
                    collision=False,
                )
                del self._active_enemies[enemy_id]
            elif not current["alive"]:
                self._finalize_enemy(
                    pending,
                    "other_interaction",
                    step=step,
                    resolved_x=player_rect[0],
                    resolved_y=player_rect[1],
                    collision=False,
                )
                del self._active_enemies[enemy_id]

    def _record_episode_state(self, env, step, x, y) -> None:
        died = bool(getattr(env, "is_dead", False))
        completed = bool(getattr(env, "is_completed", False))
        if died and not self._prev_died and not self._death_recorded:
            self._death_recorded = True
            self._record(EpisodeEvent(kind="episode_death", step=step, x=x, y=y))
        if (
            completed
            and not self._prev_completed
            and not self._completion_recorded
        ):
            self._completion_recorded = True
            self._record(
                EpisodeEvent(
                    kind="episode_completion",
                    step=step,
                    x=x,
                    y=y,
                    reason="stage_completed",
                )
            )
        self._prev_died = died
        self._prev_completed = completed

    def observe_step(self, env, *, step: int, action=None) -> None:
        if not self._started:
            raise RuntimeError("BehaviorCollector.start must be called first")
        if isinstance(step, bool) or not isinstance(step, int) or step < 1:
            raise ValueError("step must be a positive int")
        player = env.player
        x = _number(getattr(player, "x", 0.0))
        y = _number(getattr(player, "y", 0.0))
        vx = _number(getattr(player, "vx", 0.0))
        vy = _number(getattr(player, "vy", 0.0))
        if abs(vx) <= self.thresholds.idle_velocity_threshold:
            direction = "idle"
        elif vx > 0.0:
            direction = "right"
        else:
            direction = "left"
        self._record(
            MovementEvent(
                step=step,
                x=x,
                y=y,
                vx=vx,
                vy=vy,
                direction=direction,
                grounded=bool(getattr(player, "on_ground", False)),
                running=self._is_running(env, action),
            )
        )
        new_events = self._new_environment_events(env)
        self._record_jump_events(env, step, x, y, action, new_events)
        player_rect = self._player_rect(env)
        previous_player_rect = self._prev_player_rect
        self._observe_obstacles(env, step, player_rect)
        self._observe_enemies(
            env, step, player_rect, previous_player_rect, new_events
        )
        self._record_episode_state(env, step, x, y)
        self._prev_player_rect = player_rect
        self._prev_enemies = {
            item["id"]: item for item in self._enemy_snapshots(env)
        }
        self._timesteps = step

    record_step = observe_step

    def finish(
        self,
        env=None,
        *,
        timesteps: int | None = None,
        died: bool | None = None,
        completed: bool | None = None,
        final_state: str | None = None,
    ) -> EpisodeBehavior:
        if not self._started:
            raise RuntimeError("BehaviorCollector.start must be called first")
        if env is not None:
            player = env.player
            x = _number(getattr(player, "x", 0.0))
            y = _number(getattr(player, "y", 0.0))
            if died is None:
                died = bool(getattr(env, "is_dead", False))
            if completed is None:
                completed = bool(getattr(env, "is_completed", False))
            if final_state is None:
                final_state = str(getattr(getattr(env, "state", None), "value", "playing"))
            step = self._timesteps if timesteps is None else timesteps
            self._record_episode_state(env, step, x, y)
        else:
            player = None
            x = self._start_x
            y = self._start_y
            died = bool(died)
            completed = bool(completed)
            final_state = final_state or "playing"
        if timesteps is None:
            timesteps = self._timesteps
        last_movement = None
        for item in self._events:
            if isinstance(item[3], MovementEvent):
                last_movement = item[3]
        if last_movement is not None:
            x, y = last_movement.x, last_movement.y
        for spec in self._obstacle_specs:
            pending = self._active_obstacles.get(spec["id"])
            if pending is None:
                continue
            self._record_obstacle_event(
                spec,
                pending,
                "unresolved",
                step=timesteps,
                resolved_x=None,
                resolved_y=None,
            )
        self._active_obstacles.clear()
        for pending in list(self._active_enemies.values()):
            self._record(
                EnemyEvent(
                    step=pending["step"],
                    x=pending["x"],
                    y=pending["y"],
                    enemy_id=pending["id"],
                    enemy_kind=pending["kind"],
                    distance=pending["distance"],
                    relative_vertical=pending["relative_vertical"],
                    outcome="unresolved",
                    collision=False,
                    interaction=None,
                    resolved_step=None,
                    resolved_x=None,
                    resolved_y=None,
                ),
                order=pending["order"],
            )
        self._active_enemies.clear()
        if died:
            reason = "death"
        elif completed:
            reason = "completion"
        elif timesteps >= self._max_steps:
            reason = "max_steps"
        else:
            reason = "terminated"
        if not any(
            isinstance(item[3], EpisodeEvent)
            and item[3].kind == "episode_termination"
            for item in self._events
        ):
            self._record(
                EpisodeEvent(
                    kind="episode_termination",
                    step=timesteps,
                    x=x,
                    y=y,
                    reason=reason,
                )
            )
        ordered = [
            item[3]
            for item in sorted(
                self._events, key=lambda item: (item[0], item[1], item[2])
            )
        ]
        return analyze_events(
            ordered,
            start_x=self._start_x,
            start_y=self._start_y,
            end_x=x,
            end_y=y,
            timesteps=timesteps,
            max_steps=self._max_steps,
            seed=self._seed,
            died=bool(died),
            completed=bool(completed),
            final_state=final_state,
            thresholds=self.thresholds,
        )
