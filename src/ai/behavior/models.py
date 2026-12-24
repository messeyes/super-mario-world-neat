from __future__ import annotations

import math
from dataclasses import dataclass, field, fields
from typing import Mapping

BEHAVIOR_SCHEMA_VERSION = 1
EVENT_KINDS = (
    "movement",
    "jump_start",
    "jump_release",
    "jump_landing",
    "obstacle_encounter",
    "enemy_encounter",
    "episode_death",
    "episode_completion",
    "episode_termination",
)
PATTERN_IDS = (
    "IDLE",
    "BACKTRACKING",
    "REPETITIVE_JUMPING",
    "UNNECESSARY_JUMPING",
    "PROGRESSIVE_MOVEMENT",
)


class BehaviorValidationError(ValueError):
    pass


@dataclass(frozen=True)
class BehaviorThresholds:
    idle_velocity_threshold: float = 0.01
    obstacle_encounter_distance: float = 80.0
    enemy_encounter_distance: float = 64.0
    idle_min_steps: int = 30
    idle_min_fraction: float = 0.5
    backtracking_min_backward_steps: int = 10
    backtracking_min_backward_fraction: float = 0.25
    backtracking_max_net_displacement: float = 0.0
    repetitive_jump_min_jumps: int = 4
    repetitive_jump_window_steps: int = 100
    unnecessary_jump_min_jumps: int = 3
    unnecessary_jump_max_horizontal_displacement: float = 8.0
    unnecessary_jump_context_steps: int = 30
    progressive_min_steps: int = 20
    progressive_min_displacement: float = 50.0
    progressive_min_forward_fraction: float = 0.5

    def __post_init__(self):
        integer_fields = {
            "idle_min_steps",
            "backtracking_min_backward_steps",
            "repetitive_jump_min_jumps",
            "repetitive_jump_window_steps",
            "unnecessary_jump_min_jumps",
            "unnecessary_jump_context_steps",
            "progressive_min_steps",
        }
        for item in fields(self):
            name = item.name
            value = getattr(self, name)
            if name in integer_fields:
                if isinstance(value, bool) or not isinstance(value, int):
                    raise TypeError(f"{name} must be an int")
                if value <= 0:
                    raise ValueError(f"{name} must be positive")
            else:
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise TypeError(f"{name} must be a number")
                if not math.isfinite(float(value)):
                    raise ValueError(f"{name} must be finite")
            if name.endswith("_fraction") and not 0.0 <= float(value) <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1")
        if self.idle_velocity_threshold < 0.0:
            raise ValueError("idle_velocity_threshold must be non-negative")
        if self.obstacle_encounter_distance < 0.0:
            raise ValueError("obstacle_encounter_distance must be non-negative")
        if self.enemy_encounter_distance < 0.0:
            raise ValueError("enemy_encounter_distance must be non-negative")
        if self.unnecessary_jump_max_horizontal_displacement < 0.0:
            raise ValueError(
                "unnecessary_jump_max_horizontal_displacement must be non-negative"
            )
        if self.progressive_min_displacement < 0.0:
            raise ValueError("progressive_min_displacement must be non-negative")


def coerce_thresholds(value=None) -> BehaviorThresholds:
    if value is None:
        return BehaviorThresholds()
    if isinstance(value, BehaviorThresholds):
        return value
    if isinstance(value, Mapping):
        try:
            return BehaviorThresholds(**dict(value))
        except TypeError as exc:
            raise ValueError(f"invalid behavior thresholds: {exc}") from exc
    raise TypeError(
        "behavior thresholds must be BehaviorThresholds, a mapping, or None"
    )


@dataclass(frozen=True)
class MovementEvent:
    step: int
    x: float
    y: float
    vx: float
    vy: float
    direction: str
    grounded: bool
    running: bool
    kind: str = field(default="movement", init=False)


@dataclass(frozen=True)
class JumpEvent:
    kind: str
    step: int
    x: float
    y: float
    jump_id: int
    start_step: int | None = None
    start_x: float | None = None
    start_y: float | None = None
    end_x: float | None = None
    end_y: float | None = None
    duration: int | None = None
    horizontal_displacement: float | None = None


@dataclass(frozen=True)
class ObstacleEvent:
    step: int
    x: float
    y: float
    obstacle_id: str
    obstacle_kind: str
    distance: float
    outcome: str
    resolved_step: int | None = None
    resolved_x: float | None = None
    resolved_y: float | None = None
    kind: str = field(default="obstacle_encounter", init=False)


@dataclass(frozen=True)
class EnemyEvent:
    step: int
    x: float
    y: float
    enemy_id: str
    enemy_kind: str
    distance: float
    relative_vertical: float
    outcome: str
    collision: bool
    interaction: str | None = None
    resolved_step: int | None = None
    resolved_x: float | None = None
    resolved_y: float | None = None
    kind: str = field(default="enemy_encounter", init=False)


@dataclass(frozen=True)
class EpisodeEvent:
    kind: str
    step: int
    x: float
    y: float
    reason: str | None = None


BehaviorEvent = MovementEvent | JumpEvent | ObstacleEvent | EnemyEvent | EpisodeEvent


@dataclass(frozen=True)
class MovementMetrics:
    sample_count: int
    total_horizontal_displacement: float
    total_distance_traveled: float
    average_horizontal_velocity: float | None
    maximum_horizontal_velocity: float | None
    time_moving: int
    time_idle: int
    time_moving_backward: int
    grounded_steps: int
    running_steps: int
    movement_efficiency: float | None


@dataclass(frozen=True)
class JumpMetrics:
    jumps: int
    landed_jumps: int
    unlanded_jumps: int
    average_jump_duration: float | None
    average_horizontal_displacement_per_jump: float | None
    maximum_jump_duration: int | None
    jump_releases: int
    jumps_ending_in_death: int
    jumps_ending_in_termination: int
    jump_frequency: float | None

    @property
    def jump_count(self) -> int:
        return self.jumps


@dataclass(frozen=True)
class ObstacleMetrics:
    encounters: int
    passed: int
    collisions: int
    unresolved: int
    pass_rate: float | None
    collision_rate: float | None
    minimum_encounter_distance: float | None
    average_encounter_distance: float | None
    maximum_encounter_distance: float | None


@dataclass(frozen=True)
class EnemyMetrics:
    encounters: int
    confirmed_collisions: int
    confirmed_avoidances: int | None
    minimum_encounter_distance: float | None
    average_encounter_distance: float | None
    stomps: int
    damage_collisions: int
    no_collision_encounters: int
    other_interactions: int
    unresolved: int


@dataclass(frozen=True)
class BehaviorPattern:
    identifier: str
    start_step: int | None
    end_step: int | None
    metrics: dict
    explanation: str


@dataclass(frozen=True)
class EpisodeBehavior:
    schema_version: int
    seed: int | None
    max_steps: int
    timesteps: int
    died: bool
    completed: bool
    final_state: str
    start_x: float
    start_y: float
    end_x: float
    end_y: float
    events: tuple[BehaviorEvent, ...]
    movement: MovementMetrics
    jumps: JumpMetrics
    obstacles: ObstacleMetrics
    enemies: EnemyMetrics
    patterns: tuple[BehaviorPattern, ...]


def _serialize_value(value):
    if isinstance(value, dict):
        return {str(key): _serialize_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_serialize_value(item) for item in value]
    return value


def event_to_dict(event: BehaviorEvent) -> dict:
    return {
        item.name: _serialize_value(getattr(event, item.name))
        for item in fields(event)
    }


def _invalid(message: str):
    raise BehaviorValidationError(f"invalid behavior data: {message}")


def _require_int(value, name: str, *, minimum: int | None = None, optional=False):
    if value is None and optional:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        _invalid(f"{name} must be an int")
    if minimum is not None and value < minimum:
        _invalid(f"{name} must be >= {minimum}")
    return value


def _require_number(value, name: str, *, optional=False):
    if value is None and optional:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _invalid(f"{name} must be a number")
    result = float(value)
    if not math.isfinite(result):
        _invalid(f"{name} must be finite")
    return result


def _require_bool(value, name: str, *, optional=False):
    if value is None and optional:
        return None
    if not isinstance(value, bool):
        _invalid(f"{name} must be a boolean")
    return value


def _require_str(value, name: str, *, optional=False):
    if value is None and optional:
        return None
    if not isinstance(value, str):
        _invalid(f"{name} must be a string")
    return value


def event_from_dict(data) -> BehaviorEvent:
    if not isinstance(data, dict):
        _invalid("event must be an object")
    kind = data.get("kind")
    if kind not in EVENT_KINDS:
        _invalid(f"unsupported event kind: {kind!r}")
    step = _require_int(data.get("step"), "event.step", minimum=0)
    if kind == "movement":
        direction = _require_str(data.get("direction"), "movement.direction")
        if direction not in ("left", "right", "idle"):
            _invalid("movement.direction must be left, right, or idle")
        return MovementEvent(
            step=step,
            x=_require_number(data.get("x"), "movement.x"),
            y=_require_number(data.get("y"), "movement.y"),
            vx=_require_number(data.get("vx"), "movement.vx"),
            vy=_require_number(data.get("vy"), "movement.vy"),
            direction=direction,
            grounded=_require_bool(data.get("grounded"), "movement.grounded"),
            running=_require_bool(data.get("running"), "movement.running"),
        )
    if kind in ("jump_start", "jump_release", "jump_landing"):
        return JumpEvent(
            kind=kind,
            step=step,
            x=_require_number(data.get("x"), "jump.x"),
            y=_require_number(data.get("y"), "jump.y"),
            jump_id=_require_int(data.get("jump_id"), "jump.jump_id", minimum=1),
            start_step=_require_int(
                data.get("start_step"), "jump.start_step", minimum=0, optional=True
            ),
            start_x=_require_number(
                data.get("start_x"), "jump.start_x", optional=True
            ),
            start_y=_require_number(
                data.get("start_y"), "jump.start_y", optional=True
            ),
            end_x=_require_number(data.get("end_x"), "jump.end_x", optional=True),
            end_y=_require_number(data.get("end_y"), "jump.end_y", optional=True),
            duration=_require_int(
                data.get("duration"), "jump.duration", minimum=0, optional=True
            ),
            horizontal_displacement=_require_number(
                data.get("horizontal_displacement"),
                "jump.horizontal_displacement",
                optional=True,
            ),
        )
    if kind == "obstacle_encounter":
        outcome = _require_str(data.get("outcome"), "obstacle.outcome")
        if outcome not in ("passed", "collided", "unresolved"):
            _invalid(f"unsupported obstacle outcome: {outcome!r}")
        return ObstacleEvent(
            step=step,
            x=_require_number(data.get("x"), "obstacle.x"),
            y=_require_number(data.get("y"), "obstacle.y"),
            obstacle_id=_require_str(data.get("obstacle_id"), "obstacle.obstacle_id"),
            obstacle_kind=_require_str(
                data.get("obstacle_kind"), "obstacle.obstacle_kind"
            ),
            distance=_require_number(data.get("distance"), "obstacle.distance"),
            outcome=outcome,
            resolved_step=_require_int(
                data.get("resolved_step"),
                "obstacle.resolved_step",
                minimum=0,
                optional=True,
            ),
            resolved_x=_require_number(
                data.get("resolved_x"), "obstacle.resolved_x", optional=True
            ),
            resolved_y=_require_number(
                data.get("resolved_y"), "obstacle.resolved_y", optional=True
            ),
        )
    if kind == "enemy_encounter":
        outcome = _require_str(data.get("outcome"), "enemy.outcome")
        if outcome not in (
            "stomp",
            "damage",
            "no_collision",
            "other_interaction",
            "unresolved",
        ):
            _invalid(f"unsupported enemy outcome: {outcome!r}")
        interaction = _require_str(
            data.get("interaction"), "enemy.interaction", optional=True
        )
        if interaction is not None and interaction not in ("stomp", "hurt", "death"):
            _invalid(f"unsupported enemy interaction: {interaction!r}")
        return EnemyEvent(
            step=step,
            x=_require_number(data.get("x"), "enemy.x"),
            y=_require_number(data.get("y"), "enemy.y"),
            enemy_id=_require_str(data.get("enemy_id"), "enemy.enemy_id"),
            enemy_kind=_require_str(data.get("enemy_kind"), "enemy.enemy_kind"),
            distance=_require_number(data.get("distance"), "enemy.distance"),
            relative_vertical=_require_number(
                data.get("relative_vertical"), "enemy.relative_vertical"
            ),
            outcome=outcome,
            collision=_require_bool(data.get("collision"), "enemy.collision"),
            interaction=interaction,
            resolved_step=_require_int(
                data.get("resolved_step"),
                "enemy.resolved_step",
                minimum=0,
                optional=True,
            ),
            resolved_x=_require_number(
                data.get("resolved_x"), "enemy.resolved_x", optional=True
            ),
            resolved_y=_require_number(
                data.get("resolved_y"), "enemy.resolved_y", optional=True
            ),
        )
    reason = _require_str(data.get("reason"), "episode.reason", optional=True)
    return EpisodeEvent(
        kind=kind,
        step=step,
        x=_require_number(data.get("x"), "episode.x"),
        y=_require_number(data.get("y"), "episode.y"),
        reason=reason,
    )


def _metrics_to_dict(metrics) -> dict:
    return {item.name: _serialize_value(getattr(metrics, item.name)) for item in fields(metrics)}


def _movement_metrics_from_dict(data) -> MovementMetrics:
    data = _as_dict(data, "movement metrics")
    return MovementMetrics(
        sample_count=_require_int(data.get("sample_count"), "movement.sample_count", minimum=0),
        total_horizontal_displacement=_require_number(data.get("total_horizontal_displacement"), "movement.total_horizontal_displacement"),
        total_distance_traveled=_require_number(data.get("total_distance_traveled"), "movement.total_distance_traveled"),
        average_horizontal_velocity=_require_number(data.get("average_horizontal_velocity"), "movement.average_horizontal_velocity", optional=True),
        maximum_horizontal_velocity=_require_number(data.get("maximum_horizontal_velocity"), "movement.maximum_horizontal_velocity", optional=True),
        time_moving=_require_int(data.get("time_moving"), "movement.time_moving", minimum=0),
        time_idle=_require_int(data.get("time_idle"), "movement.time_idle", minimum=0),
        time_moving_backward=_require_int(data.get("time_moving_backward"), "movement.time_moving_backward", minimum=0),
        grounded_steps=_require_int(data.get("grounded_steps"), "movement.grounded_steps", minimum=0),
        running_steps=_require_int(data.get("running_steps"), "movement.running_steps", minimum=0),
        movement_efficiency=_require_number(data.get("movement_efficiency"), "movement.movement_efficiency", optional=True),
    )


def _jump_metrics_from_dict(data) -> JumpMetrics:
    data = _as_dict(data, "jump metrics")
    return JumpMetrics(
        jumps=_require_int(data.get("jumps"), "jump.jumps", minimum=0),
        landed_jumps=_require_int(data.get("landed_jumps"), "jump.landed_jumps", minimum=0),
        unlanded_jumps=_require_int(data.get("unlanded_jumps"), "jump.unlanded_jumps", minimum=0),
        average_jump_duration=_require_number(data.get("average_jump_duration"), "jump.average_jump_duration", optional=True),
        average_horizontal_displacement_per_jump=_require_number(data.get("average_horizontal_displacement_per_jump"), "jump.average_horizontal_displacement_per_jump", optional=True),
        maximum_jump_duration=_require_int(data.get("maximum_jump_duration"), "jump.maximum_jump_duration", minimum=0, optional=True),
        jump_releases=_require_int(data.get("jump_releases"), "jump.jump_releases", minimum=0),
        jumps_ending_in_death=_require_int(data.get("jumps_ending_in_death"), "jump.jumps_ending_in_death", minimum=0),
        jumps_ending_in_termination=_require_int(data.get("jumps_ending_in_termination"), "jump.jumps_ending_in_termination", minimum=0),
        jump_frequency=_require_number(data.get("jump_frequency"), "jump.jump_frequency", optional=True),
    )


def _obstacle_metrics_from_dict(data) -> ObstacleMetrics:
    data = _as_dict(data, "obstacle metrics")
    return ObstacleMetrics(
        encounters=_require_int(data.get("encounters"), "obstacle.encounters", minimum=0),
        passed=_require_int(data.get("passed"), "obstacle.passed", minimum=0),
        collisions=_require_int(data.get("collisions"), "obstacle.collisions", minimum=0),
        unresolved=_require_int(data.get("unresolved"), "obstacle.unresolved", minimum=0),
        pass_rate=_require_number(data.get("pass_rate"), "obstacle.pass_rate", optional=True),
        collision_rate=_require_number(data.get("collision_rate"), "obstacle.collision_rate", optional=True),
        minimum_encounter_distance=_require_number(data.get("minimum_encounter_distance"), "obstacle.minimum_encounter_distance", optional=True),
        average_encounter_distance=_require_number(data.get("average_encounter_distance"), "obstacle.average_encounter_distance", optional=True),
        maximum_encounter_distance=_require_number(data.get("maximum_encounter_distance"), "obstacle.maximum_encounter_distance", optional=True),
    )


def _enemy_metrics_from_dict(data) -> EnemyMetrics:
    data = _as_dict(data, "enemy metrics")
    confirmed_avoidances = data.get("confirmed_avoidances")
    if confirmed_avoidances is not None:
        confirmed_avoidances = _require_int(confirmed_avoidances, "enemy.confirmed_avoidances", minimum=0)
    return EnemyMetrics(
        encounters=_require_int(data.get("encounters"), "enemy.encounters", minimum=0),
        confirmed_collisions=_require_int(data.get("confirmed_collisions"), "enemy.confirmed_collisions", minimum=0),
        confirmed_avoidances=confirmed_avoidances,
        minimum_encounter_distance=_require_number(data.get("minimum_encounter_distance"), "enemy.minimum_encounter_distance", optional=True),
        average_encounter_distance=_require_number(data.get("average_encounter_distance"), "enemy.average_encounter_distance", optional=True),
        stomps=_require_int(data.get("stomps"), "enemy.stomps", minimum=0),
        damage_collisions=_require_int(data.get("damage_collisions"), "enemy.damage_collisions", minimum=0),
        no_collision_encounters=_require_int(data.get("no_collision_encounters"), "enemy.no_collision_encounters", minimum=0),
        other_interactions=_require_int(data.get("other_interactions"), "enemy.other_interactions", minimum=0),
        unresolved=_require_int(data.get("unresolved"), "enemy.unresolved", minimum=0),
    )


def _as_dict(value, name: str) -> dict:
    if not isinstance(value, dict):
        _invalid(f"{name} must be an object")
    return value


def _patterns_to_list(patterns) -> list[dict]:
    return [
        {
            "identifier": item.identifier,
            "start_step": item.start_step,
            "end_step": item.end_step,
            "metrics": _serialize_value(item.metrics),
            "explanation": item.explanation,
        }
        for item in patterns
    ]


def _patterns_from_list(data) -> tuple[BehaviorPattern, ...]:
    if not isinstance(data, list):
        _invalid("patterns must be a list")
    result = []
    for raw in data:
        raw = _as_dict(raw, "pattern")
        identifier = _require_str(raw.get("identifier"), "pattern.identifier")
        if identifier not in PATTERN_IDS:
            _invalid(f"unsupported pattern identifier: {identifier!r}")
        metrics = _as_dict(raw.get("metrics"), "pattern.metrics")
        result.append(
            BehaviorPattern(
                identifier=identifier,
                start_step=_require_int(raw.get("start_step"), "pattern.start_step", minimum=0, optional=True),
                end_step=_require_int(raw.get("end_step"), "pattern.end_step", minimum=0, optional=True),
                metrics=dict(metrics),
                explanation=_require_str(raw.get("explanation"), "pattern.explanation"),
            )
        )
    return tuple(result)


def behavior_summary_to_dict(behavior: EpisodeBehavior) -> dict:
    return {
        "schema_version": BEHAVIOR_SCHEMA_VERSION,
        "seed": behavior.seed,
        "max_steps": behavior.max_steps,
        "timesteps": behavior.timesteps,
        "died": behavior.died,
        "completed": behavior.completed,
        "final_state": behavior.final_state,
        "start_x": behavior.start_x,
        "start_y": behavior.start_y,
        "end_x": behavior.end_x,
        "end_y": behavior.end_y,
        "movement": _metrics_to_dict(behavior.movement),
        "jumps": _metrics_to_dict(behavior.jumps),
        "obstacles": _metrics_to_dict(behavior.obstacles),
        "enemies": _metrics_to_dict(behavior.enemies),
        "patterns": _patterns_to_list(behavior.patterns),
    }


def behavior_to_dict(behavior: EpisodeBehavior) -> dict:
    payload = behavior_summary_to_dict(behavior)
    payload["events"] = [event_to_dict(event) for event in behavior.events]
    return payload


def validate_behavior_summary(data, *, require_full: bool = False) -> dict:
    data = _as_dict(data, "behavior")
    version = data.get("schema_version")
    if version != BEHAVIOR_SCHEMA_VERSION:
        raise BehaviorValidationError(
            f"unsupported behavior schema version: {version!r}"
        )
    if "events" in data:
        if not isinstance(data["events"], list):
            _invalid("events must be a list")
    elif require_full:
        _invalid("events are required")
    _movement_metrics_from_dict(data.get("movement"))
    _jump_metrics_from_dict(data.get("jumps"))
    _obstacle_metrics_from_dict(data.get("obstacles"))
    _enemy_metrics_from_dict(data.get("enemies"))
    _patterns_from_list(data.get("patterns"))
    _require_int(data.get("max_steps"), "behavior.max_steps", minimum=1)
    _require_int(data.get("timesteps"), "behavior.timesteps", minimum=0)
    _require_bool(data.get("died"), "behavior.died")
    _require_bool(data.get("completed"), "behavior.completed")
    _require_str(data.get("final_state"), "behavior.final_state")
    _require_number(data.get("start_x"), "behavior.start_x")
    _require_number(data.get("start_y"), "behavior.start_y")
    _require_number(data.get("end_x"), "behavior.end_x")
    _require_number(data.get("end_y"), "behavior.end_y")
    seed = data.get("seed")
    if seed is not None:
        _require_int(seed, "behavior.seed")
    if require_full:
        return {
            "schema_version": BEHAVIOR_SCHEMA_VERSION,
            "seed": seed,
            "max_steps": data["max_steps"],
            "timesteps": data["timesteps"],
            "died": data["died"],
            "completed": data["completed"],
            "final_state": data["final_state"],
            "start_x": float(data["start_x"]),
            "start_y": float(data["start_y"]),
            "end_x": float(data["end_x"]),
            "end_y": float(data["end_y"]),
            "events": [event_to_dict(event_from_dict(item)) for item in data["events"]],
            "movement": _metrics_to_dict(_movement_metrics_from_dict(data["movement"])),
            "jumps": _metrics_to_dict(_jump_metrics_from_dict(data["jumps"])),
            "obstacles": _metrics_to_dict(_obstacle_metrics_from_dict(data["obstacles"])),
            "enemies": _metrics_to_dict(_enemy_metrics_from_dict(data["enemies"])),
            "patterns": _patterns_to_list(_patterns_from_list(data["patterns"])),
        }
    return data


def behavior_from_dict(data) -> EpisodeBehavior:
    data = _as_dict(data, "behavior")
    version = data.get("schema_version")
    if version != BEHAVIOR_SCHEMA_VERSION:
        raise BehaviorValidationError(
            f"unsupported behavior schema version: {version!r}"
        )
    raw_events = data.get("events")
    if not isinstance(raw_events, list):
        _invalid("events must be a list")
    events = tuple(event_from_dict(item) for item in raw_events)
    seed = data.get("seed")
    if seed is not None:
        seed = _require_int(seed, "behavior.seed")
    return EpisodeBehavior(
        schema_version=BEHAVIOR_SCHEMA_VERSION,
        seed=seed,
        max_steps=_require_int(data.get("max_steps"), "behavior.max_steps", minimum=1),
        timesteps=_require_int(data.get("timesteps"), "behavior.timesteps", minimum=0),
        died=_require_bool(data.get("died"), "behavior.died"),
        completed=_require_bool(data.get("completed"), "behavior.completed"),
        final_state=_require_str(data.get("final_state"), "behavior.final_state"),
        start_x=_require_number(data.get("start_x"), "behavior.start_x"),
        start_y=_require_number(data.get("start_y"), "behavior.start_y"),
        end_x=_require_number(data.get("end_x"), "behavior.end_x"),
        end_y=_require_number(data.get("end_y"), "behavior.end_y"),
        events=events,
        movement=_movement_metrics_from_dict(data.get("movement")),
        jumps=_jump_metrics_from_dict(data.get("jumps")),
        obstacles=_obstacle_metrics_from_dict(data.get("obstacles")),
        enemies=_enemy_metrics_from_dict(data.get("enemies")),
        patterns=_patterns_from_list(data.get("patterns")),
    )
