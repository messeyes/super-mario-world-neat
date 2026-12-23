from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from game.config import GameConfig, ObservationConfig, PhysicsConfig
from game.physics import clamp

if TYPE_CHECKING:
    from game.environment import Environment

OBSERVATION_NAMES: tuple[str, ...] = (
    "player_x",
    "player_y",
    "velocity_x",
    "velocity_y",
    "grounded",
    "running",
    "next_gap_distance",
    "next_gap_width",
    "next_enemy_distance",
    "enemy_vertical_difference",
    "next_obstacle_distance",
    "next_platform_distance",
    "goal_distance",
    "player_state",
)
OBSERVATION_SIZE = len(OBSERVATION_NAMES)

ABSENT_DISTANCE = -1.0
ABSENT_VERTICAL_DIFFERENCE = 0.0
PLAYER_STATE_VALUES: dict[str, float] = {
    "dead": 0.0,
    "small": 1.0 / 3.0,
    "big": 2.0 / 3.0,
    "fire": 1.0,
}


@dataclass(frozen=True)
class ObservationFeatures:
    player_x: float
    player_y: float
    velocity_x: float
    velocity_y: float
    grounded: bool
    running: bool
    next_gap_distance: float | None
    next_gap_width: float | None
    next_enemy_distance: float | None
    enemy_vertical_difference: float | None
    next_obstacle_distance: float | None
    next_platform_distance: float | None
    goal_distance: float
    player_state: str


def _center_y(entity: object) -> float:
    return (getattr(entity, "top") + getattr(entity, "bottom")) / 2.0


def extract_features(env: Environment) -> ObservationFeatures:
    player = env.player
    level = env.level
    physics = env.config.physics
    lookahead = float(env.config.observation.lookahead)

    gap: tuple[float, float] | None = None
    for start, end in level.holes:
        if end <= player.right:
            continue
        distance = max(0.0, start - player.right)
        if distance <= lookahead and (gap is None or distance < gap[0]):
            gap = (distance, end - start)

    enemy = None
    enemy_distance: float | None = None
    for candidate in env.enemies:
        if not candidate.alive or candidate.center_x < player.center_x:
            continue
        distance = max(0.0, candidate.left - player.right)
        if distance <= lookahead and (
            enemy_distance is None or distance < enemy_distance
        ):
            enemy = candidate
            enemy_distance = distance

    obstacle_distance: float | None = None
    for obstacle in level.obstacles:
        if obstacle.right <= player.right:
            continue
        distance = max(0.0, obstacle.left - player.right)
        if distance <= lookahead and (
            obstacle_distance is None or distance < obstacle_distance
        ):
            obstacle_distance = distance

    platform_distance: float | None = None
    for platform in level.platforms:
        if platform.kind != "platform" or platform.right <= player.right:
            continue
        distance = max(0.0, platform.left - player.right)
        if distance <= lookahead and (
            platform_distance is None or distance <= platform_distance
        ):
            platform_distance = distance

    if not player.alive:
        player_state = "dead"
    else:
        player_state = player.form

    return ObservationFeatures(
        player_x=float(player.x),
        player_y=float(player.y),
        velocity_x=float(player.vx),
        velocity_y=float(player.vy),
        grounded=bool(player.on_ground),
        running=abs(player.vx) > physics.walk_max_speed,
        next_gap_distance=None if gap is None else gap[0],
        next_gap_width=None if gap is None else gap[1],
        next_enemy_distance=enemy_distance,
        enemy_vertical_difference=(
            None if enemy is None else _center_y(enemy) - _center_y(player)
        ),
        next_obstacle_distance=obstacle_distance,
        next_platform_distance=platform_distance,
        goal_distance=max(0.0, float(level.finish_x) - player.right),
        player_state=player_state,
    )


def _normalize_distance(value: float | None, lookahead: float) -> float:
    if value is None:
        return ABSENT_DISTANCE
    return clamp(float(value) / lookahead, 0.0, 1.0)


def normalize_features(
    features: ObservationFeatures,
    config: GameConfig,
    *,
    level_width: float,
    level_height: float,
) -> tuple[float, ...]:
    physics: PhysicsConfig = config.physics
    observation: ObservationConfig = config.observation
    lookahead = float(observation.lookahead)
    if lookahead <= 0.0:
        raise ValueError("observation.lookahead must be positive")
    width = max(1.0, float(level_width))
    height = max(1.0, float(level_height))
    if physics.run_max_speed <= 0.0 or physics.max_fall_speed <= 0.0:
        raise ValueError("physics speed limits must be positive")
    if features.player_state not in PLAYER_STATE_VALUES:
        raise ValueError(f"unknown player state: {features.player_state}")

    vertical_difference = ABSENT_VERTICAL_DIFFERENCE
    if features.enemy_vertical_difference is not None:
        vertical_difference = clamp(
            float(features.enemy_vertical_difference) / height, -1.0, 1.0
        )

    vector = (
        clamp(float(features.player_x) / width, 0.0, 1.0),
        clamp(float(features.player_y) / height, 0.0, 1.0),
        clamp(float(features.velocity_x) / physics.run_max_speed, -1.0, 1.0),
        clamp(float(features.velocity_y) / physics.max_fall_speed, -1.0, 1.0),
        1.0 if features.grounded else 0.0,
        1.0 if features.running else 0.0,
        _normalize_distance(features.next_gap_distance, lookahead),
        _normalize_distance(features.next_gap_width, lookahead),
        _normalize_distance(features.next_enemy_distance, lookahead),
        vertical_difference,
        _normalize_distance(features.next_obstacle_distance, lookahead),
        _normalize_distance(features.next_platform_distance, lookahead),
        clamp(float(features.goal_distance) / width, 0.0, 1.0),
        PLAYER_STATE_VALUES[features.player_state],
    )
    return vector


def observe(env: Environment) -> tuple[float, ...]:
    features = extract_features(env)
    return normalize_features(
        features,
        env.config,
        level_width=env.level.width,
        level_height=env.level.height,
    )
