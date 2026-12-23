from __future__ import annotations

from game.config import load_config
from game.environment import Environment
from game.level import Level
from game.observation import (
    ABSENT_DISTANCE,
    OBSERVATION_NAMES,
    OBSERVATION_SIZE,
    PLAYER_STATE_VALUES,
    extract_features,
    normalize_features,
    observe,
)
from game.physics import Action
from game.platform import Platform


def make_level(**overrides) -> Level:
    defaults = dict(
        width=1000.0,
        height=540.0,
        ground_top=460.0,
        death_y=640.0,
        finish_x=900.0,
        spawn_x=60.0,
        platforms=[Platform(0.0, 460.0, 1000.0, 80.0, kind="ground")],
        obstacles=[],
        holes=[],
        enemy_spawns=[],
    )
    defaults.update(overrides)
    return Level(**defaults)


def make_env(**overrides):
    config = load_config()
    return Environment(config, level=make_level(**overrides))


def test_observation_has_fourteen_fixed_ordered_entries():
    env = make_env()
    vector = observe(env)

    assert OBSERVATION_SIZE == 14
    assert len(OBSERVATION_NAMES) == 14
    assert len(vector) == 14
    assert OBSERVATION_NAMES == (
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


def test_observation_positions_are_normalized_from_player_state():
    env = make_env()
    vector = observe(env)

    assert vector[0] == env.player.x / env.level.width
    assert vector[1] == env.player.y / env.level.height
    assert vector[2] == 0.0
    assert vector[3] == 0.0
    assert vector[4] == 1.0
    assert vector[5] == 0.0
    assert vector[12] == (env.level.finish_x - env.player.right) / env.level.width
    assert vector[13] == PLAYER_STATE_VALUES["small"]
    assert all(-1.0 <= value <= 1.0 for value in vector)


def test_missing_objects_use_documented_absence_values():
    env = make_env()
    vector = observe(env)

    for index in (6, 7, 8, 10, 11):
        assert vector[index] == ABSENT_DISTANCE
    assert vector[9] == 0.0


def test_gap_obstacle_and_platform_distances_are_normalized():
    level = make_level(
        holes=[(200.0, 240.0)],
        obstacles=[Platform(400.0, 400.0, 40.0, 60.0, kind="obstacle")],
        platforms=[Platform(0.0, 460.0, 1000.0, 80.0, kind="ground"),
                   Platform(380.0, 300.0, 120.0, 20.0, kind="platform")],
    )
    env = Environment(load_config(), level=level)
    lookahead = env.config.observation.lookahead
    right = env.player.right
    vector = observe(env)

    assert vector[6] == (200.0 - right) / lookahead
    assert vector[7] == 40.0 / lookahead
    assert vector[10] == (400.0 - right) / lookahead
    assert vector[11] == (380.0 - right) / lookahead


def test_enemy_distance_and_vertical_difference_are_normalized():
    env = make_env(enemy_spawns=[{"kind": "walker", "x": 300.0}])
    lookahead = env.config.observation.lookahead
    enemy = env.enemies[0]
    vector = observe(env)

    assert vector[8] == (enemy.left - env.player.right) / lookahead
    expected_vertical = (
        (enemy.top + enemy.bottom) / 2.0
        - (env.player.top + env.player.bottom) / 2.0
    ) / env.level.height
    assert abs(vector[9] - expected_vertical) < 1e-9


def test_velocity_and_running_flags_follow_physics_limits():
    env = make_env()
    env.player.vx = env.config.physics.run_max_speed
    env.player.vy = env.config.physics.max_fall_speed
    env.player.on_ground = False
    vector = observe(env)

    assert vector[2] == 1.0
    assert vector[3] == 1.0
    assert vector[4] == 0.0
    assert vector[5] == 1.0


def test_player_state_encoding_covers_all_forms_and_death():
    env = make_env()
    expected = {
        "small": PLAYER_STATE_VALUES["small"],
        "big": PLAYER_STATE_VALUES["big"],
        "fire": PLAYER_STATE_VALUES["fire"],
    }
    for form, encoded in expected.items():
        env.player.set_form(form)
        assert observe(env)[13] == encoded
    env.player.alive = False
    assert observe(env)[13] == PLAYER_STATE_VALUES["dead"]
    assert len(set(PLAYER_STATE_VALUES.values())) == 4


def test_observation_is_reproducible_for_same_environment_state():
    first = make_env(enemy_spawns=[{"kind": "walker", "x": 300.0}])
    second = make_env(enemy_spawns=[{"kind": "walker", "x": 300.0}])

    for _ in range(10):
        first.step(Action(right=True, run=True))
        second.step(Action(right=True, run=True))
    assert observe(first) == observe(second)

    first.reset()
    first_vector = observe(first)
    first.reset()
    assert observe(first) == first_vector


def test_extraction_and_normalization_are_separate_steps():
    env = make_env()
    features = extract_features(env)
    assert features.player_x == env.player.x
    assert features.player_x > 1.0 or features.player_x == 0.0

    vector = normalize_features(
        features,
        env.config,
        level_width=env.level.width,
        level_height=env.level.height,
    )
    assert vector == observe(env)
