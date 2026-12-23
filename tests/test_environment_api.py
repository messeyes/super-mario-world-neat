from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from game.environment import Environment, GameState
from game.observation import OBSERVATION_SIZE
from game.physics import Action


def test_reset_restores_initial_episode_state():
    env = Environment()
    env.step(Action(right=True))
    env.score = 900
    env.coins = 4
    env.lives = 1
    env.player.set_form("fire")

    observation = env.reset()

    assert observation["state"] == GameState.PLAYING.value
    assert env.state is GameState.PLAYING
    assert env.time == 0.0
    assert env.score == 0
    assert env.coins == 0
    assert env.lives == env.config.rules.starting_lives
    assert env.player.form == "small"
    assert env.player.alive is True
    assert env.player.x == env.level.spawn_x
    assert env.level_index == 1


def test_seed_is_configurable_and_validated():
    env = Environment(seed=42)
    assert env.seed == 42
    env.reset(seed=7)
    assert env.seed == 7
    env.reset()
    assert env.seed == 7

    for invalid in ("42", 1.5, True):
        with pytest.raises(TypeError):
            Environment(seed=invalid)
        with pytest.raises(TypeError):
            env.reset(seed=invalid)


def test_step_advances_fixed_timestep_and_can_use_custom_dt():
    env = Environment()
    env.step(Action())
    assert abs(env.time - env.config.physics.fixed_timestep) < 1e-12
    env.step(Action(), dt=0.1)
    assert abs(env.time - (env.config.physics.fixed_timestep + 0.1)) < 1e-12


def test_observation_vector_matches_normalized_observation_system():
    env = Environment(seed=1)
    vector = env.get_observation_vector()

    assert isinstance(vector, tuple)
    assert len(vector) == OBSERVATION_SIZE == 14
    assert all(isinstance(value, float) for value in vector)
    assert vector == env.get_observation_vector()


def test_progress_query_reflects_player_position():
    env = Environment()
    start = env.get_progress()
    assert start == 0.0

    env.player.x = (env.level.spawn_x + env.level.finish_x) / 2.0
    middle = env.get_progress()
    assert 0.0 < middle < 1.0
    assert env.get_status()["progress"] == middle

    env.player.x = env.level.finish_x
    assert env.get_progress() == 1.0


def test_death_is_identified_and_respawn_restores_playing():
    env = Environment()
    assert env.is_dead is False

    env.damage()
    assert env.is_dead is True
    assert env.state is GameState.DEAD
    assert env.player.alive is False
    assert env.get_status()["dead"] is True

    for _ in range(100):
        env.step(Action())
        if env.state is GameState.PLAYING:
            break
    assert env.state is GameState.PLAYING
    assert env.is_dead is False
    assert env.player.alive is True
    assert env.lives == env.config.rules.starting_lives - 1


def test_game_over_is_identified_as_dead_and_done():
    env = Environment()
    env.lives = 1

    env.damage()

    assert env.state is GameState.GAME_OVER
    assert env.is_dead is True
    assert env.is_completed is False
    assert env.done is True
    assert env.get_status()["game_over"] is True


def test_stage_completion_is_identified_by_flags_and_progress():
    env = Environment()
    env.player.x = env.level.finish_x - env.player.width
    env.player.y = env.level.ground_top - env.player.height
    env.player.vy = 0.0
    env.player.on_ground = True

    env.step(Action())

    assert env.state is GameState.COMPLETED
    assert env.is_completed is True
    assert env.completed is True
    assert env.is_dead is False
    assert env.done is True
    assert env.get_progress() == 1.0
    assert env.get_status()["completed"] is True


def test_campaign_completion_after_final_stage():
    env = Environment()
    for _ in range(env.total_levels):
        env.player.x = env.level.finish_x - env.player.width
        env.player.y = env.level.ground_top - env.player.height
        env.player.vy = 0.0
        env.player.on_ground = True
        env.step(Action())
        if env.state is GameState.COMPLETED:
            env.advance_level()

    assert env.state is GameState.GAME_COMPLETE
    assert env.is_completed is True
    assert env.done is True
    assert env.get_status()["game_completed"] is True


def test_player_and_enemy_state_queries():
    env = Environment()
    player = env.get_player_state()
    assert player["x"] == env.player.x
    assert player["y"] == env.player.y
    assert player["form"] == "small"
    assert player["alive"] is True
    assert player["on_ground"] is env.player.on_ground

    enemies = env.get_enemy_states()
    assert len(enemies) == len(env.enemies)
    assert enemies[0]["kind"] == env.enemies[0].kind
    env.enemies[0].alive = False
    assert env.get_enemy_states()[0]["alive"] is False


def test_episodes_are_reproducible_for_same_seed_and_actions():
    actions = [
        Action(right=True),
        Action(right=True, run=True),
        Action(right=True, run=True, jump=True),
        Action(right=True, run=True),
        Action(),
    ]
    first_env = Environment(seed=123)
    second_env = Environment(seed=123)

    for action in actions:
        first_env.step(action)
        second_env.step(action)
        assert first_env.get_observation_vector() == second_env.get_observation_vector()
        assert first_env.get_player_state() == second_env.get_player_state()
        assert first_env.get_enemy_states() == second_env.get_enemy_states()
        assert first_env.get_status() == second_env.get_status()

    first_env.reset(seed=123)
    second_env.reset(seed=123)
    assert first_env.get_observation_vector() == second_env.get_observation_vector()


def test_environment_runs_without_pygame_or_display():
    root = Path(__file__).resolve().parents[1]
    code = (
        "import sys; "
        "from game.environment import Environment; "
        "from game.physics import Action; "
        "env = Environment(seed=5); "
        "[env.step(Action(right=True)) for _ in range(5)]; "
        "assert 'pygame' not in sys.modules; "
        "assert len(env.get_observation_vector()) == 14"
    )
    run_env = dict(os.environ)
    run_env["PYTHONPATH"] = str(root / "src")
    run_env.pop("DISPLAY", None)
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=root,
        env=run_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
