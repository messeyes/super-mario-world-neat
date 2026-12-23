from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from ai.agent_runner import AgentRunner, EpisodeResult
from ai.neat_agent import NeatAgent
from ai.population_manager import PopulationManager
from game.environment import Environment
from game.level import Level
from game.platform import Platform


def flat_level(**overrides) -> Level:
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


def first_genome(config):
    manager = PopulationManager(config, seed=0)
    return manager.get_genome(manager.genome_ids[0])


def test_runner_runs_individual_genome_and_reports_basic_info(small_neat_config):
    genome = first_genome(small_neat_config)
    env = Environment(level=flat_level(), seed=0)
    runner = AgentRunner(small_neat_config, env=env, max_steps=10)

    result = runner.run_genome(genome)

    assert isinstance(result, EpisodeResult)
    assert result.timesteps == 10
    assert result.distance_traveled == env.player.x - env.level.spawn_x
    assert result.final_state == "playing"
    assert result.stage == 1
    assert result.died is False
    assert result.completed is False
    assert env.time == pytest.approx(10 * env.config.physics.fixed_timestep)


def test_runner_uses_same_agent_flow_as_manual_stepping(small_neat_config):
    genome = first_genome(small_neat_config)
    level = flat_level()
    env = Environment(level=level, seed=0)
    manager = PopulationManager(small_neat_config, seed=0)
    manual_env = Environment(level=level, seed=0)
    manual_agent = NeatAgent(manager.create_network(genome))

    for _ in range(25):
        manual_env.step(manual_agent.act(manual_env))

    result = AgentRunner(small_neat_config, env=env, max_steps=25).run_genome(genome)

    assert result.timesteps == 25
    assert result.distance_traveled == manual_env.player.x - manual_env.level.spawn_x
    assert result.final_state == manual_env.state.value


def test_runner_resets_environment_before_each_episode(small_neat_config):
    genome = first_genome(small_neat_config)
    env = Environment(level=flat_level(), seed=0)
    env.step()
    env.time = 99.0
    runner = AgentRunner(small_neat_config, env=env, max_steps=3)

    result = runner.run_genome(genome)

    assert env.time == pytest.approx(3 * env.config.physics.fixed_timestep)
    assert result.timesteps == 3
    assert env.player.x == pytest.approx(env.level.spawn_x + result.distance_traveled)


def test_runner_stops_on_death(small_neat_config):
    genome = first_genome(small_neat_config)
    env = Environment(
        level=flat_level(platforms=[], death_y=430.0),
        seed=0,
    )

    result = AgentRunner(small_neat_config, env=env, max_steps=500).run_genome(genome)

    assert result.died is True
    assert result.completed is False
    assert result.final_state == "dead"
    assert result.timesteps < 500
    assert env.is_dead is True


def test_runner_stops_on_stage_completion(small_neat_config):
    genome = first_genome(small_neat_config)
    env = Environment(
        level=flat_level(finish_x=92.0),
        seed=0,
    )

    result = AgentRunner(small_neat_config, env=env, max_steps=500).run_genome(genome)

    assert result.completed is True
    assert result.died is False
    assert result.final_state == "completed"
    assert result.stage == 1
    assert result.timesteps == 1
    assert env.is_completed is True


def test_runner_rejects_invalid_max_steps(small_neat_config):
    for invalid in ("10", 1.5, True):
        with pytest.raises(TypeError):
            AgentRunner(small_neat_config, max_steps=invalid)
    for invalid in (0, -1):
        with pytest.raises(ValueError):
            AgentRunner(small_neat_config, max_steps=invalid)


def test_runner_environment_seed_is_configurable_and_reproducible(small_neat_config):
    genome = first_genome(small_neat_config)
    first = AgentRunner(small_neat_config, max_steps=20, seed=42)
    second = AgentRunner(small_neat_config, max_steps=20, seed=42)

    assert first.seed == 42
    assert second.seed == 42
    first_result = first.run_genome(genome)
    second_result = second.run_genome(genome)
    assert first_result == second_result
    assert first.env.get_observation_vector() == second.env.get_observation_vector()

    explicit_env = Environment(level=flat_level(), seed=1)
    overridden = AgentRunner(
        small_neat_config, env=explicit_env, max_steps=1, seed=7
    )
    assert overridden.seed == 7
    assert explicit_env.seed == 7


def test_runner_records_max_progress_for_episode(small_neat_config):
    genome = first_genome(small_neat_config)
    env = Environment(level=flat_level(), seed=0)
    runner = AgentRunner(small_neat_config, env=env, max_steps=20)

    result = runner.run_genome(genome)

    assert result.max_progress == pytest.approx(env.get_progress())
    assert result.max_progress > 0.0


def test_runner_backward_movement_has_zero_progress():
    config_path = Path(__file__).resolve().parents[1] / "config" / "neat.ini"
    runner = AgentRunner(config_path, max_steps=100, seed=7)
    manager = PopulationManager(config_path, seed=1)
    genome = manager.get_genome(manager.genome_ids[0])

    result = runner.run_genome(genome)

    assert result.distance_traveled < 0.0
    assert result.max_progress == 0.0


def test_runner_reset_seed_restores_repeatable_episode_state(small_neat_config):
    genome = first_genome(small_neat_config)
    runner = AgentRunner(small_neat_config, max_steps=5, seed=7)

    first = runner.run_genome(genome, seed=7)
    first_observation = runner.env.get_observation_vector()
    runner.env.time = 99.0
    runner.env.step()
    second = runner.run_genome(genome, seed=7)

    assert second == first
    assert runner.env.seed == 7
    assert runner.env.get_observation_vector() == first_observation
    assert runner.env.get_progress() == pytest.approx(second.max_progress)


def test_runner_runs_headless_without_pygame_or_display():
    root = Path(__file__).resolve().parents[1]
    code = (
        "import sys; "
        "from ai.agent_runner import AgentRunner; "
        "from ai.population_manager import PopulationManager; "
        "m = PopulationManager(seed=1); "
        "g = m.get_genome(m.genome_ids[0]); "
        "r = AgentRunner(max_steps=2, seed=0); "
        "result = r.run_genome(g); "
        "assert result.timesteps == 2; "
        "assert result.stage == 1; "
        "assert 'pygame' not in sys.modules"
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
