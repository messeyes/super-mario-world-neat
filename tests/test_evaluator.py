from __future__ import annotations

import pytest

from ai.agent_runner import AgentRunner, EpisodeResult
from ai.evaluator import Evaluator, GenomeEvaluation
from ai.population_manager import PopulationManager
from game.environment import Environment, GameState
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


def first_genomes(config):
    manager = PopulationManager(config, seed=0)
    return [manager.get_genome(key) for key in manager.genome_ids[:2]]


class StubRunner:
    def __init__(self, episodes):
        self.episodes = episodes
        self.calls = []

    def run_genome(self, genome, *, seed=None):
        self.calls.append((genome.key, seed))
        return self.episodes[genome.key]


class RecordingEnvironment(Environment):
    def __init__(self, *args, **kwargs):
        self.snapshots = []
        super().__init__(*args, **kwargs)

    def reset(self, seed=None):
        observation = super().reset(seed=seed)
        self.snapshots.append(
            (
                seed,
                self.time,
                self.score,
                self.player.x,
                self.player.y,
                self.state,
                self.get_observation_vector(),
            )
        )
        return observation


def episode(*, timesteps, max_progress, died=False, completed=False):
    return EpisodeResult(
        timesteps=timesteps,
        distance_traveled=0.0,
        final_state="completed" if completed else "dead" if died else "playing",
        stage=1,
        died=died,
        completed=completed,
        max_progress=max_progress,
    )


def test_evaluator_assigns_fitness_to_each_correct_genome(small_neat_config):
    genomes = first_genomes(small_neat_config)
    runner = StubRunner(
        {
            genomes[0].key: episode(timesteps=100, max_progress=0.5),
            genomes[1].key: episode(timesteps=10, max_progress=0.2),
        }
    )
    evaluator = Evaluator(
        small_neat_config,
        env_seed=123,
        max_steps=1000,
        runner=runner,
    )

    results = evaluator.evaluate_population(
        [(genome.key, genome) for genome in genomes]
    )

    assert results[genomes[0].key] == GenomeEvaluation(
        genome_key=genomes[0].key,
        fitness=pytest.approx(50.5),
        episode=runner.episodes[genomes[0].key],
    )
    assert results[genomes[1].key] == GenomeEvaluation(
        genome_key=genomes[1].key,
        fitness=pytest.approx(20.02),
        episode=runner.episodes[genomes[1].key],
    )
    assert genomes[0].fitness == pytest.approx(50.5)
    assert genomes[1].fitness == pytest.approx(20.02)
    assert evaluator.last_results == results
    assert runner.calls == [
        (genomes[0].key, 123),
        (genomes[1].key, 123),
    ]


def test_evaluator_uses_real_agent_runner_and_computes_fitness(
    small_neat_config,
):
    genome = first_genomes(small_neat_config)[0]
    evaluator = Evaluator(small_neat_config, env_seed=0, max_steps=20)

    result = evaluator.evaluate_genome(genome)

    assert isinstance(result, GenomeEvaluation)
    assert result.genome_key == genome.key
    assert result.episode.timesteps == 20
    assert result.episode.max_progress > 0.0
    assert genome.fitness == pytest.approx(result.fitness)
    assert result.fitness == pytest.approx(
        100.0 * result.episode.max_progress
        + 10.0 * (20 / 20) * result.episode.max_progress
    )


def test_evaluator_reuses_same_env_seed_and_clean_state_for_each_genome(
    small_neat_config,
):
    genomes = first_genomes(small_neat_config)
    env = RecordingEnvironment(level=flat_level(), seed=99)
    runner = AgentRunner(small_neat_config, env=env, max_steps=3, seed=99)
    evaluator = Evaluator(
        small_neat_config,
        env_seed=17,
        max_steps=3,
        runner=runner,
    )
    env.snapshots.clear()

    evaluator.evaluate_genome(genomes[0])
    env.time = 42.0
    env.score = 999
    env.player.x = 500.0
    env.state = GameState.DEAD
    evaluator.evaluate_genome(genomes[1])

    assert len(env.snapshots) == 2
    first_snapshot, second_snapshot = env.snapshots
    assert first_snapshot == second_snapshot
    assert first_snapshot[0] == 17
    assert first_snapshot[1] == 0.0
    assert first_snapshot[2] == 0
    assert first_snapshot[3] == pytest.approx(env.level.spawn_x)
    assert first_snapshot[5] is GameState.PLAYING


def test_evaluator_handles_stage_completion_episode(small_neat_config):
    genome = first_genomes(small_neat_config)[0]
    env = Environment(level=flat_level(finish_x=92.0), seed=0)
    runner = AgentRunner(small_neat_config, env=env, max_steps=10)
    evaluator = Evaluator(
        small_neat_config,
        env_seed=0,
        max_steps=10,
        runner=runner,
    )

    result = evaluator.evaluate_genome(genome)

    assert result.episode.completed is True
    assert result.episode.timesteps == 1
    assert result.fitness == pytest.approx(201.0)
    assert genome.fitness == pytest.approx(201.0)


def test_evaluator_handles_death_episode(small_neat_config):
    genome = first_genomes(small_neat_config)[0]
    env = Environment(
        level=flat_level(platforms=[], death_y=430.0),
        seed=0,
    )
    runner = AgentRunner(small_neat_config, env=env, max_steps=500)
    evaluator = Evaluator(
        small_neat_config,
        env_seed=0,
        max_steps=500,
        runner=runner,
    )

    result = evaluator.evaluate_genome(genome)

    assert result.episode.died is True
    assert result.episode.timesteps < 500
    assert result.episode.final_state == "dead"
    assert result.fitness >= 0.0
    assert genome.fitness == pytest.approx(result.fitness)


def test_evaluator_rejects_invalid_seed_and_max_steps(small_neat_config):
    for invalid in (True, 1.5, "0", None):
        with pytest.raises(TypeError):
            Evaluator(small_neat_config, env_seed=invalid)
    for invalid in (0, -1):
        with pytest.raises(ValueError):
            Evaluator(small_neat_config, env_seed=0, max_steps=invalid)
    for invalid in (True, 1.5, "10"):
        with pytest.raises(TypeError):
            Evaluator(small_neat_config, env_seed=0, max_steps=invalid)
