from __future__ import annotations

import pytest

from ai.agent_runner import AgentRunner
from ai.evolution import EvolutionTrainer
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


def test_runner_invokes_step_callback_at_reset_and_each_step(small_neat_config):
    genome = first_genome(small_neat_config)
    env = Environment(level=flat_level(), seed=0)
    runner = AgentRunner(small_neat_config, env=env, max_steps=5, seed=7)
    calls = []

    def callback(current_env, timesteps, max_progress, distance):
        assert isinstance(current_env, Environment)
        calls.append(
            (
                timesteps,
                max_progress,
                distance,
                current_env.state,
                current_env.get_observation_vector(),
            )
        )

    result = runner.run_genome(genome, seed=7, step_callback=callback)

    assert [call[0] for call in calls] == [0, 1, 2, 3, 4, 5]
    assert calls[0][1] == pytest.approx(0.0)
    assert calls[-1][1] == pytest.approx(result.max_progress)
    assert calls[-1][2] == pytest.approx(result.distance_traveled)
    assert calls[-1][3].value == result.final_state
    assert sum(call[0] > 0 for call in calls) == result.timesteps


def test_runner_propagates_keyboard_interrupt_from_step_callback(small_neat_config):
    genome = first_genome(small_neat_config)
    runner = AgentRunner(small_neat_config, max_steps=10, seed=0)

    def interrupt_on_second_step(env, timesteps, max_progress, distance):
        if timesteps == 2:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        runner.run_genome(genome, seed=0, step_callback=interrupt_on_second_step)


class RecordingObserver:
    def __init__(self):
        self.events = []

    def generation_started(self, generation, total_genomes):
        self.events.append(("generation_started", generation, total_genomes))

    def genome_started(self, genome_key, index, total, max_steps):
        self.events.append(("genome_started", genome_key, index, total, max_steps))

    def episode_step(self, env, genome_key, timesteps, max_progress, distance):
        self.events.append(
            (
                "episode_step",
                genome_key,
                timesteps,
                float(max_progress),
                float(distance),
                env.state.value,
            )
        )

    def genome_finished(self, evaluation, index, total):
        self.events.append(
            (
                "genome_finished",
                evaluation.genome_key,
                index,
                total,
                float(evaluation.fitness),
            )
        )

    def generation_finished(self, stats):
        self.events.append(("generation_finished", stats.generation, stats.evaluated))


def test_evaluator_and_trainer_notify_observer_without_changing_fitness(
    small_neat_config_path,
):
    baseline = EvolutionTrainer(
        small_neat_config_path,
        generations=1,
        neat_seed=13,
        env_seed=5,
        max_steps=4,
    ).run()
    observer = RecordingObserver()
    observed = EvolutionTrainer(
        small_neat_config_path,
        generations=1,
        neat_seed=13,
        env_seed=5,
        max_steps=4,
        observer=observer,
    ).run()

    assert observed.stats == baseline.stats
    assert observed.best_fitness == baseline.best_fitness
    assert observed.best_generation == baseline.best_generation
    assert observed.best_episode == baseline.best_episode
    assert observed.best_genome.key == baseline.best_genome.key

    events = observer.events
    assert events[0] == ("generation_started", 0, 4)
    assert events[-1] == ("generation_finished", 0, 4)
    started = [event for event in events if event[0] == "genome_started"]
    finished = [event for event in events if event[0] == "genome_finished"]
    steps = [event for event in events if event[0] == "episode_step"]
    assert len(started) == len(finished) == 4
    assert [event[2] for event in started] == [0, 1, 2, 3]
    assert all(event[3] == 4 and event[4] == 4 for event in started)
    assert [event[2] for event in finished] == [0, 1, 2, 3]
    assert all(event[3] == 4 for event in finished)
    started_keys = [event[1] for event in started]
    assert {event[1] for event in steps} == set(started_keys)
    for key in started_keys:
        key_steps = [event[2] for event in steps if event[1] == key]
        assert key_steps == list(range(max(key_steps) + 1))
