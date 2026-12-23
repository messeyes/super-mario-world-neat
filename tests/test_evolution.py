from __future__ import annotations

import math

import neat
import pytest

from ai.agent_runner import EpisodeResult
from ai.evaluator import GenomeEvaluation
from ai.evolution import EvolutionTrainer, GenerationStats, TrainingResult
from ai.population_manager import PopulationManager


def test_trainer_initializes_population_and_evaluator(small_neat_config):
    trainer = EvolutionTrainer(
        small_neat_config,
        generations=1,
        neat_seed=11,
        env_seed=3,
        max_steps=5,
    )

    assert isinstance(trainer.manager, PopulationManager)
    assert trainer.manager.size == small_neat_config.pop_size == 4
    assert trainer.manager.generation == 0
    assert trainer.manager.seed == 11
    assert trainer.evaluator.env_seed == 3
    assert trainer.evaluator.max_steps == 5


def test_trainer_runs_generations_assigns_fitness_and_evolves(
    small_neat_config, capsys
):
    trainer = EvolutionTrainer(
        small_neat_config,
        generations=2,
        neat_seed=7,
        env_seed=3,
        max_steps=5,
    )
    initial_genomes = list(trainer.manager.genomes.values())

    result = trainer.run()

    assert isinstance(result, TrainingResult)
    assert result.interrupted is False
    assert result.generations_run == 2
    assert trainer.manager.generation == 2
    assert trainer.manager.size == 4
    assert all(genome.fitness is not None for genome in initial_genomes)
    assert all(
        isinstance(genome.fitness, float) and math.isfinite(genome.fitness)
        for genome in initial_genomes
    )
    assert len(result.stats) == 2
    assert [stat.generation for stat in result.stats] == [0, 1]
    for stat in result.stats:
        assert isinstance(stat, GenerationStats)
        assert stat.evaluated == 4
        assert stat.species_count >= 1
        assert stat.best_fitness >= stat.mean_fitness >= stat.min_fitness
        assert 0.0 <= stat.best_progress <= 1.0
        assert 0 <= stat.completed <= stat.evaluated

    assert isinstance(result.best_genome, neat.DefaultGenome)
    assert result.best_generation in (0, 1)
    assert result.best_fitness == pytest.approx(result.best_genome.fitness)
    assert result.stats[result.best_generation].best_fitness == pytest.approx(
        result.best_fitness
    )
    assert isinstance(result.best_episode, EpisodeResult)
    assert 0.0 <= result.best_episode.max_progress <= 1.0

    output = capsys.readouterr().out
    assert "Generation 0" in output
    assert "Generation 1" in output
    assert "species" in output
    assert "completed" in output


def test_trainer_associates_best_genome_with_its_generation_and_episode(
    small_neat_config, monkeypatch
):
    trainer = EvolutionTrainer(
        small_neat_config,
        generations=2,
        neat_seed=5,
        env_seed=0,
        max_steps=10,
    )
    expected_gen0_best_key = None
    expected_gen0_best_episode = None
    prior_results = {}

    def fake_evaluate(genomes):
        nonlocal expected_gen0_best_key, expected_gen0_best_episode
        generation = trainer.manager.generation
        ordered = sorted(genomes)
        results = {}
        for index, (key, genome) in enumerate(ordered):
            if key in prior_results:
                result = prior_results[key]
            else:
                if generation == 0:
                    fitness = (10.0, 11.0, 12.0, 13.2)[index]
                    progress = (0.1, 0.2, 0.3, 0.44)[index]
                else:
                    new_index = sum(1 for k, _ in ordered[:index] if k not in prior_results)
                    fitness = (1.0, 2.0)[new_index]
                    progress = (0.6, 0.99)[new_index]
                episode = EpisodeResult(
                    timesteps=index + 1,
                    distance_traveled=float(index),
                    final_state="playing",
                    stage=1,
                    died=False,
                    completed=False,
                    max_progress=progress,
                )
                result = GenomeEvaluation(key, fitness, episode)
            genome.fitness = result.fitness
            results[key] = result
            if generation == 0 and index == len(ordered) - 1:
                expected_gen0_best_key = key
                expected_gen0_best_episode = result.episode
        prior_results.update(results)
        trainer.evaluator.last_results = results

    monkeypatch.setattr(trainer.evaluator, "evaluate_population", fake_evaluate)

    result = trainer.run()

    assert result.best_generation == 0
    assert result.best_genome.key == expected_gen0_best_key
    assert result.best_fitness == pytest.approx(13.2)
    assert result.best_episode == expected_gen0_best_episode
    assert result.stats[0].best_fitness == pytest.approx(13.2)
    assert result.stats[0].mean_fitness == pytest.approx(11.55)
    assert result.stats[0].min_fitness == pytest.approx(10.0)
    assert result.stats[0].best_progress == pytest.approx(0.44)
    assert result.stats[0].completed == 0
    assert result.stats[0].evaluated == 4
    assert result.stats[1].best_fitness == pytest.approx(13.2)
    assert result.stats[1].min_fitness == pytest.approx(1.0)
    assert result.stats[1].best_progress == pytest.approx(0.99)


def test_trainer_counts_completed_agents_in_generation_stats(
    small_neat_config, monkeypatch
):
    trainer = EvolutionTrainer(small_neat_config, generations=1, max_steps=2)

    def fake_evaluate(genomes):
        results = {}
        for index, (key, genome) in enumerate(sorted(genomes)):
            completed = index < 2
            fitness = 200.0 if completed else 10.0
            progress = 1.0 if completed else 0.1
            episode = EpisodeResult(
                timesteps=1,
                distance_traveled=0.0,
                final_state="completed" if completed else "playing",
                stage=1,
                died=False,
                completed=completed,
                max_progress=progress,
            )
            genome.fitness = fitness
            results[key] = GenomeEvaluation(key, fitness, episode)
        trainer.evaluator.last_results = results

    monkeypatch.setattr(trainer.evaluator, "evaluate_population", fake_evaluate)

    result = trainer.run()

    assert result.stats[0].completed == 2
    assert result.stats[0].best_progress == pytest.approx(1.0)


def test_trainer_returns_partial_result_after_keyboard_interrupt(
    small_neat_config, monkeypatch
):
    trainer = EvolutionTrainer(
        small_neat_config,
        generations=3,
        neat_seed=1,
        env_seed=0,
        max_steps=2,
    )
    original = trainer.evaluator.evaluate_population
    calls = 0

    def evaluate_then_interrupt(genomes):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise KeyboardInterrupt
        return original(genomes)

    monkeypatch.setattr(
        trainer.evaluator,
        "evaluate_population",
        evaluate_then_interrupt,
    )

    result = trainer.run()

    assert result.interrupted is True
    assert result.generations_run == 1
    assert len(result.stats) == 1
    assert result.best_genome is not None
    assert result.best_generation == 0
    assert result.best_fitness == pytest.approx(result.best_genome.fitness)
    assert result.best_episode is not None


def test_trainer_handles_interrupt_before_first_completed_generation(
    small_neat_config, monkeypatch
):
    trainer = EvolutionTrainer(small_neat_config, generations=2, max_steps=2)

    def interrupt(genomes):
        raise KeyboardInterrupt

    monkeypatch.setattr(trainer.evaluator, "evaluate_population", interrupt)

    result = trainer.run()

    assert result.interrupted is True
    assert result.generations_run == 0
    assert result.stats == ()
    assert result.best_genome is None
    assert result.best_generation is None
    assert result.best_fitness is None
    assert result.best_episode is None


def test_training_is_reproducible_with_same_seeds(
    small_neat_config_path, capsys
):
    first = EvolutionTrainer(
        small_neat_config_path,
        generations=2,
        neat_seed=11,
        env_seed=5,
        max_steps=4,
    ).run()
    capsys.readouterr()
    second = EvolutionTrainer(
        small_neat_config_path,
        generations=2,
        neat_seed=11,
        env_seed=5,
        max_steps=4,
    ).run()

    assert first.interrupted is False
    assert first.generations_run == second.generations_run == 2
    assert first.stats == second.stats
    assert first.best_generation == second.best_generation
    assert first.best_fitness == second.best_fitness
    assert first.best_episode == second.best_episode
    assert first.best_genome.key == second.best_genome.key


def test_trainer_rejects_invalid_configuration(small_neat_config):
    for invalid in (0, -1):
        with pytest.raises(ValueError):
            EvolutionTrainer(small_neat_config, generations=invalid)
    for invalid in (True, 1.5, "10"):
        with pytest.raises(TypeError):
            EvolutionTrainer(small_neat_config, generations=invalid)
    for invalid in (True, 1.5, "0", None):
        with pytest.raises(TypeError):
            EvolutionTrainer(small_neat_config, env_seed=invalid)
    for invalid in (True, 1.5, "0"):
        with pytest.raises(TypeError):
            EvolutionTrainer(small_neat_config, neat_seed=invalid)
    for invalid in (0, -1):
        with pytest.raises(ValueError):
            EvolutionTrainer(small_neat_config, max_steps=invalid)
    for invalid in (True, 1.5, "10"):
        with pytest.raises(TypeError):
            EvolutionTrainer(small_neat_config, max_steps=invalid)
