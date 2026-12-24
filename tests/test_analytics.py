from __future__ import annotations

import math
import random
from types import SimpleNamespace

import pytest

from ai.agent_runner import EpisodeResult
from ai.analytics import (
    ANALYTICS_SCHEMA_VERSION,
    StagnationThresholds,
    analytics_from_dict,
    analytics_to_dict,
    apply_analytics_to_stats,
    collect_generation_analytics,
)
from ai.evolution import GenerationStats
from ai.population_manager import PopulationManager


def _episode(progress, completed=False, died=False, timesteps=4):
    return EpisodeResult(
        timesteps=timesteps,
        distance_traveled=float(timesteps),
        final_state="completed" if completed else "playing",
        stage=1,
        died=died,
        completed=completed,
        max_progress=progress,
    )


def _results_for(keys):
    return {
        key: SimpleNamespace(
            episode=_episode(0.25 * (index + 1), completed=index == 0, died=index == 3)
        )
        for index, key in enumerate(keys)
    }


def test_collects_population_episode_and_complexity_metrics_without_random_change(
    small_neat_config,
):
    manager = PopulationManager(small_neat_config, seed=3)
    population = manager.population.population
    entries = sorted(population.items())
    for index, (_, genome) in enumerate(entries):
        genome.fitness = float(index + 1)
    results = _results_for([key for key, _ in entries])
    random.seed(12345)
    before = random.getstate()
    genomes_before = {
        key: (len(genome.nodes), len(genome.connections))
        for key, genome in entries
    }

    analytics = collect_generation_analytics(
        small_neat_config,
        population,
        manager.population.species,
        results,
        generation=0,
    )

    assert random.getstate() == before
    assert {
        key: (len(genome.nodes), len(genome.connections))
        for key, genome in entries
    } == genomes_before
    assert analytics.schema_version == ANALYTICS_SCHEMA_VERSION
    assert analytics.population.population_size == 4
    assert analytics.population.evaluated == 4
    assert analytics.population.best_fitness == pytest.approx(4.0)
    assert analytics.population.mean_fitness == pytest.approx(2.5)
    assert analytics.population.min_fitness == pytest.approx(1.0)
    assert analytics.population.fitness_stddev == pytest.approx(
        math.sqrt(1.25)
    )
    assert analytics.population.fitness_improvement is None
    assert analytics.episodes.episode_count == 4
    assert analytics.episodes.best_progress == pytest.approx(1.0)
    assert analytics.episodes.mean_progress == pytest.approx(0.625)
    assert analytics.episodes.completed == 1
    assert analytics.episodes.completion_rate == pytest.approx(0.25)
    assert analytics.episodes.death_count == 1
    assert analytics.episodes.death_rate == pytest.approx(0.25)
    assert analytics.episodes.mean_timesteps == pytest.approx(4.0)
    assert analytics.complexity.average_node_count == pytest.approx(
        sum(len(g.nodes) for _, g in entries) / 4
    )
    assert analytics.complexity.average_connection_count == pytest.approx(
        sum(len(g.connections) for _, g in entries) / 4
    )
    assert analytics.complexity.minimum_node_count <= analytics.complexity.average_node_count <= analytics.complexity.maximum_node_count
    assert sum(analytics.complexity.node_count_distribution.values()) == 4
    assert analytics.diversity.average_node_count == analytics.complexity.average_node_count
    assert analytics.diversity.structure_diversity_ratio is not None


def test_missing_episode_results_do_not_invent_metrics(small_neat_config):
    manager = PopulationManager(small_neat_config, seed=3)
    analytics = collect_generation_analytics(
        small_neat_config,
        manager.population.population,
        manager.population.species,
        {},
        generation=0,
    )

    assert analytics.episodes.episode_count == 0
    assert analytics.episodes.best_progress is None
    assert analytics.episodes.mean_progress is None
    assert analytics.episodes.completion_rate is None
    assert analytics.episodes.death_rate is None
    assert analytics.episodes.mean_timesteps is None
    assert analytics.population.best_fitness is None


def test_fitness_improvement_and_stagnation_thresholds(small_neat_config):
    manager = PopulationManager(small_neat_config, seed=3)
    population = manager.population.population
    for index, (_, genome) in enumerate(sorted(population.items())):
        genome.fitness = float(index + 1)
    history = [
        SimpleNamespace(best_fitness=10.0, species_count=3),
        SimpleNamespace(best_fitness=10.0, species_count=2),
    ]
    prior = [
        SimpleNamespace(
            species=SimpleNamespace(species=[SimpleNamespace(id=1)]),
            diversity=SimpleNamespace(distinct_structure_count=100),
        ),
        SimpleNamespace(
            species=SimpleNamespace(species=[SimpleNamespace(id=1)]),
            diversity=SimpleNamespace(distinct_structure_count=99),
        ),
    ]
    thresholds = StagnationThresholds(
        best_fitness_generations=3,
        species_decline_generations=2,
        structural_diversity_decline_generations=2,
    )
    history[0].best_fitness = 4.0
    analytics = collect_generation_analytics(
        small_neat_config,
        population,
        manager.population.species,
        {},
        generation=2,
        history=history,
        analytics_history=prior,
        thresholds=thresholds,
    )

    assert analytics.population.fitness_improvement == pytest.approx(-6.0)
    assert analytics.stagnation.generations_since_best_improvement == 1
    assert analytics.stagnation.best_fitness_stagnant is False
    assert analytics.stagnation.species_count_declined_generations == 2
    assert analytics.stagnation.species_count_declining is True
    assert analytics.stagnation.structural_diversity_declining is True
    assert any("species count" in warning for warning in analytics.stagnation.warnings)
    assert any("structural diversity" in warning for warning in analytics.stagnation.warnings)


def test_analytics_round_trip_and_invalid_schema(small_neat_config):
    manager = PopulationManager(small_neat_config, seed=3)
    analytics = collect_generation_analytics(
        small_neat_config,
        manager.population.population,
        manager.population.species,
        {},
        generation=0,
    )
    data = analytics_to_dict(analytics)

    assert analytics_from_dict(data) == analytics
    bad = dict(data, schema_version=999)
    with pytest.raises(ValueError, match="schema"):
        analytics_from_dict(bad)


def test_apply_analytics_extends_generation_stats_but_keeps_legacy_fields(
    small_neat_config,
):
    manager = PopulationManager(small_neat_config, seed=3)
    analytics = collect_generation_analytics(
        small_neat_config,
        manager.population.population,
        manager.population.species,
        {},
        generation=0,
    )
    base = GenerationStats(
        generation=0,
        best_fitness=1.0,
        mean_fitness=0.5,
        min_fitness=0.1,
        species_count=1,
        evaluated=4,
        best_progress=0.0,
        completed=0,
    )

    stats = apply_analytics_to_stats(base, analytics)

    assert stats.generation == 0
    assert stats.best_fitness == 1.0
    assert stats.analytics == analytics
    assert stats.avg_node_count == analytics.complexity.average_node_count
    assert stats.avg_connection_count == analytics.complexity.average_connection_count
    assert stats.mean_progress is None
    assert stats.completion_rate is None
    assert apply_analytics_to_stats(base, None) == base
