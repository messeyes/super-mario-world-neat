from __future__ import annotations

from types import SimpleNamespace

import pytest

from ai.analytics import collect_generation_analytics
from ai.population_manager import PopulationManager


def _species(species_id, member_fitnesses, *, created=0, last_improved=0):
    members = {}
    for offset, fitness in enumerate(member_fitnesses):
        key = species_id * 100 + offset
        members[key] = SimpleNamespace(key=key, fitness=fitness)
    representative = next(iter(members.values()))
    return SimpleNamespace(
        key=species_id,
        created=created,
        last_improved=last_improved,
        representative=representative,
        members=members,
    )


def test_species_metrics_include_sizes_fitness_age_stagnation_and_membership(
    small_neat_config,
):
    manager = PopulationManager(small_neat_config, seed=3)
    species_set = SimpleNamespace(
        species={
            4: _species(4, [2.0, 6.0], created=1, last_improved=2),
            2: _species(2, [1.0], created=3, last_improved=3),
        }
    )
    previous = SimpleNamespace(
        species=SimpleNamespace(
            species=[SimpleNamespace(id=1), SimpleNamespace(id=2)]
        ),
        diversity=SimpleNamespace(distinct_structure_count=3),
    )
    analytics = collect_generation_analytics(
        small_neat_config,
        manager.population.population,
        species_set,
        {},
        generation=5,
        analytics_history=[previous],
    )

    species = analytics.species
    assert species.count == 2
    assert [item.id for item in species.species] == [2, 4]
    assert species.largest_size == 2
    assert species.smallest_size == 1
    assert species.average_size == pytest.approx(1.5)
    assert species.size_distribution == {"1": 1, "2": 1}
    assert species.new_species == (4,)
    assert species.disappeared_species == (1,)
    assert species.new_species_count == 1
    assert species.disappeared_species_count == 1

    larger = species.species[1]
    assert larger.population_size == 2
    assert larger.best_fitness == pytest.approx(6.0)
    assert larger.mean_fitness == pytest.approx(4.0)
    assert larger.age_generations == 4
    assert larger.stagnation_generations == 3
    assert larger.stagnant is False
    assert larger.representative_key == 400
    assert larger.member_keys == (400, 401)
    assert analytics.diversity.species_size_entropy == pytest.approx(1.0)


def test_empty_species_data_stays_unavailable(small_neat_config):
    manager = PopulationManager(small_neat_config, seed=3)
    species_set = SimpleNamespace(species={})

    analytics = collect_generation_analytics(
        small_neat_config,
        manager.population.population,
        species_set,
        {},
        generation=0,
    )

    assert analytics.species.count == 0
    assert analytics.species.species == ()
    assert analytics.species.largest_size is None
    assert analytics.species.smallest_size is None
    assert analytics.species.average_size is None
    assert analytics.species.size_distribution == {}
    assert analytics.diversity.species_size_entropy is None


def test_official_stagnation_threshold_marks_species_when_available(
    small_neat_config,
):
    manager = PopulationManager(small_neat_config, seed=3)
    threshold = small_neat_config.stagnation_config.max_stagnation
    species_set = SimpleNamespace(
        species={
            1: _species(
                1,
                [1.0],
                created=0,
                last_improved=0,
            )
        }
    )
    generation = threshold

    analytics = collect_generation_analytics(
        small_neat_config,
        manager.population.population,
        species_set,
        {},
        generation=generation,
    )

    snapshot = analytics.species.species[0]
    assert snapshot.stagnation_generations == generation
    assert snapshot.stagnant is True


def test_first_generation_treats_current_species_as_new(small_neat_config):
    manager = PopulationManager(small_neat_config, seed=3)
    species_set = SimpleNamespace(species={1: _species(1, [1.0])})

    analytics = collect_generation_analytics(
        small_neat_config,
        manager.population.population,
        species_set,
        {},
        generation=0,
    )

    assert analytics.species.new_species == (1,)
    assert analytics.species.disappeared_species == ()
