from __future__ import annotations

import neat
import pytest

from ai.population_manager import PopulationManager


def _signature(manager):
    return tuple(
        (
            key,
            tuple(sorted((ck, cg.weight, cg.enabled) for ck, cg in genome.connections.items())),
            tuple(
                sorted(
                    (nk, ng.bias, ng.response, ng.activation, ng.aggregation)
                    for nk, ng in genome.nodes.items()
                )
            ),
        )
        for key, genome in sorted(manager.genomes.items())
    )


def test_population_manager_initializes_configured_individuals(small_neat_config_path):
    manager = PopulationManager(small_neat_config_path)

    assert manager.config.pop_size == 4
    assert manager.size == 4
    assert len(manager.genome_ids) == 4
    assert manager.generation == 0
    assert manager.species_count >= 1
    assert manager.info() == {
        "population_size": 4,
        "genome_count": 4,
        "generation": 0,
        "species_count": manager.species_count,
        "seed": 0,
    }


def test_genomes_are_accessible_without_artificial_fitness(small_neat_config):
    manager = PopulationManager(small_neat_config)

    for key in manager.genome_ids:
        genome = manager.get_genome(key)
        assert isinstance(genome, neat.DefaultGenome)
        assert genome.key == key
        assert genome.fitness is None

    with pytest.raises(KeyError):
        manager.get_genome(9999)


def test_manager_creates_networks_for_every_genome(small_neat_config):
    manager = PopulationManager(small_neat_config)

    networks = manager.create_networks()

    assert set(networks) == set(manager.genome_ids)
    for network in networks.values():
        assert isinstance(network, neat.nn.FeedForwardNetwork)
        assert len(network.input_nodes) == 14
        assert len(network.output_nodes) == 4


def test_same_neat_seed_reproduces_initial_population(small_neat_config):
    first = PopulationManager(small_neat_config, seed=123)
    second = PopulationManager(small_neat_config, seed=123)
    different = PopulationManager(small_neat_config, seed=124)

    assert first.seed == 123
    assert _signature(first) == _signature(second)
    assert _signature(first) != _signature(different)


def test_config_seed_is_used_when_no_override_is_given(small_neat_config):
    manager = PopulationManager(small_neat_config)

    assert manager.seed == small_neat_config.seed == 0


@pytest.mark.parametrize("invalid", ["1", 1.5, True])
def test_invalid_neat_seed_is_rejected(small_neat_config, invalid):
    with pytest.raises(TypeError):
        PopulationManager(small_neat_config, seed=invalid)
