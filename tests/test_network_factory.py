from __future__ import annotations

import math

import neat
import pytest

from ai.config_loader import NeatConfigurationError
from ai.network_factory import NetworkFactory
from game.action_controller import ACTION_COUNT
from game.observation import OBSERVATION_SIZE


def _first_genome(config):
    return next(iter(neat.Population(config, seed=7).population.values()))


def test_factory_creates_feedforward_network_from_genome(small_neat_config):
    factory = NetworkFactory(small_neat_config)
    network = factory.create_network(_first_genome(small_neat_config))

    assert isinstance(network, neat.nn.FeedForwardNetwork)
    assert factory.num_inputs == len(network.input_nodes) == OBSERVATION_SIZE == 14
    assert factory.num_outputs == len(network.output_nodes) == ACTION_COUNT == 4


def test_network_accepts_fourteen_observations_and_returns_four_outputs(
    small_neat_config,
):
    network = NetworkFactory(small_neat_config).create_network(
        _first_genome(small_neat_config)
    )
    observations = tuple(0.5 for _ in range(OBSERVATION_SIZE))

    outputs = network.activate(observations)

    assert len(outputs) == ACTION_COUNT == 4
    assert all(isinstance(value, float) for value in outputs)
    assert all(math.isfinite(value) for value in outputs)
    assert all(0.0 <= value <= 1.0 for value in outputs)


@pytest.mark.parametrize("size", [13, 15])
def test_network_rejects_wrong_observation_count(small_neat_config, size):
    network = NetworkFactory(small_neat_config).create_network(
        _first_genome(small_neat_config)
    )

    with pytest.raises(RuntimeError, match="Expected 14 inputs"):
        network.activate(tuple(0.0 for _ in range(size)))


def test_factory_rejects_wrong_input_dimension(small_neat_config):
    small_neat_config.genome_config.num_inputs = 13

    with pytest.raises(NeatConfigurationError, match="13 inputs"):
        NetworkFactory(small_neat_config)


def test_factory_rejects_wrong_output_dimension(small_neat_config):
    small_neat_config.genome_config.num_outputs = 3

    with pytest.raises(NeatConfigurationError, match="3 outputs"):
        NetworkFactory(small_neat_config)
