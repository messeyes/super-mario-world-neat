from __future__ import annotations

import math

import pytest

from ai.neat_agent import NeatAgent
from ai.population_manager import PopulationManager
from game.action_controller import ActionController, JumpState
from game.environment import Environment
from game.physics import Action


class FakeNetwork:
    def __init__(self, outputs=(0.0, 0.0, 0.0, 0.0), inputs=14, outputs_count=4):
        self.input_nodes = list(range(inputs))
        self.output_nodes = list(range(outputs_count))
        self.current_outputs = list(outputs)
        self.calls = []

    def activate(self, inputs):
        self.calls.append(tuple(inputs))
        return list(self.current_outputs)


def test_agent_uses_environment_observation_vector_and_network_outputs():
    env = Environment(seed=0)
    network = FakeNetwork(outputs=(0.9, 0.1, 0.8, 0.2))
    agent = NeatAgent(network)

    action = agent.act(env)

    assert network.calls == [env.get_observation_vector()]
    assert len(network.calls[0]) == 14
    assert action == Action(left=False, right=True, jump=True, run=False)


def test_agent_maps_network_outputs_through_action_controller():
    network = FakeNetwork(outputs=(0.9, 0.1, 0.8, 0.2))
    agent = NeatAgent(network, ActionController(threshold=0.5))

    action = agent.choose_action(env_observation())

    assert action.right is True
    assert action.left is False
    assert action.jump is True
    assert action.run is False
    assert action.fire is False


def env_observation():
    return Environment(seed=0).get_observation_vector()


def test_agent_respects_jump_press_hold_release_and_reset():
    network = FakeNetwork(outputs=(0.0, 0.0, 1.0, 0.0))
    agent = NeatAgent(network)
    observation = env_observation()

    first = agent.choose_action(observation)
    assert first.jump is True
    assert agent.action_controller.jump_state is JumpState.PRESSED
    assert agent.action_controller.jump_pressed is True

    second = agent.choose_action(observation)
    assert second.jump is True
    assert agent.action_controller.jump_state is JumpState.HELD
    assert agent.action_controller.jump_pressed is False

    agent.reset()
    assert agent.action_controller.jump_state is JumpState.RELEASED
    third = agent.choose_action(observation)
    assert third.jump is True
    assert agent.action_controller.jump_state is JumpState.PRESSED


def test_agent_releases_jump_when_network_stops_requesting_it():
    network = FakeNetwork(outputs=(0.0, 0.0, 1.0, 0.0))
    agent = NeatAgent(network)
    observation = env_observation()
    agent.choose_action(observation)

    network.current_outputs = [0.0, 0.0, 0.0, 0.0]
    action = agent.choose_action(observation)

    assert action.jump is False
    assert agent.action_controller.jump_state is JumpState.RELEASED


def test_agent_rejects_network_and_observation_dimension_errors():
    with pytest.raises(ValueError, match="13"):
        NeatAgent(FakeNetwork(inputs=13))
    with pytest.raises(ValueError, match="3"):
        NeatAgent(FakeNetwork(outputs_count=3))

    network = FakeNetwork()
    agent = NeatAgent(network)
    with pytest.raises(ValueError):
        agent.activate([0.0] * 13)
    with pytest.raises(ValueError):
        agent.activate([0.0] * 15)


def test_agent_rejects_invalid_network_outputs():
    agent = NeatAgent(FakeNetwork(outputs=(0.1, 0.2, 0.3)))
    with pytest.raises(ValueError, match="3 outputs"):
        agent.choose_action(env_observation())

    agent = NeatAgent(FakeNetwork(outputs=(0.1, math.nan, 0.3, 0.4)))
    with pytest.raises(ValueError, match="finite"):
        agent.choose_action(env_observation())


def test_agent_integrates_with_generated_feedforward_network(small_neat_config):
    manager = PopulationManager(small_neat_config)
    genome = manager.get_genome(manager.genome_ids[0])
    network = manager.create_network(genome)
    env = Environment(seed=0)
    agent = NeatAgent(network)

    vector = env.get_observation_vector()
    outputs = agent.activate(vector)
    direct_outputs = tuple(network.activate(vector))
    action = agent.act(env)

    assert outputs == direct_outputs
    assert len(outputs) == 4
    assert all(math.isfinite(value) for value in outputs)
    assert isinstance(action, Action)
    assert env.time == 0.0
    env.step(action)
    assert env.time > 0.0
