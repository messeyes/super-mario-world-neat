from __future__ import annotations

import neat

from ai.config_loader import validate_neat_config
from game.action_controller import ACTION_COUNT
from game.observation import OBSERVATION_SIZE


class NetworkFactory:
    def __init__(self, config: neat.Config):
        self.config = validate_neat_config(config)

    @property
    def num_inputs(self) -> int:
        return self.config.genome_config.num_inputs

    @property
    def num_outputs(self) -> int:
        return self.config.genome_config.num_outputs

    def create_network(self, genome: neat.DefaultGenome) -> neat.nn.FeedForwardNetwork:
        network = neat.nn.FeedForwardNetwork.create(genome, self.config)
        if len(network.input_nodes) != OBSERVATION_SIZE:
            raise ValueError(
                f"network has {len(network.input_nodes)} inputs, "
                f"expected {OBSERVATION_SIZE} observations"
            )
        if len(network.output_nodes) != ACTION_COUNT:
            raise ValueError(
                f"network has {len(network.output_nodes)} outputs, "
                f"expected {ACTION_COUNT} actions"
            )
        return network
