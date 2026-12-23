from __future__ import annotations

import math
from typing import TYPE_CHECKING, Sequence

from game.action_controller import ACTION_COUNT, ActionController
from game.observation import OBSERVATION_SIZE
from game.physics import Action

if TYPE_CHECKING:
    import neat

    from game.environment import Environment


class NeatAgent:
    def __init__(
        self,
        network: neat.nn.FeedForwardNetwork,
        action_controller: ActionController | None = None,
    ):
        input_count = len(network.input_nodes)
        if input_count != OBSERVATION_SIZE:
            raise ValueError(
                f"network has {input_count} inputs, expected {OBSERVATION_SIZE}"
            )
        output_count = len(network.output_nodes)
        if output_count != ACTION_COUNT:
            raise ValueError(
                f"network has {output_count} outputs, expected {ACTION_COUNT}"
            )
        self.network = network
        self.action_controller = action_controller or ActionController()

    def reset(self) -> None:
        self.action_controller.reset()

    def activate(self, observations: Sequence[float]) -> tuple[float, ...]:
        inputs = tuple(float(value) for value in observations)
        if len(inputs) != OBSERVATION_SIZE:
            raise ValueError(
                f"expected {OBSERVATION_SIZE} observations, got {len(inputs)}"
            )
        if not all(math.isfinite(value) for value in inputs):
            raise ValueError("observations must be finite")
        outputs = tuple(float(value) for value in self.network.activate(inputs))
        if len(outputs) != ACTION_COUNT:
            raise ValueError(
                f"network returned {len(outputs)} outputs, expected {ACTION_COUNT}"
            )
        if not all(math.isfinite(value) for value in outputs):
            raise ValueError("network outputs must be finite")
        return outputs

    def choose_action(self, observations: Sequence[float]) -> Action:
        return self.action_controller.to_action(self.activate(observations))

    def act(self, env: Environment) -> Action:
        return self.choose_action(env.get_observation_vector())
