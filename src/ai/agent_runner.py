from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import neat

from ai.config_loader import load_neat_config, validate_neat_config
from ai.neat_agent import NeatAgent
from ai.network_factory import NetworkFactory
from game.environment import Environment


@dataclass(frozen=True)
class EpisodeResult:
    timesteps: int
    distance_traveled: float
    final_state: str
    stage: int
    died: bool
    completed: bool
    max_progress: float


class AgentRunner:
    def __init__(
        self,
        config: neat.Config | str | Path | None = None,
        *,
        env: Environment | None = None,
        max_steps: int = 1000,
        seed: int | None = None,
    ):
        if config is None or isinstance(config, (str, Path)):
            config = load_neat_config(config)
        self.config = validate_neat_config(config)
        if isinstance(max_steps, bool) or not isinstance(max_steps, int):
            raise TypeError("max_steps must be an int")
        if max_steps <= 0:
            raise ValueError("max_steps must be positive")
        self.max_steps = max_steps
        if env is not None and seed is not None:
            env.reset(seed=seed)
        self.env = env if env is not None else Environment(seed=seed)
        self.network_factory = NetworkFactory(self.config)

    @property
    def seed(self) -> int | None:
        return self.env.seed

    def run_genome(
        self,
        genome: neat.DefaultGenome,
        *,
        seed: int | None = None,
        step_callback=None,
    ) -> EpisodeResult:
        network = self.network_factory.create_network(genome)
        agent = NeatAgent(network)
        self.env.reset(seed=seed)
        start_x = self.env.player.x
        max_progress = min(1.0, max(0.0, self.env.get_progress()))
        timesteps = 0

        if step_callback is not None:
            step_callback(
                self.env,
                timesteps,
                max_progress,
                float(self.env.player.x - start_x),
            )

        while (
            timesteps < self.max_steps
            and not self.env.done
            and not self.env.is_dead
        ):
            action = agent.act(self.env)
            self.env.step(action)
            timesteps += 1
            max_progress = max(
                max_progress,
                min(1.0, max(0.0, self.env.get_progress())),
            )
            if step_callback is not None:
                step_callback(
                    self.env,
                    timesteps,
                    max_progress,
                    float(self.env.player.x - start_x),
                )

        return EpisodeResult(
            timesteps=timesteps,
            distance_traveled=float(self.env.player.x - start_x),
            final_state=self.env.state.value,
            stage=self.env.level_index,
            died=self.env.is_dead,
            completed=self.env.is_completed,
            max_progress=max_progress,
        )
