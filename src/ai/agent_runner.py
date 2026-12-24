from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import neat

from ai.behavior import BehaviorCollector, EpisodeBehavior, coerce_thresholds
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
    behavior: EpisodeBehavior | None = None


class AgentRunner:
    def __init__(
        self,
        config: neat.Config | str | Path | None = None,
        *,
        env: Environment | None = None,
        max_steps: int = 1000,
        seed: int | None = None,
        collect_behavior: bool = False,
        behavior_thresholds=None,
    ):
        if config is None or isinstance(config, (str, Path)):
            config = load_neat_config(config)
        self.config = validate_neat_config(config)
        if isinstance(max_steps, bool) or not isinstance(max_steps, int):
            raise TypeError("max_steps must be an int")
        if max_steps <= 0:
            raise ValueError("max_steps must be positive")
        self.max_steps = max_steps
        if not isinstance(collect_behavior, bool):
            raise TypeError("collect_behavior must be a bool")
        self.collect_behavior = collect_behavior
        self.behavior_thresholds = coerce_thresholds(behavior_thresholds)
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
        collector = None
        if self.collect_behavior:
            collector = BehaviorCollector(self.behavior_thresholds)
            collector.start(
                self.env,
                max_steps=self.max_steps,
                seed=seed if seed is not None else self.env.seed,
            )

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
            if collector is not None:
                collector.observe_step(self.env, step=timesteps, action=action)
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

        behavior = (
            collector.finish(
                self.env,
                timesteps=timesteps,
                died=self.env.is_dead,
                completed=self.env.is_completed,
                final_state=self.env.state.value,
            )
            if collector is not None
            else None
        )
        return EpisodeResult(
            timesteps=timesteps,
            distance_traveled=float(self.env.player.x - start_x),
            final_state=self.env.state.value,
            stage=self.env.level_index,
            died=self.env.is_dead,
            completed=self.env.is_completed,
            max_progress=max_progress,
            behavior=behavior,
        )
