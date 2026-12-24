from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import neat

from ai.agent_runner import AgentRunner, EpisodeResult
from ai.behavior import coerce_thresholds
from ai.config_loader import load_neat_config, validate_neat_config
from ai.fitness import compute_fitness


@dataclass(frozen=True)
class GenomeEvaluation:
    genome_key: int
    fitness: float
    episode: EpisodeResult


class Evaluator:
    def __init__(
        self,
        config: neat.Config | str | Path | None = None,
        *,
        env_seed: int = 0,
        max_steps: int = 1000,
        runner: AgentRunner | None = None,
        observer=None,
        collect_behavior: bool = False,
        behavior_thresholds=None,
    ):
        if config is None or isinstance(config, (str, Path)):
            config = load_neat_config(config)
        self.config = validate_neat_config(config)
        if isinstance(env_seed, bool) or not isinstance(env_seed, int):
            raise TypeError("env_seed must be an int")
        if isinstance(max_steps, bool) or not isinstance(max_steps, int):
            raise TypeError("max_steps must be an int")
        if max_steps <= 0:
            raise ValueError("max_steps must be positive")
        self.env_seed = env_seed
        self.max_steps = max_steps
        if not isinstance(collect_behavior, bool):
            raise TypeError("collect_behavior must be a bool")
        self.collect_behavior = collect_behavior
        self.behavior_thresholds = coerce_thresholds(behavior_thresholds)
        if runner is not None:
            if collect_behavior:
                try:
                    runner.collect_behavior = collect_behavior
                    runner.behavior_thresholds = self.behavior_thresholds
                except AttributeError:
                    pass
            self.runner = runner
        else:
            self.runner = AgentRunner(
                self.config,
                max_steps=max_steps,
                seed=env_seed,
                collect_behavior=collect_behavior,
                behavior_thresholds=self.behavior_thresholds,
            )
        self.last_results: dict[int, GenomeEvaluation] = {}
        self.observer = observer

    def _evaluate_genome(
        self,
        genome: neat.DefaultGenome,
        step_callback=None,
    ) -> GenomeEvaluation:
        if step_callback is None:
            episode = self.runner.run_genome(genome, seed=self.env_seed)
        else:
            episode = self.runner.run_genome(
                genome,
                seed=self.env_seed,
                step_callback=step_callback,
            )
        fitness = float(compute_fitness(episode, self.max_steps))
        genome.fitness = fitness
        return GenomeEvaluation(
            genome_key=genome.key,
            fitness=fitness,
            episode=episode,
        )

    def evaluate_genome(self, genome: neat.DefaultGenome) -> GenomeEvaluation:
        return self._evaluate_genome(genome)

    def evaluate_population(
        self,
        genomes: Iterable[tuple[int, neat.DefaultGenome]],
    ) -> dict[int, GenomeEvaluation]:
        ordered = list(genomes)
        total = len(ordered)
        results: dict[int, GenomeEvaluation] = {}
        for index, (_, genome) in enumerate(ordered):
            if self.observer is None:
                results[genome.key] = self.evaluate_genome(genome)
                continue

            self.observer.genome_started(
                genome.key,
                index,
                total,
                self.max_steps,
            )

            def step_callback(
                env,
                timesteps,
                max_progress,
                distance,
                *,
                genome_key=genome.key,
            ):
                self.observer.episode_step(
                    env,
                    genome_key,
                    timesteps,
                    max_progress,
                    distance,
                )

            evaluation = self._evaluate_genome(
                genome,
                step_callback=step_callback,
            )
            results[genome.key] = evaluation
            self.observer.genome_finished(evaluation, index, total)
        self.last_results = results
        return results
