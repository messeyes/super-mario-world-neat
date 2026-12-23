from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import neat

from ai.agent_runner import AgentRunner, EpisodeResult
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
        self.runner = (
            runner
            if runner is not None
            else AgentRunner(self.config, max_steps=max_steps, seed=env_seed)
        )
        self.last_results: dict[int, GenomeEvaluation] = {}

    def evaluate_genome(self, genome: neat.DefaultGenome) -> GenomeEvaluation:
        episode = self.runner.run_genome(genome, seed=self.env_seed)
        fitness = float(compute_fitness(episode, self.max_steps))
        genome.fitness = fitness
        return GenomeEvaluation(
            genome_key=genome.key,
            fitness=fitness,
            episode=episode,
        )

    def evaluate_population(
        self,
        genomes: Iterable[tuple[int, neat.DefaultGenome]],
    ) -> dict[int, GenomeEvaluation]:
        results: dict[int, GenomeEvaluation] = {}
        for _, genome in genomes:
            results[genome.key] = self.evaluate_genome(genome)
        self.last_results = results
        return results
