from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import neat

from ai.agent_runner import EpisodeResult
from ai.config_loader import load_neat_config, validate_neat_config
from ai.evaluator import Evaluator
from ai.population_manager import PopulationManager


@dataclass(frozen=True)
class GenerationStats:
    generation: int
    best_fitness: float
    mean_fitness: float
    min_fitness: float
    species_count: int
    evaluated: int
    best_progress: float
    completed: int


@dataclass(frozen=True)
class TrainingResult:
    generations_run: int
    stats: tuple[GenerationStats, ...]
    best_genome: neat.DefaultGenome | None
    best_generation: int | None
    best_fitness: float | None
    best_episode: EpisodeResult | None
    interrupted: bool


class TrainingReporter(neat.reporting.BaseReporter):
    def __init__(self, evaluator: Evaluator, observer=None):
        self.evaluator = evaluator
        self.observer = observer
        self.history: list[GenerationStats] = []
        self.generation: int | None = None
        self.best_genome: neat.DefaultGenome | None = None
        self.best_genome_key: int | None = None
        self.best_generation: int | None = None
        self.best_fitness: float | None = None
        self.best_episode: EpisodeResult | None = None

    def start_generation(self, generation: int) -> None:
        self.generation = generation
        if self.observer is not None:
            self.observer.generation_started(
                generation,
                total_genomes=self.evaluator.config.pop_size,
            )

    def post_evaluate(
        self,
        config: neat.Config,
        population: dict[int, neat.DefaultGenome],
        species: neat.DefaultSpeciesSet,
        best_genome: neat.DefaultGenome,
    ) -> None:
        fitnesses = [float(genome.fitness) for genome in population.values()]
        results = self.evaluator.last_results
        episodes = [
            results[genome.key].episode for genome in population.values()
        ]
        best_progress = max(
            (min(1.0, max(0.0, item.max_progress)) for item in episodes),
            default=0.0,
        )
        completed = sum(1 for item in episodes if item.completed)
        stats = GenerationStats(
            generation=int(self.generation),
            best_fitness=max(fitnesses),
            mean_fitness=sum(fitnesses) / len(fitnesses),
            min_fitness=min(fitnesses),
            species_count=len(species.species),
            evaluated=len(population),
            best_progress=best_progress,
            completed=completed,
        )
        self.history.append(stats)
        print(
            f"Generation {stats.generation} | "
            f"best={stats.best_fitness:.4f} | "
            f"mean={stats.mean_fitness:.4f} | "
            f"min={stats.min_fitness:.4f} | "
            f"species={stats.species_count} | "
            f"evaluated={stats.evaluated} | "
            f"best_progress={stats.best_progress:.4f} | "
            f"completed={stats.completed}",
            flush=True,
        )

        if self.best_fitness is None or best_genome.fitness > self.best_fitness:
            self.best_fitness = float(best_genome.fitness)
            self.best_genome = best_genome
            self.best_genome_key = best_genome.key
            self.best_generation = int(self.generation)
            self.best_episode = results[best_genome.key].episode
        if self.observer is not None:
            self.observer.generation_finished(stats)


class EvolutionTrainer:
    def __init__(
        self,
        config: neat.Config | str | Path | None = None,
        *,
        generations: int = 10,
        neat_seed: int | None = None,
        env_seed: int = 0,
        max_steps: int = 1000,
        observer=None,
    ):
        if config is None or isinstance(config, (str, Path)):
            config = load_neat_config(config)
        self.config = validate_neat_config(config)
        if isinstance(generations, bool) or not isinstance(generations, int):
            raise TypeError("generations must be an int")
        if generations <= 0:
            raise ValueError("generations must be positive")
        if neat_seed is not None and (
            isinstance(neat_seed, bool) or not isinstance(neat_seed, int)
        ):
            raise TypeError("neat_seed must be an int or None")
        if isinstance(env_seed, bool) or not isinstance(env_seed, int):
            raise TypeError("env_seed must be an int")
        if isinstance(max_steps, bool) or not isinstance(max_steps, int):
            raise TypeError("max_steps must be an int")
        if max_steps <= 0:
            raise ValueError("max_steps must be positive")

        self.generations = generations
        self.manager = PopulationManager(self.config, seed=neat_seed)
        self.evaluator = Evaluator(
            self.config,
            env_seed=env_seed,
            max_steps=max_steps,
            observer=observer,
        )
        self.reporter = TrainingReporter(self.evaluator, observer=observer)
        self.manager.population.add_reporter(self.reporter)

    def _evaluate_genomes(self, genomes, config) -> None:
        self.evaluator.evaluate_population(genomes)

    def run(self) -> TrainingResult:
        try:
            returned_best = self.manager.population.run(
                self._evaluate_genomes,
                n=self.generations,
            )
        except KeyboardInterrupt:
            return self._result(interrupted=True)

        return self._result(interrupted=False, returned_best=returned_best)

    def _result(
        self,
        *,
        interrupted: bool,
        returned_best: neat.DefaultGenome | None = None,
    ) -> TrainingResult:
        stats = tuple(self.reporter.history)
        if interrupted or returned_best is None:
            return TrainingResult(
                generations_run=len(stats),
                stats=stats,
                best_genome=self.reporter.best_genome,
                best_generation=self.reporter.best_generation,
                best_fitness=self.reporter.best_fitness,
                best_episode=self.reporter.best_episode,
                interrupted=True,
            )

        best_episode = (
            self.reporter.best_episode
            if self.reporter.best_genome_key == returned_best.key
            else None
        )
        return TrainingResult(
            generations_run=len(stats),
            stats=stats,
            best_genome=returned_best,
            best_generation=self.reporter.best_generation,
            best_fitness=(
                float(returned_best.fitness)
                if returned_best.fitness is not None
                else None
            ),
            best_episode=best_episode,
            interrupted=False,
        )
