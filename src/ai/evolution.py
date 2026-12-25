from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import neat

from ai.agent_runner import EpisodeResult
from ai.behavior import coerce_thresholds as coerce_behavior_thresholds
from ai.analytics import (
    AnalyticsValidationError,
    GenerationAnalytics,
    StagnationThresholds,
    apply_analytics_to_stats,
    collect_generation_analytics,
)
from ai.config_loader import load_neat_config, validate_neat_config
from ai.evaluator import Evaluator
from ai.persistence import (
    CHECKPOINT_PREFIX,
    AtomicCheckpointer,
    CheckpointError,
    ConfigurationMismatchError,
    TrainingPersistence,
    load_metadata,
    restore_training_state,
)
from ai.population_manager import PopulationManager

_UNSET = object()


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
    fitness_stddev: float | None = None
    mean_progress: float | None = None
    completion_rate: float | None = None
    death_count: int | None = None
    death_rate: float | None = None
    mean_timesteps: float | None = None
    avg_node_count: float | None = None
    avg_connection_count: float | None = None
    min_node_count: int | None = None
    max_node_count: int | None = None
    min_connection_count: int | None = None
    max_connection_count: int | None = None
    population_size: int | None = None
    episode_count: int | None = None
    fitness_improvement: float | None = None
    analytics: object | None = None


@dataclass(frozen=True)
class TrainingResult:
    generations_run: int
    stats: tuple[GenerationStats, ...]
    best_genome: neat.DefaultGenome | None
    best_generation: int | None
    best_fitness: float | None
    best_episode: EpisodeResult | None
    interrupted: bool
    checkpoint_dir: str | None = None
    latest_checkpoint: str | None = None


class TrainingReporter(neat.reporting.BaseReporter):
    def __init__(
        self,
        evaluator: Evaluator,
        observer=None,
        *,
        history=None,
        best_genome: neat.DefaultGenome | None = None,
        best_generation: int | None = None,
        best_fitness: float | None = None,
        best_episode: EpisodeResult | None = None,
        persistence: TrainingPersistence | None = None,
        analytics_history=None,
        stagnation_thresholds: StagnationThresholds | None = None,
    ):
        self.evaluator = evaluator
        self.observer = observer
        self.history: list[GenerationStats] = list(history or ())
        self.analytics_history: list[GenerationAnalytics] = list(
            analytics_history or ()
        )
        self.stagnation_thresholds = (
            stagnation_thresholds
            if stagnation_thresholds is not None
            else StagnationThresholds()
        )
        self.generation: int | None = None
        self.best_genome = best_genome
        self.best_genome_key = (
            best_genome.key if best_genome is not None else None
        )
        self.best_generation = best_generation
        self.best_fitness = best_fitness
        self.best_episode = best_episode
        self.persistence = persistence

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
        generation = int(self.generation)
        stats = GenerationStats(
            generation=generation,
            best_fitness=max(fitnesses),
            mean_fitness=sum(fitnesses) / len(fitnesses),
            min_fitness=min(fitnesses),
            species_count=len(species.species),
            evaluated=len(population),
            best_progress=best_progress,
            completed=completed,
        )
        analytics = collect_generation_analytics(
            config,
            population,
            species,
            results,
            generation=generation,
            history=self.history,
            analytics_history=self.analytics_history,
            thresholds=self.stagnation_thresholds,
        )
        stats = apply_analytics_to_stats(stats, analytics)
        self.history.append(stats)
        self.analytics_history.append(analytics)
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
        if self.persistence is not None:
            behavior_episodes = []
            for key in sorted(results):
                behavior = getattr(results[key].episode, "behavior", None)
                if behavior is not None:
                    behavior_episodes.append((key, behavior))
            self.persistence.record_generation(
                stats,
                best_genome=self.best_genome,
                best_generation=self.best_generation,
                best_fitness=self.best_fitness,
                best_episode=self.best_episode,
                analytics=analytics,
                behavior_episodes=behavior_episodes or None,
            )
        if self.persistence is not None and self.persistence.experiment is not None:
            self._notify_experiment_observer(self.persistence.experiment)
        if self.observer is not None:
            self.observer.generation_finished(stats)

    def _notify_experiment_observer(self, experiment) -> None:
        if self.observer is None:
            return
        setter = getattr(self.observer, "set_experiment", None)
        if callable(setter):
            setter(dict(experiment.record))


class EvolutionTrainer:
    def __init__(
        self,
        config: neat.Config | str | Path | None = None,
        *,
        generations: int = 10,
        neat_seed: int | None = None,
        env_seed: int | object = _UNSET,
        max_steps: int | object = _UNSET,
        observer=None,
        checkpoint_dir: str | Path | None = None,
        checkpoint_every: int | object = _UNSET,
        resume: str | Path | None = None,
        stagnation_thresholds=None,
        experiment=None,
        collect_behavior: bool = False,
        behavior_thresholds=None,
    ):
        if isinstance(generations, bool) or not isinstance(generations, int):
            raise TypeError("generations must be an int")
        if generations <= 0:
            raise ValueError("generations must be positive")
        if neat_seed is not None and (
            isinstance(neat_seed, bool) or not isinstance(neat_seed, int)
        ):
            raise TypeError("neat_seed must be an int or None")
        if env_seed is not _UNSET and (
            isinstance(env_seed, bool) or not isinstance(env_seed, int)
        ):
            raise TypeError("env_seed must be an int")
        if max_steps is not _UNSET:
            if isinstance(max_steps, bool) or not isinstance(max_steps, int):
                raise TypeError("max_steps must be an int")
            if max_steps <= 0:
                raise ValueError("max_steps must be positive")
        if checkpoint_every is not _UNSET:
            if isinstance(checkpoint_every, bool) or not isinstance(
                checkpoint_every, int
            ):
                raise TypeError("checkpoint_every must be an int")
            if checkpoint_every <= 0:
                raise ValueError("checkpoint_every must be positive")
        if checkpoint_dir is not None and not isinstance(
            checkpoint_dir, (str, Path)
        ):
            raise TypeError("checkpoint_dir must be a path or None")
        if resume is not None and not isinstance(resume, (str, Path)):
            raise TypeError("resume must be a path or None")
        if stagnation_thresholds is None:
            stagnation_thresholds = StagnationThresholds()
        elif isinstance(stagnation_thresholds, Mapping):
            try:
                stagnation_thresholds = StagnationThresholds(
                    **dict(stagnation_thresholds)
                )
            except TypeError as exc:
                raise TypeError(
                    f"invalid stagnation thresholds: {exc}"
                ) from exc
        elif not isinstance(stagnation_thresholds, StagnationThresholds):
            raise TypeError(
                "stagnation_thresholds must be StagnationThresholds, a mapping, or None"
            )
        if not isinstance(collect_behavior, bool):
            raise TypeError("collect_behavior must be a bool")
        behavior_thresholds = coerce_behavior_thresholds(behavior_thresholds)

        self.generations = generations
        self.stagnation_thresholds = stagnation_thresholds
        self.collect_behavior = collect_behavior
        self.behavior_thresholds = behavior_thresholds
        self.experiment = experiment
        if experiment is not None and checkpoint_dir is None:
            checkpoint_dir = getattr(experiment, "directory", None)
        if resume is None:
            self._initialize_new(
                config,
                neat_seed=neat_seed,
                env_seed=0 if env_seed is _UNSET else env_seed,
                max_steps=1000 if max_steps is _UNSET else max_steps,
                observer=observer,
                checkpoint_dir=checkpoint_dir,
                checkpoint_every=(
                    1 if checkpoint_every is _UNSET else checkpoint_every
                ),
            )
        else:
            self._initialize_resume(
                config,
                resume=Path(resume),
                neat_seed=neat_seed,
                env_seed=env_seed,
                max_steps=max_steps,
                observer=observer,
                checkpoint_dir=checkpoint_dir,
                checkpoint_every=checkpoint_every,
            )

    def _configure_components(
        self,
        config: neat.Config,
        *,
        manager: PopulationManager,
        env_seed: int,
        max_steps: int,
        observer,
        history,
        best_genome,
        best_generation,
        best_fitness,
        best_episode,
        persistence: TrainingPersistence | None,
        analytics_history=None,
    ) -> None:
        self.config = config
        self.manager = manager
        self.observer = observer
        self.evaluator = Evaluator(
            self.config,
            env_seed=env_seed,
            max_steps=max_steps,
            observer=observer,
            collect_behavior=self.collect_behavior,
            behavior_thresholds=self.behavior_thresholds,
        )
        self.persistence = persistence
        self._initial_history_count = len(history)
        self.reporter = TrainingReporter(
            self.evaluator,
            observer=observer,
            history=history,
            best_genome=best_genome,
            best_generation=best_generation,
            best_fitness=best_fitness,
            best_episode=best_episode,
            persistence=persistence,
            analytics_history=analytics_history,
            stagnation_thresholds=self.stagnation_thresholds,
        )
        if observer is not None:
            loader = getattr(observer, "load_history", None)
            if callable(loader) and history:
                try:
                    loader(
                        history,
                        analytics_history=analytics_history or (),
                    )
                except TypeError:
                    loader(history)
            total_setter = getattr(observer, "set_total_generations", None)
            if callable(total_setter):
                total_setter(len(history) + self.generations)
            setter = getattr(observer, "set_experiment", None)
            if callable(setter) and self.experiment is not None:
                setter(dict(self.experiment.record))
        self.manager.population.add_reporter(self.reporter)

    def _notify_experiment(self) -> None:
        if self.experiment is None:
            return
        observer = getattr(self, "observer", None)
        if observer is not None:
            setter = getattr(observer, "set_experiment", None)
            if callable(setter):
                setter(dict(self.experiment.record))

    def _attach_checkpointer(
        self,
        *,
        checkpoint_every: int,
        last_generation: int,
        preserve_existing: bool,
    ) -> None:
        if self.persistence is None:
            return
        checkpointer = AtomicCheckpointer(
            checkpoint_every,
            filename_prefix=str(
                self.persistence.directory / CHECKPOINT_PREFIX
            ),
            preserve_existing=preserve_existing,
            last_generation=last_generation,
            on_checkpoint=self.persistence.note_checkpoint,
        )
        self.manager.population.add_reporter(checkpointer)

    def _initialize_new(
        self,
        config,
        *,
        neat_seed: int | None,
        env_seed: int,
        max_steps: int,
        observer,
        checkpoint_dir: str | Path | None,
        checkpoint_every: int,
    ) -> None:
        if config is None or isinstance(config, (str, Path)):
            config = load_neat_config(config)
        config = validate_neat_config(config)
        persistence = (
            TrainingPersistence(
                checkpoint_dir,
                config=config,
                seed=neat_seed,
                env_seed=env_seed,
                max_steps=max_steps,
                checkpoint_every=checkpoint_every,
                experiment=self.experiment,
            )
            if checkpoint_dir is not None
            else None
        )
        if self.experiment is not None and persistence is None:
            raise ValueError("experiment management requires persistence")
        manager = PopulationManager(config, seed=neat_seed)
        self._configure_components(
            config,
            manager=manager,
            env_seed=env_seed,
            max_steps=max_steps,
            observer=observer,
            history=(),
            best_genome=None,
            best_generation=None,
            best_fitness=None,
            best_episode=None,
            persistence=persistence,
            analytics_history=(),
        )
        self._attach_checkpointer(
            checkpoint_every=checkpoint_every,
            last_generation=0,
            preserve_existing=False,
        )
        if self.experiment is not None:
            self._validate_experiment_directory(persistence.directory)
            self.experiment.start()
            self._notify_experiment()

    def _validate_experiment_directory(self, directory: Path) -> None:
        experiment_directory = Path(self.experiment.directory)
        if experiment_directory.resolve() != Path(directory).resolve():
            raise ValueError(
                f"experiment directory {experiment_directory} does not match "
                f"checkpoint directory {directory}"
            )

    def _initialize_resume(
        self,
        config,
        *,
        resume: Path,
        neat_seed: int | None,
        env_seed: int | object,
        max_steps: int | object,
        observer,
        checkpoint_dir: str | Path | None,
        checkpoint_every: int | object,
    ) -> None:
        if not resume.is_file():
            raise CheckpointError(f"checkpoint file not found: {resume}")
        metadata = load_metadata(resume.parent)

        current_config = None
        if config is not None:
            if isinstance(config, (str, Path)):
                current_config = load_neat_config(config)
            else:
                current_config = validate_neat_config(config)

        if neat_seed is not None and neat_seed != metadata["seed"]:
            raise ConfigurationMismatchError(
                f"training seed {neat_seed} does not match checkpoint seed "
                f"{metadata['seed']}"
            )
        effective_seed = metadata["seed"] if neat_seed is None else neat_seed

        if env_seed is _UNSET:
            effective_env_seed = metadata["env_seed"]
        else:
            if env_seed != metadata["env_seed"]:
                raise ConfigurationMismatchError(
                    f"environment seed {env_seed} does not match checkpoint "
                    f"env_seed {metadata['env_seed']}"
                )
            effective_env_seed = env_seed

        if max_steps is _UNSET:
            effective_max_steps = metadata["max_steps"]
        else:
            if max_steps != metadata["max_steps"]:
                raise ConfigurationMismatchError(
                    f"max_steps {max_steps} does not match checkpoint "
                    f"max_steps {metadata['max_steps']}"
                )
            effective_max_steps = max_steps

        effective_checkpoint_every = (
            metadata["checkpoint_every"]
            if checkpoint_every is _UNSET
            else checkpoint_every
        )

        if checkpoint_dir is None:
            directory = resume.parent
        else:
            directory = Path(checkpoint_dir)
            if directory.resolve() != resume.parent.resolve():
                raise ValueError(
                    f"checkpoint directory {directory} does not match resume "
                    f"checkpoint directory {resume.parent}"
                )

        state = restore_training_state(
            resume,
            metadata=metadata,
            current_config=current_config,
        )
        experiment = self.experiment
        if experiment is None:
            from ai.experiments import load_experiment_or_none

            experiment = load_experiment_or_none(directory)
        if experiment is not None:
            self.experiment = experiment
            self._validate_experiment_directory(directory)
        persistence = TrainingPersistence(
            directory,
            config=state.config,
            seed=effective_seed,
            env_seed=effective_env_seed,
            max_steps=effective_max_steps,
            checkpoint_every=effective_checkpoint_every,
            history=state.history,
            analytics_history=state.analytics_history,
            behavior_history=state.behavior_history,
            behavior_schema_version=state.behavior_schema_version,
            behavior_artifacts=state.behavior_artifacts,
            best_history=state.best_history,
            current_generation=state.generation,
            latest_checkpoint=state.latest_checkpoint,
            checkpoint_created_at=state.checkpoint_created_at,
            experiment=experiment,
        )
        persistence.sync_latest_best()
        persistence.write_metadata()
        if experiment is not None:
            experiment.sync_from_training_metadata(persistence.metadata())
            experiment.start()
            self._notify_experiment()
        state.population.best_genome = state.best_genome

        manager = PopulationManager(
            state.config,
            seed=effective_seed,
            population=state.population,
        )
        self._configure_components(
            state.config,
            manager=manager,
            env_seed=effective_env_seed,
            max_steps=effective_max_steps,
            observer=observer,
            history=state.history,
            best_genome=state.best_genome,
            best_generation=state.best_generation,
            best_fitness=state.best_fitness,
            best_episode=state.best_episode,
            persistence=persistence,
            analytics_history=state.analytics_history,
        )
        self._attach_checkpointer(
            checkpoint_every=effective_checkpoint_every,
            last_generation=state.generation,
            preserve_existing=True,
        )

    def _evaluate_genomes(self, genomes, config) -> None:
        self.evaluator.evaluate_population(genomes)

    def run(self) -> TrainingResult:
        try:
            returned_best = self.manager.population.run(
                self._evaluate_genomes,
                n=self.generations,
            )
        except KeyboardInterrupt:
            if self.experiment is not None:
                self.experiment.finish("INTERRUPTED")
                self._notify_experiment()
            return self._result(interrupted=True)
        except Exception as exc:
            if self.experiment is not None:
                self.experiment.fail(exc)
                self._notify_experiment()
            raise
        if self.experiment is not None:
            self.experiment.finish("COMPLETED")
            self._notify_experiment()
        return self._result(interrupted=False, returned_best=returned_best)

    def _checkpoint_fields(self) -> dict[str, str | None]:
        if self.persistence is None:
            return {
                "checkpoint_dir": None,
                "latest_checkpoint": None,
            }
        latest = self.persistence.latest_checkpoint
        return {
            "checkpoint_dir": str(self.persistence.directory),
            "latest_checkpoint": (
                str(self.persistence.directory / latest)
                if latest is not None
                else None
            ),
        }

    def _result(
        self,
        *,
        interrupted: bool,
        returned_best: neat.DefaultGenome | None = None,
    ) -> TrainingResult:
        stats = tuple(self.reporter.history)
        generations_run = max(
            0, len(stats) - self._initial_history_count
        )
        checkpoint_fields = self._checkpoint_fields()
        if interrupted or returned_best is None:
            return TrainingResult(
                generations_run=generations_run,
                stats=stats,
                best_genome=self.reporter.best_genome,
                best_generation=self.reporter.best_generation,
                best_fitness=self.reporter.best_fitness,
                best_episode=self.reporter.best_episode,
                interrupted=True,
                **checkpoint_fields,
            )

        best_episode = (
            self.reporter.best_episode
            if self.reporter.best_genome_key == returned_best.key
            else None
        )
        return TrainingResult(
            generations_run=generations_run,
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
            **checkpoint_fields,
        )
