from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Mapping

ANALYTICS_SCHEMA_VERSION = 1
_DEFAULT_NEAT_STAGNATION = 15


class AnalyticsValidationError(ValueError):
    pass


@dataclass(frozen=True)
class StagnationThresholds:
    best_fitness_generations: int = 10
    species_decline_generations: int = 5
    structural_diversity_decline_generations: int = 3

    def __post_init__(self):
        for name in (
            "best_fitness_generations",
            "species_decline_generations",
            "structural_diversity_decline_generations",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an int")
            if value <= 0:
                raise ValueError(f"{name} must be positive")


@dataclass(frozen=True)
class PopulationMetrics:
    population_size: int
    evaluated: int
    best_fitness: float | None
    mean_fitness: float | None
    min_fitness: float | None
    fitness_stddev: float | None
    fitness_improvement: float | None


@dataclass(frozen=True)
class EpisodeMetrics:
    episode_count: int
    best_progress: float | None
    mean_progress: float | None
    completed: int
    completion_rate: float | None
    death_count: int
    death_rate: float | None
    mean_timesteps: float | None


@dataclass(frozen=True)
class GenomeComplexityMetrics:
    average_node_count: float | None
    average_connection_count: float | None
    minimum_node_count: int | None
    maximum_node_count: int | None
    minimum_connection_count: int | None
    maximum_connection_count: int | None
    node_count_distribution: dict[str, int]
    connection_count_distribution: dict[str, int]


@dataclass(frozen=True)
class SpeciesSnapshot:
    id: int
    population_size: int
    best_fitness: float | None
    mean_fitness: float | None
    age_generations: int | None
    last_improved_generation: int | None
    stagnation_generations: int | None
    stagnant: bool | None
    representative_key: int | None
    member_keys: tuple[int, ...]


@dataclass(frozen=True)
class SpeciesMetrics:
    count: int
    species: tuple[SpeciesSnapshot, ...]
    largest_size: int | None
    smallest_size: int | None
    average_size: float | None
    size_distribution: dict[str, int]
    new_species: tuple[int, ...]
    disappeared_species: tuple[int, ...]
    new_species_count: int
    disappeared_species_count: int


@dataclass(frozen=True)
class DiversityMetrics:
    average_node_count: float | None
    average_connection_count: float | None
    distinct_structure_count: int
    structure_diversity_ratio: float | None
    species_population_distribution: dict[str, int]
    species_size_entropy: float | None


@dataclass(frozen=True)
class StagnationIndicators:
    generations_since_best_improvement: int
    best_fitness_stagnant: bool
    species_count_declined_generations: int
    species_count_declining: bool
    structural_diversity_declined_generations: int
    structural_diversity_declining: bool
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class GenerationAnalytics:
    generation: int
    population: PopulationMetrics
    episodes: EpisodeMetrics
    complexity: GenomeComplexityMetrics
    species: SpeciesMetrics
    diversity: DiversityMetrics
    stagnation: StagnationIndicators
    schema_version: int = ANALYTICS_SCHEMA_VERSION


def _finite_number(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def _clamped_progress(episode) -> float:
    return min(1.0, max(0.0, float(episode.max_progress)))


def _resolve_thresholds(thresholds) -> StagnationThresholds:
    if thresholds is None:
        return StagnationThresholds()
    if isinstance(thresholds, StagnationThresholds):
        return thresholds
    if isinstance(thresholds, Mapping):
        return StagnationThresholds(**dict(thresholds))
    raise TypeError("stagnation thresholds must be StagnationThresholds or a mapping")


def _collect_population(population, history) -> PopulationMetrics:
    fitnesses = [
        value
        for value in (
            _finite_number(getattr(genome, "fitness", None))
            for genome in population.values()
        )
        if value is not None
    ]
    if not fitnesses:
        return PopulationMetrics(
            population_size=len(population),
            evaluated=len(population),
            best_fitness=None,
            mean_fitness=None,
            min_fitness=None,
            fitness_stddev=None,
            fitness_improvement=None,
        )
    mean = sum(fitnesses) / len(fitnesses)
    variance = sum((value - mean) ** 2 for value in fitnesses) / len(fitnesses)
    best = max(fitnesses)
    improvement = None
    if history:
        previous = _finite_number(getattr(history[-1], "best_fitness", None))
        if previous is not None:
            improvement = best - previous
    return PopulationMetrics(
        population_size=len(population),
        evaluated=len(fitnesses),
        best_fitness=best,
        mean_fitness=mean,
        min_fitness=min(fitnesses),
        fitness_stddev=math.sqrt(variance),
        fitness_improvement=improvement,
    )


def _extract_episodes(population, results) -> list:
    if results is None:
        return []
    episodes = []
    for key in sorted(population):
        result = results.get(key) if hasattr(results, "get") else None
        if result is None:
            continue
        episode = getattr(result, "episode", None)
        if episode is None:
            continue
        if _finite_number(getattr(episode, "max_progress", None)) is None:
            continue
        episodes.append(episode)
    return episodes


def _collect_episodes(episodes) -> EpisodeMetrics:
    count = len(episodes)
    if count == 0:
        return EpisodeMetrics(
            episode_count=0,
            best_progress=None,
            mean_progress=None,
            completed=0,
            completion_rate=None,
            death_count=0,
            death_rate=None,
            mean_timesteps=None,
        )
    progress = [_clamped_progress(item) for item in episodes]
    completed = sum(1 for item in episodes if bool(item.completed))
    deaths = sum(1 for item in episodes if bool(item.died))
    timesteps = [
        float(item.timesteps)
        for item in episodes
        if _finite_number(getattr(item, "timesteps", None)) is not None
    ]
    return EpisodeMetrics(
        episode_count=count,
        best_progress=max(progress),
        mean_progress=sum(progress) / count,
        completed=completed,
        completion_rate=completed / count,
        death_count=deaths,
        death_rate=deaths / count,
        mean_timesteps=sum(timesteps) / len(timesteps) if timesteps else None,
    )


def _distribution(values) -> dict[str, int]:
    counts: dict[int, int] = {}
    for value in values:
        counts[int(value)] = counts.get(int(value), 0) + 1
    return {str(key): counts[key] for key in sorted(counts)}


def _collect_complexity(population) -> GenomeComplexityMetrics:
    node_counts = []
    connection_counts = []
    for genome in population.values():
        nodes = getattr(genome, "nodes", None)
        connections = getattr(genome, "connections", None)
        if nodes is not None:
            node_counts.append(len(nodes))
        if connections is not None:
            connection_counts.append(len(connections))
    if not node_counts and not connection_counts:
        return GenomeComplexityMetrics(
            average_node_count=None,
            average_connection_count=None,
            minimum_node_count=None,
            maximum_node_count=None,
            minimum_connection_count=None,
            maximum_connection_count=None,
            node_count_distribution={},
            connection_count_distribution={},
        )
    return GenomeComplexityMetrics(
        average_node_count=(
            sum(node_counts) / len(node_counts) if node_counts else None
        ),
        average_connection_count=(
            sum(connection_counts) / len(connection_counts)
            if connection_counts
            else None
        ),
        minimum_node_count=min(node_counts) if node_counts else None,
        maximum_node_count=max(node_counts) if node_counts else None,
        minimum_connection_count=(
            min(connection_counts) if connection_counts else None
        ),
        maximum_connection_count=(
            max(connection_counts) if connection_counts else None
        ),
        node_count_distribution=_distribution(node_counts),
        connection_count_distribution=_distribution(connection_counts),
    )


def _species_member_fitness(species) -> list[float]:
    values = []
    for member in getattr(species, "members", {}).values():
        fitness = _finite_number(getattr(member, "fitness", None))
        if fitness is not None:
            values.append(fitness)
    return values


def _max_stagnation(config) -> int | None:
    stagnation_config = getattr(config, "stagnation_config", None)
    value = getattr(stagnation_config, "max_stagnation", None)
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _collect_species(
    config, species_set, generation: int, previous_species_ids
) -> SpeciesMetrics:
    species_map = getattr(species_set, "species", {}) or {}
    snapshots = []
    sizes = []
    current_ids = []
    max_stagnation = _max_stagnation(config)
    for species_id in sorted(species_map):
        species = species_map[species_id]
        members = getattr(species, "members", {}) or {}
        member_keys = tuple(sorted(int(key) for key in members))
        fitnesses = _species_member_fitness(species)
        created = getattr(species, "created", None)
        age = (
            max(0, generation - int(created))
            if isinstance(created, int) and not isinstance(created, bool)
            else None
        )
        last_improved = getattr(species, "last_improved", None)
        if not isinstance(last_improved, int) or isinstance(last_improved, bool):
            last_improved = created if isinstance(created, int) else None
        stagnation = (
            max(0, generation - last_improved)
            if last_improved is not None
            else None
        )
        stagnant = (
            stagnation >= max_stagnation
            if stagnation is not None and max_stagnation is not None
            else None
        )
        representative = getattr(species, "representative", None)
        representative_key = getattr(representative, "key", None)
        if not isinstance(representative_key, int) or isinstance(
            representative_key, bool
        ):
            representative_key = None
        size = len(members)
        sizes.append(size)
        current_ids.append(int(species_id))
        snapshots.append(
            SpeciesSnapshot(
                id=int(species_id),
                population_size=size,
                best_fitness=max(fitnesses) if fitnesses else None,
                mean_fitness=(
                    sum(fitnesses) / len(fitnesses) if fitnesses else None
                ),
                age_generations=age,
                last_improved_generation=last_improved,
                stagnation_generations=stagnation,
                stagnant=stagnant,
                representative_key=representative_key,
                member_keys=member_keys,
            )
        )
    previous = set(previous_species_ids or ())
    current_set = set(current_ids)
    if previous_species_ids is None:
        new_species = tuple(current_ids)
        disappeared_species: tuple[int, ...] = ()
    else:
        new_species = tuple(sorted(current_set - previous))
        disappeared_species = tuple(sorted(previous - current_set))
    return SpeciesMetrics(
        count=len(snapshots),
        species=tuple(snapshots),
        largest_size=max(sizes) if sizes else None,
        smallest_size=min(sizes) if sizes else None,
        average_size=sum(sizes) / len(sizes) if sizes else None,
        size_distribution=_distribution(sizes),
        new_species=new_species,
        disappeared_species=disappeared_species,
        new_species_count=len(new_species),
        disappeared_species_count=len(disappeared_species),
    )


def _entropy(distribution: dict[str, int]) -> float | None:
    total = sum(distribution.values())
    if total <= 0:
        return None
    entropy = 0.0
    for count in distribution.values():
        probability = count / total
        entropy -= probability * math.log2(probability)
    return entropy


def _collect_diversity(
    population, complexity: GenomeComplexityMetrics, species: SpeciesMetrics
) -> DiversityMetrics:
    structures = set()
    for genome in population.values():
        nodes = getattr(genome, "nodes", None)
        connections = getattr(genome, "connections", None)
        if nodes is not None or connections is not None:
            structures.add(
                (
                    len(nodes) if nodes is not None else None,
                    len(connections) if connections is not None else None,
                )
            )
    population_size = len(population)
    return DiversityMetrics(
        average_node_count=complexity.average_node_count,
        average_connection_count=complexity.average_connection_count,
        distinct_structure_count=len(structures),
        structure_diversity_ratio=(
            len(structures) / population_size if population_size else None
        ),
        species_population_distribution=dict(species.size_distribution),
        species_size_entropy=_entropy(species.size_distribution),
    )


def _decline_streak(values) -> int:
    if len(values) < 2:
        return 0
    count = 0
    for index in range(len(values) - 1, 0, -1):
        if values[index] < values[index - 1]:
            count += 1
        else:
            break
    return count


def _best_fitness_streak(values) -> int:
    if len(values) < 2:
        return 0
    count = 0
    for index in range(len(values) - 1, 0, -1):
        if values[index] <= values[index - 1]:
            count += 1
        else:
            break
    return count


def _collect_stagnation(
    history,
    analytics_history,
    generation: int,
    population_metrics: PopulationMetrics,
    species_metrics: SpeciesMetrics,
    diversity_metrics: DiversityMetrics,
    thresholds: StagnationThresholds,
) -> StagnationIndicators:
    best_values = [
        value
        for value in (
            _finite_number(getattr(item, "best_fitness", None)) for item in history
        )
        if value is not None
    ]
    if population_metrics.best_fitness is not None:
        best_values.append(population_metrics.best_fitness)
    best_generations = _best_fitness_streak(best_values)
    species_values = [
        int(getattr(item, "species_count"))
        for item in history
        if isinstance(getattr(item, "species_count", None), int)
        and not isinstance(getattr(item, "species_count", None), bool)
    ]
    species_values.append(species_metrics.count)
    species_generations = _decline_streak(species_values)
    diversity_values = [
        int(getattr(item.diversity, "distinct_structure_count"))
        for item in analytics_history
        if isinstance(
            getattr(getattr(item, "diversity", None), "distinct_structure_count", None),
            int,
        )
        and not isinstance(
            getattr(getattr(item, "diversity", None), "distinct_structure_count", None),
            bool,
        )
    ]
    diversity_values.append(diversity_metrics.distinct_structure_count)
    diversity_generations = _decline_streak(diversity_values)

    best_stagnant = best_generations >= thresholds.best_fitness_generations
    species_declining = species_generations >= thresholds.species_decline_generations
    diversity_declining = (
        diversity_generations
        >= thresholds.structural_diversity_decline_generations
    )
    warnings = []
    if best_stagnant:
        warnings.append(
            f"best fitness has not improved for {best_generations} consecutive generations"
        )
    if species_declining:
        warnings.append(
            f"species count has declined for {species_generations} consecutive generations"
        )
    if diversity_declining:
        warnings.append(
            "structural diversity has declined for "
            f"{diversity_generations} consecutive generations"
        )
    return StagnationIndicators(
        generations_since_best_improvement=best_generations,
        best_fitness_stagnant=best_stagnant,
        species_count_declined_generations=species_generations,
        species_count_declining=species_declining,
        structural_diversity_declined_generations=diversity_generations,
        structural_diversity_declining=diversity_declining,
        warnings=tuple(warnings),
    )


def collect_generation_analytics(
    config,
    population,
    species_set,
    results,
    *,
    generation: int,
    history=(),
    analytics_history=(),
    thresholds=None,
) -> GenerationAnalytics:
    if isinstance(generation, bool) or not isinstance(generation, int):
        raise TypeError("generation must be an int")
    if generation < 0:
        raise ValueError("generation must be non-negative")
    resolved_thresholds = _resolve_thresholds(thresholds)
    population_metrics = _collect_population(population, history)
    episodes = _collect_episodes(_extract_episodes(population, results))
    complexity = _collect_complexity(population)
    previous_species_ids = None
    if analytics_history:
        previous = analytics_history[-1]
        previous_species_ids = [item.id for item in previous.species.species]
    species_metrics = _collect_species(
        config, species_set, generation, previous_species_ids
    )
    diversity_metrics = _collect_diversity(
        population, complexity, species_metrics
    )
    stagnation = _collect_stagnation(
        history,
        analytics_history,
        generation,
        population_metrics,
        species_metrics,
        diversity_metrics,
        resolved_thresholds,
    )
    return GenerationAnalytics(
        generation=generation,
        population=population_metrics,
        episodes=episodes,
        complexity=complexity,
        species=species_metrics,
        diversity=diversity_metrics,
        stagnation=stagnation,
    )


def apply_analytics_to_stats(stats, analytics: GenerationAnalytics | None):
    if analytics is None:
        return stats
    return replace(
        stats,
        fitness_stddev=analytics.population.fitness_stddev,
        mean_progress=analytics.episodes.mean_progress,
        completion_rate=analytics.episodes.completion_rate,
        death_count=analytics.episodes.death_count,
        death_rate=analytics.episodes.death_rate,
        mean_timesteps=analytics.episodes.mean_timesteps,
        avg_node_count=analytics.complexity.average_node_count,
        avg_connection_count=analytics.complexity.average_connection_count,
        min_node_count=analytics.complexity.minimum_node_count,
        max_node_count=analytics.complexity.maximum_node_count,
        min_connection_count=analytics.complexity.minimum_connection_count,
        max_connection_count=analytics.complexity.maximum_connection_count,
        population_size=analytics.population.population_size,
        episode_count=analytics.episodes.episode_count,
        fitness_improvement=analytics.population.fitness_improvement,
        analytics=analytics,
    )


def analytics_to_dict(analytics: GenerationAnalytics) -> dict:
    return {
        "schema_version": ANALYTICS_SCHEMA_VERSION,
        "generation": int(analytics.generation),
        "population": {
            "population_size": analytics.population.population_size,
            "evaluated": analytics.population.evaluated,
            "best_fitness": analytics.population.best_fitness,
            "mean_fitness": analytics.population.mean_fitness,
            "min_fitness": analytics.population.min_fitness,
            "fitness_stddev": analytics.population.fitness_stddev,
            "fitness_improvement": analytics.population.fitness_improvement,
        },
        "episodes": {
            "episode_count": analytics.episodes.episode_count,
            "best_progress": analytics.episodes.best_progress,
            "mean_progress": analytics.episodes.mean_progress,
            "completed": analytics.episodes.completed,
            "completion_rate": analytics.episodes.completion_rate,
            "death_count": analytics.episodes.death_count,
            "death_rate": analytics.episodes.death_rate,
            "mean_timesteps": analytics.episodes.mean_timesteps,
        },
        "complexity": {
            "average_node_count": analytics.complexity.average_node_count,
            "average_connection_count": analytics.complexity.average_connection_count,
            "minimum_node_count": analytics.complexity.minimum_node_count,
            "maximum_node_count": analytics.complexity.maximum_node_count,
            "minimum_connection_count": analytics.complexity.minimum_connection_count,
            "maximum_connection_count": analytics.complexity.maximum_connection_count,
            "node_count_distribution": dict(
                analytics.complexity.node_count_distribution
            ),
            "connection_count_distribution": dict(
                analytics.complexity.connection_count_distribution
            ),
        },
        "species": {
            "count": analytics.species.count,
            "species": [
                {
                    "id": item.id,
                    "population_size": item.population_size,
                    "best_fitness": item.best_fitness,
                    "mean_fitness": item.mean_fitness,
                    "age_generations": item.age_generations,
                    "last_improved_generation": item.last_improved_generation,
                    "stagnation_generations": item.stagnation_generations,
                    "stagnant": item.stagnant,
                    "representative_key": item.representative_key,
                    "member_keys": list(item.member_keys),
                }
                for item in analytics.species.species
            ],
            "largest_size": analytics.species.largest_size,
            "smallest_size": analytics.species.smallest_size,
            "average_size": analytics.species.average_size,
            "size_distribution": dict(analytics.species.size_distribution),
            "new_species": list(analytics.species.new_species),
            "disappeared_species": list(analytics.species.disappeared_species),
            "new_species_count": analytics.species.new_species_count,
            "disappeared_species_count": analytics.species.disappeared_species_count,
        },
        "diversity": {
            "average_node_count": analytics.diversity.average_node_count,
            "average_connection_count": analytics.diversity.average_connection_count,
            "distinct_structure_count": analytics.diversity.distinct_structure_count,
            "structure_diversity_ratio": analytics.diversity.structure_diversity_ratio,
            "species_population_distribution": dict(
                analytics.diversity.species_population_distribution
            ),
            "species_size_entropy": analytics.diversity.species_size_entropy,
        },
        "stagnation": {
            "generations_since_best_improvement": (
                analytics.stagnation.generations_since_best_improvement
            ),
            "best_fitness_stagnant": analytics.stagnation.best_fitness_stagnant,
            "species_count_declined_generations": (
                analytics.stagnation.species_count_declined_generations
            ),
            "species_count_declining": analytics.stagnation.species_count_declining,
            "structural_diversity_declined_generations": (
                analytics.stagnation.structural_diversity_declined_generations
            ),
            "structural_diversity_declining": (
                analytics.stagnation.structural_diversity_declining
            ),
            "warnings": list(analytics.stagnation.warnings),
        },
    }


def _invalid(message: str):
    raise AnalyticsValidationError(f"invalid analytics metadata: {message}")


def _as_dict(value, name: str) -> dict:
    if not isinstance(value, dict):
        _invalid(f"{name} must be an object")
    return value


def _int_value(value, name: str, *, minimum: int | None = None, optional=False):
    if value is None and optional:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        _invalid(f"{name} must be an int")
    if minimum is not None and value < minimum:
        _invalid(f"{name} must be >= {minimum}")
    return value


def _number_value(value, name: str, *, optional=False):
    if value is None and optional:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _invalid(f"{name} must be a number")
    result = float(value)
    if not math.isfinite(result):
        _invalid(f"{name} must be finite")
    return result


def _bool_value(value, name: str, *, optional=False):
    if value is None and optional:
        return None
    if not isinstance(value, bool):
        _invalid(f"{name} must be a boolean")
    return value


def _count_distribution(value, name: str) -> dict[str, int]:
    data = _as_dict(value, name)
    result = {}
    for key, count in data.items():
        try:
            int_key = int(key)
        except (TypeError, ValueError):
            _invalid(f"{name} keys must be integer strings")
        if str(int_key) != str(key):
            _invalid(f"{name} keys must be canonical integer strings")
        result[str(int_key)] = _int_value(count, f"{name}.{key}", minimum=0)
    return result


def _int_list(value, name: str) -> tuple[int, ...]:
    if not isinstance(value, list):
        _invalid(f"{name} must be a list")
    return tuple(_int_value(item, f"{name} item", minimum=0) for item in value)


def analytics_from_dict(data) -> GenerationAnalytics:
    data = _as_dict(data, "analytics record")
    if data.get("schema_version") != ANALYTICS_SCHEMA_VERSION:
        raise AnalyticsValidationError(
            "unsupported analytics schema version: "
            f"{data.get('schema_version')!r}"
        )
    generation = _int_value(data.get("generation"), "generation", minimum=0)
    population_data = _as_dict(data.get("population"), "population")
    episodes_data = _as_dict(data.get("episodes"), "episodes")
    complexity_data = _as_dict(data.get("complexity"), "complexity")
    species_data = _as_dict(data.get("species"), "species")
    diversity_data = _as_dict(data.get("diversity"), "diversity")
    stagnation_data = _as_dict(data.get("stagnation"), "stagnation")

    population = PopulationMetrics(
        population_size=_int_value(
            population_data.get("population_size"),
            "population.population_size",
            minimum=0,
        ),
        evaluated=_int_value(
            population_data.get("evaluated"), "population.evaluated", minimum=0
        ),
        best_fitness=_number_value(
            population_data.get("best_fitness"), "population.best_fitness", optional=True
        ),
        mean_fitness=_number_value(
            population_data.get("mean_fitness"), "population.mean_fitness", optional=True
        ),
        min_fitness=_number_value(
            population_data.get("min_fitness"), "population.min_fitness", optional=True
        ),
        fitness_stddev=_number_value(
            population_data.get("fitness_stddev"),
            "population.fitness_stddev",
            optional=True,
        ),
        fitness_improvement=_number_value(
            population_data.get("fitness_improvement"),
            "population.fitness_improvement",
            optional=True,
        ),
    )
    episodes = EpisodeMetrics(
        episode_count=_int_value(
            episodes_data.get("episode_count"),
            "episodes.episode_count",
            minimum=0,
        ),
        best_progress=_number_value(
            episodes_data.get("best_progress"), "episodes.best_progress", optional=True
        ),
        mean_progress=_number_value(
            episodes_data.get("mean_progress"), "episodes.mean_progress", optional=True
        ),
        completed=_int_value(
            episodes_data.get("completed"), "episodes.completed", minimum=0
        ),
        completion_rate=_number_value(
            episodes_data.get("completion_rate"),
            "episodes.completion_rate",
            optional=True,
        ),
        death_count=_int_value(
            episodes_data.get("death_count"), "episodes.death_count", minimum=0
        ),
        death_rate=_number_value(
            episodes_data.get("death_rate"), "episodes.death_rate", optional=True
        ),
        mean_timesteps=_number_value(
            episodes_data.get("mean_timesteps"),
            "episodes.mean_timesteps",
            optional=True,
        ),
    )
    complexity = GenomeComplexityMetrics(
        average_node_count=_number_value(
            complexity_data.get("average_node_count"),
            "complexity.average_node_count",
            optional=True,
        ),
        average_connection_count=_number_value(
            complexity_data.get("average_connection_count"),
            "complexity.average_connection_count",
            optional=True,
        ),
        minimum_node_count=_int_value(
            complexity_data.get("minimum_node_count"),
            "complexity.minimum_node_count",
            minimum=0,
            optional=True,
        ),
        maximum_node_count=_int_value(
            complexity_data.get("maximum_node_count"),
            "complexity.maximum_node_count",
            minimum=0,
            optional=True,
        ),
        minimum_connection_count=_int_value(
            complexity_data.get("minimum_connection_count"),
            "complexity.minimum_connection_count",
            minimum=0,
            optional=True,
        ),
        maximum_connection_count=_int_value(
            complexity_data.get("maximum_connection_count"),
            "complexity.maximum_connection_count",
            minimum=0,
            optional=True,
        ),
        node_count_distribution=_count_distribution(
            complexity_data.get("node_count_distribution"),
            "complexity.node_count_distribution",
        ),
        connection_count_distribution=_count_distribution(
            complexity_data.get("connection_count_distribution"),
            "complexity.connection_count_distribution",
        ),
    )
    species_list = species_data.get("species")
    if not isinstance(species_list, list):
        _invalid("species.species must be a list")
    snapshots = []
    for item in species_list:
        item = _as_dict(item, "species entry")
        snapshots.append(
            SpeciesSnapshot(
                id=_int_value(item.get("id"), "species.id", minimum=0),
                population_size=_int_value(
                    item.get("population_size"), "species.population_size", minimum=0
                ),
                best_fitness=_number_value(
                    item.get("best_fitness"), "species.best_fitness", optional=True
                ),
                mean_fitness=_number_value(
                    item.get("mean_fitness"), "species.mean_fitness", optional=True
                ),
                age_generations=_int_value(
                    item.get("age_generations"),
                    "species.age_generations",
                    minimum=0,
                    optional=True,
                ),
                last_improved_generation=_int_value(
                    item.get("last_improved_generation"),
                    "species.last_improved_generation",
                    minimum=0,
                    optional=True,
                ),
                stagnation_generations=_int_value(
                    item.get("stagnation_generations"),
                    "species.stagnation_generations",
                    minimum=0,
                    optional=True,
                ),
                stagnant=_bool_value(
                    item.get("stagnant"), "species.stagnant", optional=True
                ),
                representative_key=_int_value(
                    item.get("representative_key"),
                    "species.representative_key",
                    minimum=0,
                    optional=True,
                ),
                member_keys=_int_list(item.get("member_keys"), "species.member_keys"),
            )
        )
    species = SpeciesMetrics(
        count=_int_value(species_data.get("count"), "species.count", minimum=0),
        species=tuple(snapshots),
        largest_size=_int_value(
            species_data.get("largest_size"),
            "species.largest_size",
            minimum=0,
            optional=True,
        ),
        smallest_size=_int_value(
            species_data.get("smallest_size"),
            "species.smallest_size",
            minimum=0,
            optional=True,
        ),
        average_size=_number_value(
            species_data.get("average_size"), "species.average_size", optional=True
        ),
        size_distribution=_count_distribution(
            species_data.get("size_distribution"), "species.size_distribution"
        ),
        new_species=_int_list(species_data.get("new_species"), "species.new_species"),
        disappeared_species=_int_list(
            species_data.get("disappeared_species"), "species.disappeared_species"
        ),
        new_species_count=_int_value(
            species_data.get("new_species_count"),
            "species.new_species_count",
            minimum=0,
        ),
        disappeared_species_count=_int_value(
            species_data.get("disappeared_species_count"),
            "species.disappeared_species_count",
            minimum=0,
        ),
    )
    diversity = DiversityMetrics(
        average_node_count=_number_value(
            diversity_data.get("average_node_count"),
            "diversity.average_node_count",
            optional=True,
        ),
        average_connection_count=_number_value(
            diversity_data.get("average_connection_count"),
            "diversity.average_connection_count",
            optional=True,
        ),
        distinct_structure_count=_int_value(
            diversity_data.get("distinct_structure_count"),
            "diversity.distinct_structure_count",
            minimum=0,
        ),
        structure_diversity_ratio=_number_value(
            diversity_data.get("structure_diversity_ratio"),
            "diversity.structure_diversity_ratio",
            optional=True,
        ),
        species_population_distribution=_count_distribution(
            diversity_data.get("species_population_distribution"),
            "diversity.species_population_distribution",
        ),
        species_size_entropy=_number_value(
            diversity_data.get("species_size_entropy"),
            "diversity.species_size_entropy",
            optional=True,
        ),
    )
    warnings_data = stagnation_data.get("warnings")
    if not isinstance(warnings_data, list) or not all(
        isinstance(item, str) for item in warnings_data
    ):
        _invalid("stagnation.warnings must be a list of strings")
    stagnation = StagnationIndicators(
        generations_since_best_improvement=_int_value(
            stagnation_data.get("generations_since_best_improvement"),
            "stagnation.generations_since_best_improvement",
            minimum=0,
        ),
        best_fitness_stagnant=_bool_value(
            stagnation_data.get("best_fitness_stagnant"),
            "stagnation.best_fitness_stagnant",
        ),
        species_count_declined_generations=_int_value(
            stagnation_data.get("species_count_declined_generations"),
            "stagnation.species_count_declined_generations",
            minimum=0,
        ),
        species_count_declining=_bool_value(
            stagnation_data.get("species_count_declining"),
            "stagnation.species_count_declining",
        ),
        structural_diversity_declined_generations=_int_value(
            stagnation_data.get("structural_diversity_declined_generations"),
            "stagnation.structural_diversity_declined_generations",
            minimum=0,
        ),
        structural_diversity_declining=_bool_value(
            stagnation_data.get("structural_diversity_declining"),
            "stagnation.structural_diversity_declining",
        ),
        warnings=tuple(warnings_data),
    )
    return GenerationAnalytics(
        generation=generation,
        population=population,
        episodes=episodes,
        complexity=complexity,
        species=species,
        diversity=diversity,
        stagnation=stagnation,
        schema_version=ANALYTICS_SCHEMA_VERSION,
    )
