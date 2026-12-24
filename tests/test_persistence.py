from __future__ import annotations

import json
import pickle
import random

import neat
import pytest

from ai.agent_runner import EpisodeResult
from ai.config_loader import load_neat_config
from ai.evolution import GenerationStats
from ai.persistence import (
    BEST_GENOME_FILENAME,
    CHECKPOINT_PREFIX,
    METADATA_FILENAME,
    AtomicCheckpointer,
    CheckpointError,
    ConfigurationMismatchError,
    TrainingPersistence,
    config_differences,
    load_best_genome,
    load_metadata,
    neat_config_fingerprint,
    restore_population,
)
from ai.population_manager import PopulationManager


def _episode(progress: float = 0.5, completed: bool = False) -> EpisodeResult:
    return EpisodeResult(
        timesteps=12,
        distance_traveled=34.5,
        final_state="completed" if completed else "playing",
        stage=1,
        died=False,
        completed=completed,
        max_progress=progress,
    )


def _stats(generation: int, best: float, mean: float = 1.0, minimum: float = 0.5):
    return GenerationStats(
        generation=generation,
        best_fitness=best,
        mean_fitness=mean,
        min_fitness=minimum,
        species_count=2,
        evaluated=4,
        best_progress=0.5,
        completed=1,
    )


def _run_one_generation(population, fitness_by_key=None):
    fitness_by_key = fitness_by_key or {}

    def evaluate(genomes, config):
        for key, genome in genomes:
            genome.fitness = float(fitness_by_key.get(key, key + 1))

    population.run(evaluate, n=1)


def test_neat_config_fingerprint_is_stable_and_changes_with_config(
    small_neat_config_path, tmp_path
):
    original = load_neat_config(small_neat_config_path)
    first = neat_config_fingerprint(original)
    assert first == neat_config_fingerprint(original)

    changed_source = small_neat_config_path.read_text(encoding="utf-8").replace(
        "pop_size = 4", "pop_size = 5", 1
    )
    changed_path = tmp_path / "changed.ini"
    changed_path.write_text(changed_source, encoding="utf-8")
    changed = load_neat_config(changed_path)

    assert first != neat_config_fingerprint(changed)
    diff = config_differences(original, changed)
    assert "pop_size" in diff
    assert "4" in diff and "5" in diff


def test_persistence_writes_metadata_history_and_preserves_improving_best_genome(
    small_neat_config, tmp_path
):
    directory = tmp_path / "checkpoints" / "session"
    store = TrainingPersistence(
        directory,
        config=small_neat_config,
        seed=42,
        env_seed=7,
        max_steps=50,
    )

    first_genome = neat.DefaultGenome(10)
    first_genome.fitness = 12.5
    first_episode = _episode(0.6, completed=False)
    store.record_generation(
        _stats(0, best=12.5, mean=8.0, minimum=3.0),
        best_genome=first_genome,
        best_generation=0,
        best_fitness=12.5,
        best_episode=first_episode,
    )

    metadata_path = directory / METADATA_FILENAME
    assert metadata_path.is_file()
    metadata = load_metadata(directory)
    assert metadata["format_version"] == 1
    assert metadata["project"] == "super-mario-world-neat"
    assert metadata["neat_config_fingerprint"] == neat_config_fingerprint(
        small_neat_config
    )
    assert metadata["seed"] == 42
    assert metadata["env_seed"] == 7
    assert metadata["max_steps"] == 50
    assert metadata["current_generation"] == 1
    assert metadata["history"] == [
        {
            "generation": 0,
            "best_fitness": 12.5,
            "mean_fitness": 8.0,
            "min_fitness": 3.0,
            "species_count": 2,
            "evaluated": 4,
            "best_progress": 0.5,
            "completed": 1,
        }
    ]
    assert metadata["best_genome"]["key"] == 10
    assert metadata["best_genome"]["fitness"] == 12.5
    assert metadata["best_genome"]["generation"] == 0
    assert metadata["best_genome"]["episode"] == {
        "timesteps": 12,
        "distance_traveled": 34.5,
        "final_state": "playing",
        "stage": 1,
        "died": False,
        "completed": False,
        "max_progress": 0.6,
    }
    assert metadata["best_fitness"] == 12.5
    assert metadata["best_generation"] == 0
    assert metadata["checkpoint_created_at"] is None
    assert (directory / BEST_GENOME_FILENAME).is_file()
    snapshot = directory / metadata["best_genome"]["snapshot"]
    assert snapshot.is_file()
    loaded = load_best_genome(directory)
    assert loaded.key == 10
    assert loaded.fitness == 12.5

    best_bytes = (directory / BEST_GENOME_FILENAME).read_bytes()
    snapshots = sorted(directory.glob("best-genome-*.pkl"))
    assert len(snapshots) == 1

    store.record_generation(
        _stats(1, best=8.0, mean=5.0, minimum=1.0),
        best_genome=first_genome,
        best_generation=0,
        best_fitness=12.5,
        best_episode=first_episode,
    )
    metadata = load_metadata(directory)
    assert [item["generation"] for item in metadata["history"]] == [0, 1]
    assert len(metadata["best_history"]) == 1
    assert metadata["best_genome"]["generation"] == 0
    assert (directory / BEST_GENOME_FILENAME).read_bytes() == best_bytes

    second_genome = neat.DefaultGenome(20)
    second_genome.fitness = 20.0
    second_episode = _episode(1.0, completed=True)
    store.record_generation(
        _stats(2, best=20.0, mean=9.0, minimum=2.0),
        best_genome=second_genome,
        best_generation=2,
        best_fitness=20.0,
        best_episode=second_episode,
    )

    metadata = load_metadata(directory)
    assert metadata["current_generation"] == 3
    assert [item["generation"] for item in metadata["history"]] == [0, 1, 2]
    assert [item["fitness"] for item in metadata["best_history"]] == [12.5, 20.0]
    assert metadata["best_genome"]["key"] == 20
    assert metadata["best_genome"]["generation"] == 2
    assert metadata["best_fitness"] == 20.0
    assert len(list(directory.glob("best-genome-*.pkl"))) == 2
    assert not list(directory.glob("*.tmp"))
    loaded = load_best_genome(directory)
    assert loaded.key == 20
    assert loaded.fitness == 20.0
    with (directory / BEST_GENOME_FILENAME).open("rb") as handle:
        assert pickle.load(handle).key == 20


def test_persistence_deduplicates_history_for_repeated_generation(
    small_neat_config, tmp_path
):
    directory = tmp_path / "dedupe"
    store = TrainingPersistence(
        directory,
        config=small_neat_config,
        seed=1,
        env_seed=0,
        max_steps=10,
    )
    store.record_generation(
        _stats(0, best=1.0),
        best_genome=None,
        best_generation=None,
        best_fitness=None,
        best_episode=None,
    )
    store.record_generation(
        _stats(0, best=2.0),
        best_genome=None,
        best_generation=None,
        best_fitness=None,
        best_episode=None,
    )

    metadata = load_metadata(directory)
    assert len(metadata["history"]) == 1
    assert metadata["history"][0]["best_fitness"] == 2.0


def test_atomic_checkpointer_uses_official_format_and_restores_random_state(
    small_neat_config, tmp_path
):
    directory = tmp_path / "checkpoints"
    directory.mkdir()
    population = neat.Population(small_neat_config, seed=11)
    created = []

    checkpointer = AtomicCheckpointer(
        1,
        filename_prefix=str(directory / CHECKPOINT_PREFIX),
        on_checkpoint=lambda path, generation: created.append((path, generation)),
    )
    population.add_reporter(checkpointer)
    _run_one_generation(population)

    checkpoint_path = directory / f"{CHECKPOINT_PREFIX}1"
    assert checkpoint_path.is_file()
    assert created == [(checkpoint_path, 1)]
    assert population.generation == 1
    assert not list(directory.glob("*.tmp"))

    expected_keys = sorted(population.population)
    expected_fitness = {
        key: genome.fitness for key, genome in population.population.items()
    }
    expected_species = {
        species_id: sorted(members)
        for species_id, species in population.species.species.items()
        for members in [species.members]
    }
    expected_random_state = random.getstate()

    restored, saved_config = restore_population(checkpoint_path)
    assert restored.generation == 1
    assert sorted(restored.population) == expected_keys
    assert {
        key: genome.fitness for key, genome in restored.population.items()
    } == expected_fitness
    assert {
        species_id: sorted(species.members)
        for species_id, species in restored.species.species.items()
    } == expected_species
    assert random.getstate() == expected_random_state
    assert neat_config_fingerprint(saved_config) == neat_config_fingerprint(
        small_neat_config
    )
    assert restored.config.seed == small_neat_config.seed

    current_config = small_neat_config
    restored_with_new_config, _ = restore_population(
        checkpoint_path, current_config
    )
    assert restored_with_new_config.generation == 1
    assert random.getstate() == expected_random_state
    assert restored_with_new_config.config is current_config


def test_atomic_checkpointer_respects_interval_and_preserves_existing(
    small_neat_config, tmp_path
):
    directory = tmp_path / "interval"
    directory.mkdir()
    population = neat.Population(small_neat_config, seed=5)
    checkpointer = AtomicCheckpointer(
        2, filename_prefix=str(directory / CHECKPOINT_PREFIX)
    )
    population.add_reporter(checkpointer)
    _run_one_generation(population)
    assert not (directory / f"{CHECKPOINT_PREFIX}1").exists()
    _run_one_generation(population)
    checkpoint_path = directory / f"{CHECKPOINT_PREFIX}2"
    assert checkpoint_path.is_file()

    original_bytes = checkpoint_path.read_bytes()
    preserving = AtomicCheckpointer(
        1,
        filename_prefix=str(directory / CHECKPOINT_PREFIX),
        preserve_existing=True,
        last_generation=1,
    )
    other_population = neat.Population(small_neat_config, seed=999)
    other_population.add_reporter(preserving)
    preserving.save_checkpoint(
        other_population.config,
        other_population.population,
        other_population.species,
        2,
    )
    assert checkpoint_path.read_bytes() == original_bytes


def test_restore_population_reports_missing_and_corrupt_checkpoints(tmp_path):
    with pytest.raises(CheckpointError, match="not found"):
        restore_population(tmp_path / "missing")

    corrupt = tmp_path / "neat-checkpoint-1"
    corrupt.write_bytes(b"not a checkpoint")
    with pytest.raises(CheckpointError, match="corrupt"):
        restore_population(corrupt)


def test_load_metadata_reports_missing_and_invalid_metadata(tmp_path):
    with pytest.raises(CheckpointError, match="metadata"):
        load_metadata(tmp_path)

    metadata_path = tmp_path / METADATA_FILENAME
    metadata_path.write_text("{broken", encoding="utf-8")
    with pytest.raises(CheckpointError, match="metadata"):
        load_metadata(tmp_path)

    metadata_path.write_text(
        json.dumps(
            {
                "format_version": 999,
                "project": "super-mario-world-neat",
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(CheckpointError, match="format"):
        load_metadata(tmp_path)


def test_restored_population_manager_uses_existing_population(
    small_neat_config, tmp_path
):
    directory = tmp_path / "manager"
    directory.mkdir()
    population = neat.Population(small_neat_config, seed=11)
    checkpointer = AtomicCheckpointer(
        1, filename_prefix=str(directory / CHECKPOINT_PREFIX)
    )
    population.add_reporter(checkpointer)
    _run_one_generation(population)
    restored, _ = restore_population(directory / f"{CHECKPOINT_PREFIX}1")

    manager = PopulationManager(
        small_neat_config,
        seed=11,
        population=restored,
    )

    assert manager.population is restored
    assert manager.generation == 1
    assert manager.size == small_neat_config.pop_size
    assert manager.info()["generation"] == 1


def test_configuration_mismatch_error_is_checkpoint_error():
    assert issubclass(ConfigurationMismatchError, CheckpointError)
