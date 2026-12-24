from __future__ import annotations

import json

import pytest

from ai.agent_runner import EpisodeResult
from ai.analytics import ANALYTICS_SCHEMA_VERSION, analytics_to_dict
from ai.evaluator import GenomeEvaluation
from ai.evolution import EvolutionTrainer, GenerationStats
from ai.persistence import (
    CHECKPOINT_PREFIX,
    METADATA_FILENAME,
    CheckpointError,
    TrainingPersistence,
    load_metadata,
)
def _checkpoint_path(directory, generation):
    return directory / f"{CHECKPOINT_PREFIX}{generation}"


def _install_fake_fitness(trainer, fitness_by_generation, monkeypatch):
    def fake_evaluate(genomes):
        generation = trainer.manager.generation
        base, progress = fitness_by_generation(generation)
        results = {}
        for index, (key, genome) in enumerate(sorted(genomes)):
            fitness = float(base + index)
            episode = EpisodeResult(
                timesteps=index + 1,
                distance_traveled=float(index),
                final_state="playing",
                stage=1,
                died=False,
                completed=False,
                max_progress=progress,
            )
            genome.fitness = fitness
            results[key] = GenomeEvaluation(key, fitness, episode)
        trainer.evaluator.last_results = results

    monkeypatch.setattr(trainer.evaluator, "evaluate_population", fake_evaluate)


def test_trainer_persists_versioned_analytics_without_changing_legacy_history(
    small_neat_config, tmp_path, monkeypatch
):
    directory = tmp_path / "analytics"
    trainer = EvolutionTrainer(
        small_neat_config,
        generations=2,
        neat_seed=11,
        env_seed=5,
        max_steps=4,
        checkpoint_dir=directory,
    )
    _install_fake_fitness(
        trainer, lambda generation: (10.0 + generation, 0.5), monkeypatch
    )

    result = trainer.run()
    metadata = load_metadata(directory)

    assert metadata["analytics_schema_version"] == ANALYTICS_SCHEMA_VERSION
    assert [item["generation"] for item in metadata["analytics_history"]] == [0, 1]
    assert set(metadata["history"][0]) == {
        "generation",
        "best_fitness",
        "mean_fitness",
        "min_fitness",
        "species_count",
        "evaluated",
        "best_progress",
        "completed",
    }
    assert all(stat.analytics is not None for stat in result.stats)
    assert metadata["analytics_history"][0]["population"]["population_size"] == 4
    assert metadata["analytics_history"][0]["episodes"]["episode_count"] == 4
    assert metadata["analytics_history"][0]["episodes"]["completion_rate"] == 0.0
    assert metadata["analytics_history"][1]["population"]["fitness_improvement"] == pytest.approx(1.0)
    assert metadata["analytics_history"][1]["species"]["count"] >= 1
    assert metadata["analytics_history"][1]["complexity"]["average_node_count"] > 0
    assert metadata["analytics_history"][1]["diversity"]["distinct_structure_count"] >= 1


def test_saved_metadata_accepts_legacy_milestone_2_5_without_analytics(
    small_neat_config, tmp_path, monkeypatch
):
    directory = tmp_path / "legacy"
    trainer = EvolutionTrainer(
        small_neat_config,
        generations=1,
        neat_seed=11,
        env_seed=5,
        max_steps=4,
        checkpoint_dir=directory,
    )
    _install_fake_fitness(trainer, lambda generation: (5.0, 0.25), monkeypatch)
    trainer.run()
    path = directory / METADATA_FILENAME
    data = json.loads(path.read_text(encoding="utf-8"))
    data.pop("analytics_schema_version")
    data.pop("analytics_history")
    path.write_text(json.dumps(data), encoding="utf-8")

    metadata = load_metadata(directory)

    assert metadata["analytics_schema_version"] == 0
    assert metadata["analytics_history"] == []
    assert metadata["history"][0]["generation"] == 0


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("analytics_schema_version", 999, "unsupported analytics schema"),
        ("analytics_schema_version", "1", "analytics_schema_version"),
        ("analytics_history", {}, "analytics_history must be a list"),
    ],
)
def test_metadata_rejects_unsupported_or_malformed_analytics(
    small_neat_config, tmp_path, monkeypatch, field, value, match
):
    directory = tmp_path / "bad"
    trainer = EvolutionTrainer(
        small_neat_config,
        generations=1,
        checkpoint_dir=directory,
    )
    _install_fake_fitness(trainer, lambda generation: (2.0, 0.1), monkeypatch)
    trainer.run()
    path = directory / METADATA_FILENAME
    data = json.loads(path.read_text(encoding="utf-8"))
    data[field] = value
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(CheckpointError, match=match):
        load_metadata(directory)


def test_persistence_deduplicates_analytics_history(small_neat_config, tmp_path):
    directory = tmp_path / "dedupe"
    store = TrainingPersistence(
        directory,
        config=small_neat_config,
        seed=1,
        env_seed=0,
        max_steps=2,
    )
    stats = GenerationStats(
        generation=0,
        best_fitness=1.0,
        mean_fitness=0.5,
        min_fitness=0.1,
        species_count=1,
        evaluated=4,
        best_progress=0.0,
        completed=0,
    )
    from ai.analytics import collect_generation_analytics
    from ai.population_manager import PopulationManager

    manager = PopulationManager(small_neat_config, seed=1)
    analytics = collect_generation_analytics(
        small_neat_config,
        manager.population.population,
        manager.population.species,
        {},
        generation=0,
    )
    store.record_generation(
        stats,
        best_genome=None,
        best_generation=None,
        best_fitness=None,
        best_episode=None,
        analytics=analytics,
    )
    store.record_generation(
        stats,
        best_genome=None,
        best_generation=None,
        best_fitness=None,
        best_episode=None,
        analytics=analytics,
    )

    metadata = load_metadata(directory)
    assert len(metadata["history"]) == 1
    assert metadata["analytics_history"] == [analytics_to_dict(analytics)]


def test_resume_restores_and_trims_analytics_without_duplicates(
    small_neat_config, tmp_path, monkeypatch
):
    full = EvolutionTrainer(
        small_neat_config,
        generations=3,
        neat_seed=11,
        env_seed=5,
        max_steps=4,
        checkpoint_dir=tmp_path / "full",
    )
    _install_fake_fitness(full, lambda generation: (10.0 + generation, 0.5), monkeypatch)
    full_result = full.run()

    directory = tmp_path / "resume"
    original_trainer = EvolutionTrainer(
        small_neat_config,
        generations=3,
        neat_seed=11,
        env_seed=5,
        max_steps=4,
        checkpoint_dir=directory,
    )
    _install_fake_fitness(
        original_trainer,
        lambda generation: (10.0 + generation, 0.5),
        monkeypatch,
    )
    original_trainer.run()
    checkpoint = _checkpoint_path(directory, 1)

    resumed = EvolutionTrainer(
        small_neat_config,
        generations=2,
        resume=checkpoint,
    )
    _install_fake_fitness(
        resumed, lambda generation: (10.0 + generation, 0.5), monkeypatch
    )
    result = resumed.run()
    metadata = load_metadata(directory)

    assert [item["generation"] for item in metadata["history"]] == [0, 1, 2]
    assert [item["generation"] for item in metadata["analytics_history"]] == [0, 1, 2]
    assert [stat.generation for stat in result.stats] == [0, 1, 2]
    assert result.generations_run == 2
    assert all(stat.analytics is not None for stat in result.stats)
    assert len({item["generation"] for item in metadata["analytics_history"]}) == 3
    assert metadata["current_generation"] == 3
    assert result.stats == full_result.stats
    assert result.best_fitness == pytest.approx(full_result.best_fitness)


def test_resume_accepts_legacy_metadata_and_adds_analytics_after_resume(
    small_neat_config, tmp_path, monkeypatch
):
    directory = tmp_path / "legacy-resume"
    trainer = EvolutionTrainer(
        small_neat_config,
        generations=2,
        neat_seed=11,
        env_seed=5,
        max_steps=4,
        checkpoint_dir=directory,
    )
    _install_fake_fitness(trainer, lambda generation: (8.0 + generation, 0.5), monkeypatch)
    trainer.run()
    path = directory / METADATA_FILENAME
    data = json.loads(path.read_text(encoding="utf-8"))
    data.pop("analytics_schema_version")
    data.pop("analytics_history")
    path.write_text(json.dumps(data), encoding="utf-8")

    resumed = EvolutionTrainer(
        small_neat_config,
        generations=1,
        resume=_checkpoint_path(directory, 1),
    )
    _install_fake_fitness(resumed, lambda generation: (8.0 + generation, 0.5), monkeypatch)
    resumed.run()
    metadata = load_metadata(directory)

    assert metadata["analytics_schema_version"] == ANALYTICS_SCHEMA_VERSION
    assert [item["generation"] for item in metadata["history"]] == [0, 1]
    assert [item["generation"] for item in metadata["analytics_history"]] == [1]
    assert resumed.reporter.history[0].analytics is None
    assert resumed.reporter.history[1].analytics is not None
