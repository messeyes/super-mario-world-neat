from __future__ import annotations

import json
import shutil

import pytest

from ai.agent_runner import EpisodeResult
from ai.config_loader import load_neat_config
from ai.evaluator import GenomeEvaluation
from ai.evolution import EvolutionTrainer
from ai.persistence import (
    BEST_GENOME_FILENAME,
    CHECKPOINT_PREFIX,
    METADATA_FILENAME,
    CheckpointError,
    ConfigurationMismatchError,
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


def test_trainer_checkpoints_at_configured_interval_and_persists_history(
    small_neat_config, tmp_path
):
    directory = tmp_path / "run"
    trainer = EvolutionTrainer(
        small_neat_config,
        generations=3,
        neat_seed=11,
        env_seed=5,
        max_steps=4,
        checkpoint_dir=directory,
        checkpoint_every=2,
    )

    result = trainer.run()

    assert result.interrupted is False
    assert result.generations_run == 3
    assert result.checkpoint_dir == str(directory)
    assert result.latest_checkpoint == str(_checkpoint_path(directory, 2))
    assert [
        path.name
        for path in sorted(directory.glob(f"{CHECKPOINT_PREFIX}*"))
    ] == [f"{CHECKPOINT_PREFIX}2"]

    metadata = load_metadata(directory)
    assert metadata["seed"] == 11
    assert metadata["env_seed"] == 5
    assert metadata["max_steps"] == 4
    assert metadata["checkpoint_every"] == 2
    assert metadata["current_generation"] == 3
    assert [item["generation"] for item in metadata["history"]] == [0, 1, 2]
    assert metadata["latest_checkpoint"] == f"{CHECKPOINT_PREFIX}2"
    assert isinstance(metadata["checkpoint_created_at"], str)
    assert metadata["best_genome"] is not None
    assert metadata["best_fitness"] == result.best_fitness


def test_resume_recovers_deterministically_and_preserves_prior_checkpoints(
    small_neat_config, tmp_path, monkeypatch
):
    full = EvolutionTrainer(
        small_neat_config,
        generations=4,
        neat_seed=11,
        env_seed=5,
        max_steps=4,
        checkpoint_dir=tmp_path / "full",
    ).run()

    directory = tmp_path / "resume"
    trainer = EvolutionTrainer(
        small_neat_config,
        generations=4,
        neat_seed=11,
        env_seed=5,
        max_steps=4,
        checkpoint_dir=directory,
    )
    original_evaluate = trainer.evaluator.evaluate_population
    calls = 0

    def interrupt_before_third_generation(genomes):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise KeyboardInterrupt
        return original_evaluate(genomes)

    monkeypatch.setattr(
        trainer.evaluator,
        "evaluate_population",
        interrupt_before_third_generation,
    )

    interrupted = trainer.run()

    assert interrupted.interrupted is True
    assert interrupted.generations_run == 2
    assert [stat.generation for stat in interrupted.stats] == [0, 1]
    assert interrupted.latest_checkpoint == str(
        _checkpoint_path(directory, 2)
    )
    assert load_metadata(directory)["current_generation"] == 2
    before = {
        path.name: path.read_bytes()
        for path in directory.glob(f"{CHECKPOINT_PREFIX}*")
    }
    assert sorted(before) == [
        f"{CHECKPOINT_PREFIX}1",
        f"{CHECKPOINT_PREFIX}2",
    ]

    resumed_trainer = EvolutionTrainer(
        small_neat_config,
        resume=_checkpoint_path(directory, 2),
        generations=2,
        checkpoint_dir=directory,
    )
    resumed = resumed_trainer.run()

    assert resumed.interrupted is False
    assert resumed.generations_run == 2
    assert resumed_trainer.manager.generation == 4
    assert [stat.generation for stat in resumed.stats] == [0, 1, 2, 3]
    assert resumed.stats == full.stats
    assert resumed.best_generation == full.best_generation
    assert resumed.best_fitness == pytest.approx(full.best_fitness)
    assert resumed.best_genome.key == full.best_genome.key
    assert resumed.best_episode == full.best_episode

    metadata = load_metadata(directory)
    assert metadata["current_generation"] == 4
    assert [item["generation"] for item in metadata["history"]] == [0, 1, 2, 3]
    assert metadata["latest_checkpoint"] == f"{CHECKPOINT_PREFIX}4"
    assert resumed.latest_checkpoint == str(
        _checkpoint_path(directory, 4)
    )
    for name, payload in before.items():
        assert (directory / name).read_bytes() == payload
    assert sorted(
        path.name for path in directory.glob(f"{CHECKPOINT_PREFIX}*")
    ) == [
        f"{CHECKPOINT_PREFIX}{generation}" for generation in range(1, 5)
    ]


def test_resume_from_older_checkpoint_does_not_overwrite_later_checkpoints(
    small_neat_config, tmp_path
):
    directory = tmp_path / "rollback"
    original = EvolutionTrainer(
        small_neat_config,
        generations=3,
        neat_seed=3,
        env_seed=2,
        max_steps=3,
        checkpoint_dir=directory,
    ).run()
    checkpoint_files = {
        path.name: path.read_bytes()
        for path in directory.glob(f"{CHECKPOINT_PREFIX}*")
    }
    assert sorted(checkpoint_files) == [
        f"{CHECKPOINT_PREFIX}1",
        f"{CHECKPOINT_PREFIX}2",
        f"{CHECKPOINT_PREFIX}3",
    ]

    resumed = EvolutionTrainer(
        small_neat_config,
        resume=_checkpoint_path(directory, 1),
        generations=2,
        checkpoint_dir=directory,
    ).run()

    assert resumed.interrupted is False
    assert resumed.generations_run == 2
    assert [stat.generation for stat in resumed.stats] == [0, 1, 2]
    assert resumed.stats == original.stats
    for name, payload in checkpoint_files.items():
        assert (directory / name).read_bytes() == payload
    metadata = load_metadata(directory)
    assert metadata["current_generation"] == 3
    assert [item["generation"] for item in metadata["history"]] == [0, 1, 2]
    assert metadata["latest_checkpoint"] == f"{CHECKPOINT_PREFIX}3"


def test_resumed_training_preserves_best_when_later_generations_are_worse(
    small_neat_config, tmp_path, monkeypatch
):
    directory = tmp_path / "best"
    first = EvolutionTrainer(
        small_neat_config,
        generations=1,
        neat_seed=4,
        env_seed=0,
        max_steps=2,
        checkpoint_dir=directory,
    )
    _install_fake_fitness(
        first,
        lambda generation: (50.0, 0.25),
        monkeypatch,
    )
    first_result = first.run()
    first_key = first_result.best_genome.key
    assert first_result.best_fitness == pytest.approx(53.0)
    assert first_result.best_generation == 0

    resumed_trainer = EvolutionTrainer(
        small_neat_config,
        resume=_checkpoint_path(directory, 1),
        generations=1,
        checkpoint_dir=directory,
    )
    _install_fake_fitness(
        resumed_trainer,
        lambda generation: (1.0, 0.75),
        monkeypatch,
    )
    resumed = resumed_trainer.run()

    assert resumed.interrupted is False
    assert resumed.generations_run == 1
    assert [stat.generation for stat in resumed.stats] == [0, 1]
    assert resumed.stats[1].best_fitness == pytest.approx(4.0)
    assert resumed.best_generation == 0
    assert resumed.best_fitness == pytest.approx(53.0)
    assert resumed.best_genome.key == first_key
    assert resumed.best_episode == first_result.best_episode

    metadata = load_metadata(directory)
    assert metadata["current_generation"] == 2
    assert metadata["best_generation"] == 0
    assert metadata["best_fitness"] == pytest.approx(53.0)
    assert metadata["best_genome"]["key"] == first_key
    assert len(metadata["best_history"]) == 1
    assert len(list(directory.glob("best-genome-*.pkl"))) == 1


def test_resume_rejects_incompatible_training_settings_and_config(
    small_neat_config, small_neat_config_path, tmp_path
):
    directory = tmp_path / "compat"
    EvolutionTrainer(
        small_neat_config,
        generations=1,
        neat_seed=17,
        env_seed=9,
        max_steps=6,
        checkpoint_dir=directory,
    ).run()
    checkpoint = _checkpoint_path(directory, 1)

    with pytest.raises(ConfigurationMismatchError, match="env_seed"):
        EvolutionTrainer(
            small_neat_config,
            resume=checkpoint,
            generations=1,
            env_seed=10,
        )
    with pytest.raises(ConfigurationMismatchError, match="max_steps"):
        EvolutionTrainer(
            small_neat_config,
            resume=checkpoint,
            generations=1,
            max_steps=7,
        )
    with pytest.raises(ConfigurationMismatchError, match="seed"):
        EvolutionTrainer(
            small_neat_config,
            resume=checkpoint,
            generations=1,
            neat_seed=18,
        )

    changed_source = small_neat_config_path.read_text(encoding="utf-8").replace(
        "pop_size = 4", "pop_size = 5", 1
    )
    changed_path = tmp_path / "changed-neat.ini"
    changed_path.write_text(changed_source, encoding="utf-8")
    changed_config = load_neat_config(changed_path)
    with pytest.raises(ConfigurationMismatchError, match="pop_size"):
        EvolutionTrainer(
            changed_config,
            resume=checkpoint,
            generations=1,
        )


def test_resume_fails_clearly_for_missing_or_corrupt_artifacts(
    small_neat_config, tmp_path
):
    directory = tmp_path / "artifacts"
    EvolutionTrainer(
        small_neat_config,
        generations=1,
        neat_seed=2,
        env_seed=0,
        max_steps=2,
        checkpoint_dir=directory,
    ).run()
    checkpoint = _checkpoint_path(directory, 1)

    with pytest.raises(CheckpointError, match="not found"):
        EvolutionTrainer(
            small_neat_config,
            resume=_checkpoint_path(directory, 99),
            generations=1,
        )

    metadata = load_metadata(directory)
    snapshot = directory / metadata["best_genome"]["snapshot"]
    original_snapshot = snapshot.read_bytes()
    snapshot.unlink()
    with pytest.raises(CheckpointError, match="best genome file not found"):
        EvolutionTrainer(
            small_neat_config,
            resume=checkpoint,
            generations=1,
        )
    snapshot.write_bytes(original_snapshot)

    original_checkpoint = checkpoint.read_bytes()
    checkpoint.write_bytes(b"corrupt checkpoint")
    with pytest.raises(CheckpointError, match="corrupt"):
        EvolutionTrainer(
            small_neat_config,
            resume=checkpoint,
            generations=1,
        )
    checkpoint.write_bytes(original_checkpoint)

    metadata_path = directory / METADATA_FILENAME
    original_metadata = metadata_path.read_text(encoding="utf-8")
    metadata_path.write_text("{broken", encoding="utf-8")
    with pytest.raises(CheckpointError, match="metadata"):
        EvolutionTrainer(
            small_neat_config,
            resume=checkpoint,
            generations=1,
        )
    metadata_path.write_text(original_metadata, encoding="utf-8")

    other_directory = tmp_path / "other"
    EvolutionTrainer(
        small_neat_config,
        generations=2,
        neat_seed=2,
        env_seed=0,
        max_steps=2,
        checkpoint_dir=other_directory,
    ).run()
    shutil.copy(
        _checkpoint_path(other_directory, 2),
        _checkpoint_path(directory, 2),
    )
    with pytest.raises(CheckpointError, match="older than checkpoint"):
        EvolutionTrainer(
            small_neat_config,
            resume=_checkpoint_path(directory, 2),
            generations=1,
        )


def test_resume_rejects_invalid_metadata_without_starting_fresh(
    small_neat_config, tmp_path
):
    directory = tmp_path / "bad-metadata"
    EvolutionTrainer(
        small_neat_config,
        generations=1,
        neat_seed=1,
        env_seed=0,
        max_steps=2,
        checkpoint_dir=directory,
    ).run()
    metadata_path = directory / METADATA_FILENAME
    data = json.loads(metadata_path.read_text(encoding="utf-8"))
    data["format_version"] = 2
    metadata_path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(CheckpointError, match="format"):
        EvolutionTrainer(
            small_neat_config,
            resume=_checkpoint_path(directory, 1),
            generations=1,
        )


def test_interrupt_before_any_completed_generation_creates_no_metadata_or_checkpoint(
    small_neat_config, tmp_path, monkeypatch
):
    directory = tmp_path / "empty"
    trainer = EvolutionTrainer(
        small_neat_config,
        generations=2,
        neat_seed=1,
        env_seed=0,
        max_steps=2,
        checkpoint_dir=directory,
    )

    def interrupt(genomes):
        raise KeyboardInterrupt

    monkeypatch.setattr(trainer.evaluator, "evaluate_population", interrupt)

    result = trainer.run()

    assert result.interrupted is True
    assert result.generations_run == 0
    assert result.stats == ()
    assert result.best_genome is None
    assert result.checkpoint_dir == str(directory)
    assert result.latest_checkpoint is None
    assert not (directory / METADATA_FILENAME).exists()
    assert not (directory / BEST_GENOME_FILENAME).exists()
    assert list(directory.glob(f"{CHECKPOINT_PREFIX}*")) == []
