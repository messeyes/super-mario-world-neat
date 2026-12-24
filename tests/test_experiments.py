from __future__ import annotations

import csv
import json

import pytest

from ai.agent_runner import EpisodeResult
from ai.analytics import GenerationAnalytics, collect_generation_analytics
from ai.evaluator import GenomeEvaluation
from ai.config_loader import load_neat_config
from ai.evolution import EvolutionTrainer, GenerationStats
from ai.experiments import (
    EXPERIMENT_FILENAME,
    ExperimentError,
    STATUS_COMPLETED,
    STATUS_FAILED,
    STATUS_INTERRUPTED,
    STATUS_RUNNING,
    compare_experiments,
    create_experiment,
    export_comparison,
    format_comparison,
    format_experiment_list,
    list_experiments,
    load_experiment,
    load_or_adopt_experiment,
)
from ai.population_manager import PopulationManager
from ai.persistence import TrainingPersistence, load_metadata


def _stats(generation=0, best=1.0, mean=0.5, evaluated=4, completed=1):
    return GenerationStats(
        generation=generation,
        best_fitness=best,
        mean_fitness=mean,
        min_fitness=0.1,
        species_count=2,
        evaluated=evaluated,
        best_progress=0.5,
        completed=completed,
    )


def test_created_experiments_get_unique_safe_ids_and_never_overwrite(
    small_neat_config, tmp_path
):
    base = tmp_path / "checkpoints"

    first = create_experiment(
        base,
        name="Baseline Run!",
        config=small_neat_config,
        seed=42,
        env_seed=7,
        max_steps=100,
        checkpoint_every=2,
    )
    second = create_experiment(
        base,
        name="Baseline Run!",
        config=small_neat_config,
        seed=42,
        env_seed=7,
        max_steps=100,
    )

    assert first.id == "baseline-run"
    assert second.id == "baseline-run-2"
    assert first.id != second.id
    assert first.directory != second.directory
    assert first.directory.name == first.id
    assert second.directory.name == second.id
    assert first.name == second.name == "Baseline Run!"
    assert first.status == "CREATED"
    assert first.record["seed"] == 42
    assert first.record["env_seed"] == 7
    assert first.record["max_steps"] == 100
    assert first.record["checkpoint_every"] == 2
    assert first.record["neat_config_fingerprint"]
    assert first.record["training_config"]["population_size"] is not None
    assert (first.directory / EXPERIMENT_FILENAME).is_file()
    assert (second.directory / EXPERIMENT_FILENAME).is_file()
    assert list(first.directory.glob("*.tmp")) == []


def test_explicit_experiment_directory_rejects_existing_nonempty_metadata(
    small_neat_config, tmp_path
):
    directory = tmp_path / "explicit"
    store = create_experiment(
        directory=directory,
        name="explicit",
        config=small_neat_config,
    )

    with pytest.raises(ExperimentError, match="not empty"):
        create_experiment(
            directory=directory,
            name="explicit-again",
            config=small_neat_config,
        )
    assert load_experiment(directory).id == store.id == "explicit"


def test_lifecycle_statuses_and_summary_updates_are_atomic(
    small_neat_config, tmp_path
):
    base = tmp_path / "checkpoints"
    store = create_experiment(base, name="lifecycle", config=small_neat_config)
    manager = PopulationManager(small_neat_config, seed=3)
    analytics = collect_generation_analytics(
        small_neat_config,
        manager.population.population,
        manager.population.species,
        {},
        generation=0,
    )

    store.start()
    assert load_experiment(store.directory).status == STATUS_RUNNING
    store.record_generation(
        _stats(),
        analytics=analytics,
        current_generation=1,
        latest_checkpoint="neat-checkpoint-1",
    )
    loaded = load_experiment(store.directory)
    assert loaded.status == STATUS_RUNNING
    assert loaded.record["generations_executed"] == 1
    assert loaded.record["best_fitness"] == 1.0
    assert loaded.record["best_progress"] == 0.5
    assert loaded.record["evaluated"] == 4
    assert loaded.record["completed_episodes"] == 1
    assert loaded.record["completion_rate"] == pytest.approx(0.25)
    assert loaded.record["latest_checkpoint"] == "neat-checkpoint-1"
    assert loaded.record["species_count"] == 2
    assert loaded.record["average_node_count"] == analytics.complexity.average_node_count
    store.finish(STATUS_INTERRUPTED)
    assert load_experiment(store.directory).status == STATUS_INTERRUPTED
    store.fail("boom")
    assert load_experiment(store.directory).status == STATUS_FAILED
    assert load_experiment(store.directory).record["error"] == "boom"
    store.finish(STATUS_COMPLETED)
    assert load_experiment(store.directory).status == STATUS_COMPLETED


def test_listing_handles_missing_empty_legacy_and_malformed_records(
    small_neat_config, tmp_path
):
    base = tmp_path / "checkpoints"
    assert list_experiments(base) == []
    base.mkdir()
    good = create_experiment(base, name="good", config=small_neat_config)
    legacy_directory = base / "legacy"
    TrainingPersistence(
        legacy_directory,
        config=small_neat_config,
        seed=1,
        env_seed=0,
        max_steps=2,
    ).record_generation(
        _stats(),
        best_genome=None,
        best_generation=None,
        best_fitness=None,
        best_episode=None,
    )
    broken = base / "broken"
    broken.mkdir()
    (broken / EXPERIMENT_FILENAME).write_text("{broken", encoding="utf-8")

    summaries = list_experiments(base)
    by_id = {item["id"]: item for item in summaries}

    assert good.id in by_id
    assert by_id["legacy"]["status"] == "UNKNOWN"
    assert by_id["legacy"]["generations_executed"] == 1
    assert by_id["broken"]["status"] == "INVALID"
    assert "error" in by_id["broken"]
    text = format_experiment_list(summaries, base)
    assert "good" in text
    assert "legacy" in text
    assert "broken" in text
    assert "No experiments found" in format_experiment_list([], base)


def test_legacy_training_directory_can_be_adopted_and_resume_preserves_identity(
    small_neat_config, tmp_path, monkeypatch
):
    directory = tmp_path / "legacy-resume"
    initial = EvolutionTrainer(
        small_neat_config,
        generations=1,
        neat_seed=11,
        env_seed=5,
        max_steps=4,
        checkpoint_dir=directory,
    )
    initial.run()

    adopted = load_or_adopt_experiment(directory, name="adopted")
    assert adopted.id == "legacy-resume"
    assert adopted.name == "adopted"
    assert adopted.record["neat_config_fingerprint"]
    assert adopted.record["generations_executed"] == 1

    resumed = EvolutionTrainer(
        small_neat_config,
        generations=1,
        resume=directory / "neat-checkpoint-1",
    )
    result = resumed.run()
    reloaded = load_experiment(directory)

    assert result.interrupted is False
    assert reloaded.id == adopted.id
    assert reloaded.name == "adopted"
    assert reloaded.status == STATUS_COMPLETED
    assert reloaded.record["generations_executed"] == 2


def test_trainer_updates_experiment_and_interrupt_and_failure_statuses(
    small_neat_config, tmp_path, monkeypatch
):
    directory = tmp_path / "managed"
    store = create_experiment(
        directory=directory,
        name="managed",
        config=small_neat_config,
        seed=11,
        env_seed=5,
        max_steps=4,
    )
    trainer = EvolutionTrainer(
        small_neat_config,
        generations=2,
        neat_seed=11,
        env_seed=5,
        max_steps=4,
        checkpoint_dir=directory,
        experiment=store,
    )

    def interrupt(genomes):
        raise KeyboardInterrupt

    monkeypatch.setattr(trainer.evaluator, "evaluate_population", interrupt)
    result = trainer.run()
    interrupted = load_experiment(directory)
    assert result.interrupted is True
    assert interrupted.status == STATUS_INTERRUPTED
    assert interrupted.id == "managed"

    failing = create_experiment(
        tmp_path / "other",
        name="failing",
        config=small_neat_config,
    )
    trainer = EvolutionTrainer(
        small_neat_config,
        generations=1,
        checkpoint_dir=failing.directory,
        experiment=failing,
    )

    def fail(genomes):
        raise RuntimeError("evaluation exploded")

    monkeypatch.setattr(trainer.evaluator, "evaluate_population", fail)
    with pytest.raises(RuntimeError, match="evaluation exploded"):
        trainer.run()
    failed = load_experiment(failing.directory)
    assert failed.status == STATUS_FAILED
    assert "evaluation exploded" in failed.record["error"]


def test_experiment_comparison_reports_differences_and_exports(
    small_neat_config_path, small_neat_config, tmp_path
):
    changed_path = tmp_path / "changed.ini"
    changed_path.write_text(
        small_neat_config_path.read_text(encoding="utf-8").replace(
            "pop_size = 4", "pop_size = 5"
        ),
        encoding="utf-8",
    )
    changed_config = load_neat_config(changed_path)
    base = tmp_path / "checkpoints"
    first = create_experiment(
        base,
        name="first",
        config=small_neat_config,
        seed=42,
        env_seed=7,
        max_steps=100,
    )
    second = create_experiment(
        base,
        name="second",
        config=changed_config,
        seed=43,
        env_seed=7,
        max_steps=100,
    )
    first.record_generation(
        _stats(generation=0, best=10.0, mean=5.0, evaluated=4, completed=1),
        current_generation=1,
        latest_checkpoint="neat-checkpoint-1",
    )
    first.finish()
    second.start()
    second.record_generation(
        _stats(generation=0, best=12.0, mean=6.0, evaluated=5, completed=2),
        current_generation=1,
    )

    comparison = compare_experiments(
        [first.id, second.id],
        base,
    )
    assert [item["id"] for item in comparison["experiments"]] == [
        first.id,
        second.id,
    ]
    assert any("configurations" in warning for warning in comparison["warnings"])
    assert any("training seeds" in warning for warning in comparison["warnings"])
    assert any("incomplete" in warning for warning in comparison["warnings"])
    rendered = format_comparison(comparison)
    assert "NEAT configuration fingerprint" in rendered
    assert "Best fitness" in rendered
    assert "Completion rate" in rendered
    assert "10.0000" in rendered
    assert "Warnings:" in rendered

    json_path = tmp_path / "comparison.json"
    export_comparison(json_path, comparison)
    assert json.loads(json_path.read_text(encoding="utf-8"))["experiments"][0]["id"] == first.id
    csv_path = tmp_path / "comparison.csv"
    export_comparison(csv_path, comparison)
    rows = list(csv.DictReader(csv_path.read_text(encoding="utf-8").splitlines()))
    assert any(row["experiment_id"] == first.id and row["metric"] == "Best fitness" for row in rows)
    with pytest.raises(ExperimentError, match="unsupported"):
        export_comparison(tmp_path / "comparison.txt", comparison)


def test_compare_missing_metrics_show_unavailable_and_validate_inputs(tmp_path):
    base = tmp_path / "checkpoints"
    first = create_experiment(base, name="empty-one")
    second = create_experiment(base, name="empty-two")

    comparison = compare_experiments([str(first.directory), str(second.directory)], base)
    assert all(item["best_fitness"] is None for item in comparison["experiments"])
    rendered = format_comparison(comparison)
    assert "unavailable" in rendered

    with pytest.raises(ExperimentError, match="at least two"):
        compare_experiments([first.id], base)
    with pytest.raises(ExperimentError, match="not found"):
        compare_experiments([first.id, "missing"], base)


def test_load_experiment_rejects_corrupt_or_unsupported_metadata(tmp_path):
    directory = tmp_path / "bad"
    directory.mkdir()
    with pytest.raises(ExperimentError, match="not found"):
        load_experiment(directory)
    (directory / EXPERIMENT_FILENAME).write_text("{broken", encoding="utf-8")
    with pytest.raises(ExperimentError, match="invalid experiment metadata"):
        load_experiment(directory)
    (directory / EXPERIMENT_FILENAME).write_text(
        json.dumps(
            {
                "schema_version": 999,
                "id": "bad",
                "name": "bad",
                "status": "CREATED",
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ExperimentError, match="unsupported experiment schema"):
        load_experiment(directory)


def test_resume_from_earlier_checkpoint_trims_experiment_summary(
    small_neat_config, tmp_path, monkeypatch
):
    directory = tmp_path / "rewind"
    store = create_experiment(
        directory=directory,
        name="rewind",
        config=small_neat_config,
        seed=11,
        env_seed=5,
        max_steps=4,
    )
    initial = EvolutionTrainer(
        small_neat_config,
        generations=3,
        neat_seed=11,
        env_seed=5,
        max_steps=4,
        checkpoint_dir=directory,
        experiment=store,
    )

    def install(trainer):
        def fake_evaluate(genomes):
            generation = trainer.manager.generation
            results = {}
            for index, (key, genome) in enumerate(sorted(genomes)):
                fitness = float(generation * 10 + index)
                episode = EpisodeResult(
                    timesteps=4,
                    distance_traveled=1.0,
                    final_state="playing",
                    stage=1,
                    died=False,
                    completed=False,
                    max_progress=0.25,
                )
                genome.fitness = fitness
                results[key] = GenomeEvaluation(key, fitness, episode)
            trainer.evaluator.last_results = results

        monkeypatch.setattr(trainer.evaluator, "evaluate_population", fake_evaluate)

    install(initial)
    initial.run()
    before = load_experiment(directory)
    assert before.record["generations_executed"] == 3
    assert before.record["best_generation"] == 2

    resumed = EvolutionTrainer(
        small_neat_config,
        generations=1,
        resume=directory / "neat-checkpoint-1",
    )
    install(resumed)
    resumed.run()
    after = load_experiment(directory)
    assert after.id == before.id == "rewind"
    assert after.name == before.name == "rewind"
    assert after.record["generations_executed"] == 2
    assert after.record["best_generation"] == 1
    assert after.record["best_fitness"] == pytest.approx(13.0)
