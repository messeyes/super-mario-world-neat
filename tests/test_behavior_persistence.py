from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from ai.agent_runner import EpisodeResult
from ai.behavior import (
    BEHAVIOR_SCHEMA_VERSION,
    BehaviorCollector,
    BehaviorThresholds,
    MovementEvent,
    analyze_events,
    behavior_to_dict,
)
from ai.config_loader import load_neat_config
from ai.evolution import EvolutionTrainer, GenerationStats
from ai.experiments import create_experiment, load_experiment
from ai.persistence import (
    BEHAVIOR_ARTIFACT_DIR,
    CHECKPOINT_PREFIX,
    METADATA_FILENAME,
    CheckpointError,
    TrainingPersistence,
    behavior_artifact_path,
    load_behavior_artifact,
    load_episode_behavior,
    load_metadata,
)


def _stats(generation=0):
    return GenerationStats(
        generation=generation,
        best_fitness=1.0,
        mean_fitness=0.5,
        min_fitness=0.1,
        species_count=1,
        evaluated=4,
        best_progress=0.25,
        completed=0,
    )


def _behavior(step_count=2, *, seed=5):
    events = [
        MovementEvent(
            step=step,
            x=float(step * 10),
            y=0.0,
            vx=100.0,
            vy=0.0,
            direction="right",
            grounded=True,
            running=False,
        )
        for step in range(1, step_count + 1)
    ]
    return analyze_events(
        events,
        start_x=0.0,
        start_y=0.0,
        timesteps=step_count,
        max_steps=step_count,
        seed=seed,
    )


def test_persistence_writes_atomic_behavior_artifacts_and_summaries_only(
    small_neat_config, tmp_path
):
    directory = tmp_path / "behavior-store"
    store = TrainingPersistence(
        directory,
        config=small_neat_config,
        seed=3,
        env_seed=7,
        max_steps=2,
    )
    first = _behavior(2, seed=7)
    second = _behavior(1, seed=7)
    store.record_generation(
        _stats(0),
        best_genome=None,
        best_generation=None,
        best_fitness=None,
        best_episode=None,
        behavior_episodes={2: second, 1: first},
    )

    metadata = load_metadata(directory)
    assert metadata["behavior_schema_version"] == BEHAVIOR_SCHEMA_VERSION
    assert metadata["behavior_artifacts"] == BEHAVIOR_ARTIFACT_DIR
    assert len(metadata["behavior_history"]) == 1
    record = metadata["behavior_history"][0]
    assert record["generation"] == 0
    assert [item["genome_key"] for item in record["episodes"]] == [1, 2]
    assert all("events" not in item["summary"] for item in record["episodes"])
    metadata_text = (directory / METADATA_FILENAME).read_text(encoding="utf-8")
    assert '"events"' not in metadata_text
    assert '"timesteps"' in metadata_text

    artifact_1 = directory / "behavior" / "episode-g0-k1.json"
    artifact_2 = directory / "behavior" / "episode-g0-k2.json"
    assert artifact_1.is_file()
    assert artifact_2.is_file()
    assert behavior_artifact_path(directory, 0, 1) == artifact_1
    assert list(directory.rglob("*.tmp")) == []
    artifact_data = json.loads(artifact_1.read_text(encoding="utf-8"))
    assert len(artifact_data["events"]) == record["episodes"][0]["summary"]["timesteps"]
    assert load_behavior_artifact(directory, 0, 1) == first
    assert load_episode_behavior(artifact_2) == second

    store.record_generation(
        _stats(0),
        best_genome=None,
        best_generation=None,
        best_fitness=None,
        best_episode=None,
        behavior_episodes=[(1, second)],
    )
    replaced = load_metadata(directory)
    assert len(replaced["behavior_history"]) == 1
    assert [item["genome_key"] for item in replaced["behavior_history"][0]["episodes"]] == [1]
    assert load_behavior_artifact(directory, 0, 1) == second


def test_disabled_collection_preserves_empty_behavior_metadata_and_no_artifacts(
    small_neat_config, tmp_path
):
    directory = tmp_path / "disabled"
    trainer = EvolutionTrainer(
        small_neat_config,
        generations=1,
        neat_seed=1,
        env_seed=0,
        max_steps=2,
        checkpoint_dir=directory,
    )

    result = trainer.run()

    assert result.interrupted is False
    assert all(stat.analytics is not None for stat in result.stats)
    metadata = load_metadata(directory)
    assert metadata["behavior_schema_version"] == 0
    assert metadata["behavior_artifacts"] is None
    assert metadata["behavior_history"] == []
    assert not (directory / "behavior").exists()


def test_enabled_collection_persists_episode_artifacts_and_experiment_summary(
    small_neat_config, tmp_path
):
    directory = tmp_path / "experiment-behavior"
    store = create_experiment(
        directory=directory,
        name="behavior",
        config=small_neat_config,
        seed=11,
        env_seed=5,
        max_steps=2,
    )
    trainer = EvolutionTrainer(
        small_neat_config,
        generations=1,
        neat_seed=11,
        env_seed=5,
        max_steps=2,
        checkpoint_dir=directory,
        experiment=store,
        collect_behavior=True,
    )

    result = trainer.run()

    assert result.stats[0].generation == 0
    metadata = load_metadata(directory)
    assert metadata["behavior_schema_version"] == BEHAVIOR_SCHEMA_VERSION
    assert metadata["behavior_artifacts"] == BEHAVIOR_ARTIFACT_DIR
    assert [item["generation"] for item in metadata["behavior_history"]] == [0]
    episodes = metadata["behavior_history"][0]["episodes"]
    assert [item["genome_key"] for item in episodes] == sorted(
        item["genome_key"] for item in episodes
    )
    assert len(episodes) == 4
    for item in episodes:
        artifact = directory / item["artifact"]
        assert artifact.is_file()
        loaded = load_episode_behavior(artifact)
        assert loaded.timesteps == 2
        assert any(isinstance(event, MovementEvent) for event in loaded.events)
        assert "events" not in item["summary"]

    experiment = load_experiment(directory)
    assert experiment.record["behavior_schema_version"] == BEHAVIOR_SCHEMA_VERSION
    behavior = experiment.record["behavior"]
    assert behavior["schema_version"] == BEHAVIOR_SCHEMA_VERSION
    assert behavior["generation"] == 0
    assert behavior["episodes_analyzed"] == 4
    assert behavior["artifact_directory"] == BEHAVIOR_ARTIFACT_DIR
    assert behavior["training_metadata_key"] == "behavior_history"
    assert isinstance(behavior["pattern_counts"], dict)


def test_resume_preserves_and_trims_behavior_history_deterministically(
    small_neat_config, tmp_path
):
    full_dir = tmp_path / "full"
    full = EvolutionTrainer(
        small_neat_config,
        generations=3,
        neat_seed=11,
        env_seed=5,
        max_steps=2,
        checkpoint_dir=full_dir,
        collect_behavior=True,
    )
    full_result = full.run()

    resumed_dir = tmp_path / "resumed"
    original = EvolutionTrainer(
        small_neat_config,
        generations=3,
        neat_seed=11,
        env_seed=5,
        max_steps=2,
        checkpoint_dir=resumed_dir,
        collect_behavior=True,
    )
    original.run()
    resumed = EvolutionTrainer(
        small_neat_config,
        generations=2,
        resume=resumed_dir / f"{CHECKPOINT_PREFIX}1",
        collect_behavior=True,
    )
    resumed_result = resumed.run()

    assert resumed_result.stats == full_result.stats
    assert resumed_result.best_fitness == pytest.approx(full_result.best_fitness)
    full_metadata = load_metadata(full_dir)
    resumed_metadata = load_metadata(resumed_dir)
    assert [item["generation"] for item in resumed_metadata["behavior_history"]] == [
        0,
        1,
        2,
    ]
    assert resumed_metadata["behavior_history"] == full_metadata["behavior_history"]
    assert len(
        {item["generation"] for item in resumed_metadata["behavior_history"]}
    ) == 3
    for generation in range(3):
        for episode in full_metadata["behavior_history"][generation]["episodes"]:
            key = episode["genome_key"]
            full_artifact = load_behavior_artifact(full_dir, generation, key)
            resumed_artifact = load_behavior_artifact(resumed_dir, generation, key)
            assert resumed_artifact == full_artifact


def test_resume_from_earlier_checkpoint_trims_experiment_behavior_summary(
    small_neat_config, tmp_path
):
    directory = tmp_path / "rewind"
    store = create_experiment(
        directory=directory,
        name="rewind-behavior",
        config=small_neat_config,
        seed=11,
        env_seed=5,
        max_steps=2,
    )
    initial = EvolutionTrainer(
        small_neat_config,
        generations=3,
        neat_seed=11,
        env_seed=5,
        max_steps=2,
        checkpoint_dir=directory,
        experiment=store,
        collect_behavior=True,
    )
    initial.run()
    before = load_metadata(directory)
    assert [item["generation"] for item in before["behavior_history"]] == [0, 1, 2]
    assert load_experiment(directory).record["behavior"]["generation"] == 2

    resumed = EvolutionTrainer(
        small_neat_config,
        generations=1,
        resume=directory / f"{CHECKPOINT_PREFIX}1",
        collect_behavior=True,
    )
    resumed.run()
    after = load_metadata(directory)
    reloaded = load_experiment(directory)

    assert [item["generation"] for item in after["behavior_history"]] == [0, 1]
    assert reloaded.id == "rewind"
    assert reloaded.name == "rewind-behavior"
    assert reloaded.record["behavior"]["generation"] == 1
    assert reloaded.record["behavior"]["episodes_analyzed"] == 4


def test_legacy_metadata_and_experiment_load_and_resume_with_behavior(
    small_neat_config, tmp_path
):
    directory = tmp_path / "legacy"
    initial = EvolutionTrainer(
        small_neat_config,
        generations=2,
        neat_seed=11,
        env_seed=5,
        max_steps=2,
        checkpoint_dir=directory,
        collect_behavior=True,
    )
    initial.run()
    metadata_path = directory / METADATA_FILENAME
    metadata_data = json.loads(metadata_path.read_text(encoding="utf-8"))
    for key in (
        "behavior_schema_version",
        "behavior_artifacts",
        "behavior_history",
    ):
        metadata_data.pop(key)
    metadata_path.write_text(json.dumps(metadata_data), encoding="utf-8")

    loaded = load_metadata(directory)
    assert loaded["behavior_schema_version"] == 0
    assert loaded["behavior_artifacts"] is None
    assert loaded["behavior_history"] == []

    resumed = EvolutionTrainer(
        small_neat_config,
        generations=1,
        resume=directory / f"{CHECKPOINT_PREFIX}1",
        collect_behavior=True,
    )
    resumed.run()
    migrated = load_metadata(directory)
    assert migrated["behavior_schema_version"] == BEHAVIOR_SCHEMA_VERSION
    assert [item["generation"] for item in migrated["behavior_history"]] == [1]

    experiment_dir = tmp_path / "legacy-experiment"
    create_experiment(
        directory=experiment_dir,
        name="legacy",
        config=small_neat_config,
    )
    experiment_path = experiment_dir / "experiment.json"
    experiment_data = json.loads(experiment_path.read_text(encoding="utf-8"))
    experiment_data.pop("behavior_schema_version")
    experiment_data.pop("behavior")
    experiment_path.write_text(json.dumps(experiment_data), encoding="utf-8")
    legacy = load_experiment(experiment_dir)
    assert legacy.record["behavior_schema_version"] == 0
    assert legacy.record["behavior"] is None


def test_behavior_metadata_and_artifact_validation_errors(
    small_neat_config, tmp_path
):
    directory = tmp_path / "invalid"
    store = TrainingPersistence(
        directory,
        config=small_neat_config,
        seed=1,
        env_seed=0,
        max_steps=2,
    )
    store.record_generation(
        _stats(0),
        best_genome=None,
        best_generation=None,
        best_fitness=None,
        best_episode=None,
        behavior_episodes=[(1, _behavior())],
    )
    path = directory / METADATA_FILENAME
    original = json.loads(path.read_text(encoding="utf-8"))

    bad_cases = [
        (
            dict(original, behavior_schema_version=99),
            "unsupported behavior schema",
        ),
        (
            dict(original, behavior_schema_version=0),
            "requires behavior_schema_version",
        ),
        (
            dict(
                original,
                behavior_history=[
                    {
                        "generation": 0,
                        "episodes": [
                            {
                                **original["behavior_history"][0]["episodes"][0],
                                "artifact": "../escape.json",
                            }
                        ],
                    }
                ],
            ),
            "relative path",
        ),
    ]
    for data, message in bad_cases:
        path.write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(CheckpointError, match=message):
            load_metadata(directory)

    summary = original["behavior_history"][0]["episodes"][0]["summary"]
    raw_events_case = dict(original)
    raw_events_case["behavior_history"] = [
        {
            "generation": 0,
            "episodes": [
                {
                    **original["behavior_history"][0]["episodes"][0],
                    "summary": dict(summary, events=[{"kind": "movement"}]),
                }
            ],
        }
    ]
    path.write_text(json.dumps(raw_events_case), encoding="utf-8")
    with pytest.raises(CheckpointError, match="must not contain raw events"):
        load_metadata(directory)

    artifact = directory / "behavior" / "episode-g0-k1.json"
    artifact.write_text("{broken", encoding="utf-8")
    with pytest.raises(CheckpointError, match="invalid behavior artifact"):
        load_behavior_artifact(directory, 0, 1)
    artifact.unlink()
    with pytest.raises(CheckpointError, match="not found"):
        load_behavior_artifact(directory, 0, 1)


def test_collector_empty_incomplete_episode_has_safe_behavior():
    class EmptyEnv:
        player = type(
            "Player",
            (),
            {"x": 4.0, "y": 5.0, "width": 32, "height": 40, "vx": 0.0, "vy": 0.0, "on_ground": True},
        )()
        level = type("Level", (), {"obstacles": [], "holes": [], "ground_top": 460.0})()
        enemies = []
        events = []
        is_dead = False
        is_completed = False
        state = type("State", (), {"value": "playing"})()

    collector = BehaviorCollector()
    collector.start(EmptyEnv(), max_steps=1, seed=2)
    behavior = collector.finish(EmptyEnv(), timesteps=0)

    assert behavior.events[-1].kind == "episode_termination"
    assert behavior.events[-1].reason == "terminated"
    assert behavior.movement.sample_count == 0
    assert behavior.jumps.jumps == 0
    assert behavior.obstacles.encounters == 0
    assert behavior.enemies.encounters == 0
    assert behavior.patterns == ()


def test_cli_collect_behavior_headless_creates_artifacts_without_pygame(
    small_neat_config_path, tmp_path
):
    root = Path(__file__).resolve().parents[1]
    run_env = dict(os.environ)
    run_env["PYTHONPATH"] = str(root / "src")
    run_env.pop("DISPLAY", None)
    base = tmp_path / "experiments"
    script = "\n".join(
        [
            "import sys",
            "from ai import train",
            f"assert train.main(['--config', {str(small_neat_config_path)!r}, '--generations', '1', '--seed', '1', '--env-seed', '0', '--max-steps', '2', '--collect-behavior', '--experiment-name', 'behavior-cli', '--experiments-dir', {str(base)!r}]) == 0",
            "forbidden = ['pygame', 'ai.visualizer', 'ai.visualizer.training_viewer']",
            "assert not any(name in sys.modules for name in forbidden), [name for name in forbidden if name in sys.modules]",
        ]
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=root,
        env=run_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "Generation 0" in result.stdout
    assert "Traceback" not in result.stderr
    experiment_dir = base / "behavior-cli"
    metadata = load_metadata(experiment_dir)
    assert metadata["behavior_schema_version"] == BEHAVIOR_SCHEMA_VERSION
    assert len(metadata["behavior_history"][0]["episodes"]) == 4
    artifact = experiment_dir / metadata["behavior_history"][0]["episodes"][0]["artifact"]
    assert artifact.is_file()
    experiment = load_experiment(experiment_dir)
    assert experiment.record["behavior"]["episodes_analyzed"] == 4
