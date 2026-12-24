from __future__ import annotations

import json
import shutil

import pytest

from ai.behavior import (
    BEHAVIOR_SCHEMA_VERSION,
    BehaviorArtifactReader,
    BehaviorValidationError,
    EnemyEvent,
    EpisodeEvent,
    JumpEvent,
    MovementEvent,
    ObstacleEvent,
    analyze_events,
    read_episode_artifact,
    reader_for_experiment,
)
from ai.evolution import GenerationStats
from ai.persistence import (
    CheckpointError,
    TrainingPersistence,
    behavior_artifact_path,
    load_metadata,
)


def rich_events(*, direction_offset=0.0):
    return (
        MovementEvent(1, 0.0, 0.0, 50.0, -100.0, "right", False, False),
        JumpEvent("jump_start", 1, 0.0, 0.0, 1, start_step=1, start_x=0.0, start_y=0.0),
        MovementEvent(2, 10.0, -5.0, 50.0, -50.0, "right", False, True),
        ObstacleEvent(2, 10.0, -5.0, "pipe-1", "pipe", 40.0, "passed", 4, 40.0, 0.0),
        MovementEvent(3, 20.0, -2.0, 0.0, 0.0, "idle", True, False),
        JumpEvent("jump_release", 3, 20.0, -2.0, 1, start_step=1, start_x=0.0, duration=2, horizontal_displacement=20.0),
        EnemyEvent(3, 20.0, -2.0, "enemy-1", "walker", 30.0, 2.0, "no_collision", False, resolved_step=4, resolved_x=40.0, resolved_y=0.0),
        MovementEvent(4, 40.0 + direction_offset, 0.0, 50.0, 0.0, "right", True, False),
        JumpEvent("jump_landing", 4, 40.0 + direction_offset, 0.0, 1, start_step=1, start_x=0.0, end_x=40.0, end_y=0.0, duration=3, horizontal_displacement=40.0),
        MovementEvent(5, 45.0 + direction_offset, 0.0, -50.0, 0.0, "left", True, False),
        EpisodeEvent("episode_completion", 5, 45.0 + direction_offset, 0.0, "finish"),
    )


def rich_behavior(seed=7, *, direction_offset=0.0, timesteps=5):
    events = tuple(
        event
        for event in rich_events(direction_offset=direction_offset)
        if event.step <= timesteps
    )
    return analyze_events(
        events,
        start_x=0.0,
        start_y=0.0,
        timesteps=timesteps,
        max_steps=10,
        seed=seed,
        completed=bool(events) and events[-1].kind == "episode_completion",
        final_state="completed" if events and events[-1].kind == "episode_completion" else "playing",
    )


def _stats(generation=0):
    return GenerationStats(
        generation=generation,
        best_fitness=2.0,
        mean_fitness=1.0,
        min_fitness=0.5,
        species_count=1,
        evaluated=4,
        best_progress=0.5,
        completed=1,
    )


@pytest.fixture()
def artifact_dir(small_neat_config, tmp_path):
    directory = tmp_path / "experiment"
    store = TrainingPersistence(
        directory,
        config=small_neat_config,
        seed=11,
        env_seed=7,
        max_steps=10,
    )
    first = rich_behavior(seed=7)
    second = rich_behavior(seed=7, direction_offset=5.0)
    store.record_generation(
        _stats(0),
        best_genome=None,
        best_generation=None,
        best_fitness=None,
        best_episode=None,
        behavior_episodes={1: first, 2: second},
    )
    store.record_generation(
        _stats(1),
        best_genome=None,
        best_generation=None,
        best_fitness=None,
        best_episode=None,
        behavior_episodes={3: rich_behavior(seed=8, timesteps=2)},
    )
    return directory


def test_reader_selects_latest_or_specific_generation_and_episode(artifact_dir):
    reader = BehaviorArtifactReader(artifact_dir)
    assert reader.experiment_id == "experiment"
    assert reader.latest_generation == 1
    assert reader.generations() == (0, 1)
    assert [item.genome_key for item in reader.episodes()] == [3]
    assert [item.genome_key for item in reader.episodes(0)] == [1, 2]
    selected = reader.select()
    assert (selected.generation, selected.genome_key) == (1, 3)
    selected = reader.select(0, 2)
    assert selected.artifact == "behavior/episode-g0-k2.json"
    assert selected.summary["timesteps"] == 5
    assert "events" not in selected.summary
    with pytest.raises(CheckpointError, match="not found"):
        reader.select(0, 99)
    with pytest.raises(CheckpointError, match="no behavior episodes"):
        reader.select(0) if False else reader.select(99)
    loaded = reader.load(0, 2)
    assert loaded.behavior.timesteps == 5
    assert loaded.behavior.events
    assert loaded.genome_key == 2
    assert loaded.generation == 0
    assert reader.load_reference(reader.select(1, 3)).behavior.seed == 8


def test_reader_loads_one_artifact_without_modifying_files(artifact_dir):
    reader = BehaviorArtifactReader(artifact_dir)
    before = {
        path.name: path.read_bytes()
        for path in artifact_dir.glob("behavior/*.json")
    }
    loaded = reader.load(0, 1)
    after = {
        path.name: path.read_bytes()
        for path in artifact_dir.glob("behavior/*.json")
    }
    assert before == after
    assert loaded.behavior.events[0].kind == "movement"
    assert loaded.artifact_path == behavior_artifact_path(artifact_dir, 0, 1)
    assert load_metadata(artifact_dir)["behavior_history"][0]["episodes"][0]["genome_key"] == 1


def test_reader_handles_missing_and_corrupt_artifacts(artifact_dir):
    reader = BehaviorArtifactReader(artifact_dir)
    path = behavior_artifact_path(artifact_dir, 0, 1)
    path.write_text("{broken", encoding="utf-8")
    with pytest.raises(CheckpointError, match="invalid"):
        reader.load(0, 1)
    path.unlink()
    with pytest.raises(CheckpointError, match="not found"):
        reader.load(0, 1)
    missing = artifact_dir / "missing.json"
    with pytest.raises(CheckpointError, match="not found"):
        read_episode_artifact(missing)


def test_reader_rejects_unsupported_schema_and_shuffled_events(artifact_dir):
    reader = BehaviorArtifactReader(artifact_dir)
    path = behavior_artifact_path(artifact_dir, 0, 1)
    original = json.loads(path.read_text(encoding="utf-8"))
    unsupported = dict(original, schema_version=BEHAVIOR_SCHEMA_VERSION + 1)
    path.write_text(json.dumps(unsupported), encoding="utf-8")
    with pytest.raises(CheckpointError, match="behavior"):
        reader.load(0, 1)

    shuffled = json.loads(json.dumps(original))
    shuffled["events"][0], shuffled["events"][1] = (
        shuffled["events"][1],
        shuffled["events"][0],
    )
    path.write_text(json.dumps(shuffled), encoding="utf-8")
    with pytest.raises(BehaviorValidationError, match="ordered"):
        reader.load(0, 1)


def test_reader_accepts_optional_missing_fields_and_empty_episodes(
    small_neat_config, tmp_path
):
    directory = tmp_path / "empty"
    store = TrainingPersistence(
        directory,
        config=small_neat_config,
        seed=1,
        env_seed=0,
        max_steps=2,
    )
    empty = analyze_events(
        [], start_x=4.0, start_y=5.0, timesteps=0, max_steps=2, seed=1
    )
    store.record_generation(
        _stats(0),
        best_genome=None,
        best_generation=None,
        best_fitness=None,
        best_episode=None,
        behavior_episodes={1: empty},
    )
    reader = BehaviorArtifactReader(directory)
    loaded = reader.load()
    assert loaded.behavior.events == ()
    assert loaded.behavior.movement.sample_count == 0
    assert loaded.behavior.jumps.average_jump_duration is None
    raw = json.loads((directory / "behavior/episode-g0-k1.json").read_text())
    assert raw["seed"] == 1
    assert raw["events"] == []


def test_reader_for_experiment_resolves_directory(artifact_dir, tmp_path):
    reader = reader_for_experiment(str(artifact_dir), tmp_path)
    assert reader.directory == artifact_dir.resolve()


def test_reader_metadata_without_behavior_history_has_no_episodes(
    small_neat_config, tmp_path
):
    directory = tmp_path / "no-behavior"
    TrainingPersistence(
        directory, config=small_neat_config, seed=1, env_seed=0, max_steps=2
    ).record_generation(
        _stats(0),
        best_genome=None,
        best_generation=None,
        best_fitness=None,
        best_episode=None,
    )
    reader = BehaviorArtifactReader(directory)
    assert reader.generations() == ()
    assert reader.latest_generation is None
    assert reader.episodes() == ()
    with pytest.raises(CheckpointError, match="no behavior episodes"):
        reader.load()


def test_reader_accepts_omitted_optional_event_fields_and_load_path(
    small_neat_config, tmp_path
):
    from ai.behavior import analyze_events, behavior_to_dict

    behavior = analyze_events(
        [
            MovementEvent(1, 5.0, 0.0, 50.0, 0.0, "right", True, False),
            JumpEvent("jump_start", 1, 5.0, 0.0, 1, start_step=1, start_x=5.0),
            EpisodeEvent("episode_termination", 1, 5.0, 0.0, "max_steps"),
        ],
        start_x=0.0,
        start_y=0.0,
        timesteps=1,
        max_steps=1,
        seed=1,
    )
    raw = behavior_to_dict(behavior)
    jump = next(item for item in raw["events"] if item["kind"] == "jump_start")
    for key in (
        "start_step",
        "start_x",
        "start_y",
        "end_x",
        "end_y",
        "duration",
        "horizontal_displacement",
    ):
        jump.pop(key, None)
    raw.pop("seed")
    path = tmp_path / "episode-g0-k7.json"
    path.write_text(json.dumps(raw), encoding="utf-8")

    loaded = read_episode_artifact(path)
    jump_event = next(item for item in loaded.events if item.kind == "jump_start")
    assert jump_event.start_step is None
    assert jump_event.duration is None
    assert loaded.seed is None
    assert loaded.jumps.unlanded_jumps == 1

    reader = BehaviorArtifactReader(tmp_path)
    standalone = reader.load_path(path)
    assert standalone.generation == 0
    assert standalone.genome_key == 7
    assert standalone.behavior == loaded
