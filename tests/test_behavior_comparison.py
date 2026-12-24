from __future__ import annotations

import pytest

from ai.behavior import (
    BehaviorValidationError,
    EnemyEvent,
    EpisodeComparisonEntry,
    LoadedBehaviorEpisode,
    MovementEvent,
    ObstacleEvent,
    analyze_events,
    compare_episode_behaviors,
    summarize_episode_entry,
)
from tests.test_behavior_reader import rich_behavior


def test_comparison_summarizes_multiple_episodes_and_missing_metrics():
    first = rich_behavior(seed=7)
    second = rich_behavior(seed=7, direction_offset=15.0)
    comparison = compare_episode_behaviors(
        [
            EpisodeComparisonEntry(
                behavior=first,
                label="first",
                fitness=12.5,
                progress=0.25,
                config_fingerprint="abc",
            ),
            {
                "behavior": second,
                "label": "second",
                "fitness": 15.0,
                "progress": 0.5,
                "config_fingerprint": "abc",
            },
        ]
    )
    assert comparison["schema_version"] == 1
    first_row, second_row = comparison["episodes"]
    assert first_row["label"] == "first"
    assert first_row["fitness"] == pytest.approx(12.5)
    assert first_row["progress"] == pytest.approx(0.25)
    assert first_row["completed"] is True
    assert first_row["jump_count"] == 1
    assert first_row["landed_jump_fraction"] == pytest.approx(1.0)
    assert first_row["idle_fraction"] == pytest.approx(0.2)
    assert first_row["backward_steps"] == 1
    assert first_row["backward_fraction"] == pytest.approx(0.2)
    assert first_row["obstacle_encounters"] == 1
    assert first_row["obstacle_pass_rate"] == pytest.approx(1.0)
    assert first_row["obstacle_collision_rate"] == pytest.approx(0.0)
    assert first_row["enemy_encounters"] == 1
    assert first_row["enemy_no_collision_encounters"] == 1
    assert first_row["enemy_confirmed_collisions"] == 0
    assert first_row["enemy_confirmed_avoidances"] is None
    assert first_row["patterns"] == ()
    assert second_row["total_distance"] > first_row["total_distance"]

    missing = compare_episode_behaviors([first, second])
    assert all(item["fitness"] is None for item in missing["episodes"])
    assert all(item["progress"] is None for item in missing["episodes"])
    assert any("unavailable" in warning for warning in missing["warnings"])
    assert missing["episodes"][0]["obstacle_encounters"] == 1
    field_keys = [field["key"] for field in missing["fields"]]
    for key in (
        "fitness",
        "progress",
        "completed",
        "total_distance",
        "movement_efficiency",
        "idle_fraction",
        "backward_steps",
        "jump_count",
        "landed_jump_fraction",
        "obstacle_pass_rate",
        "obstacle_collision_rate",
        "enemy_encounters",
        "enemy_confirmed_collisions",
        "patterns",
        "pattern_counts",
    ):
        assert key in field_keys


def test_comparison_warns_on_incompatible_seeds_configs_steps_and_lengths():
    first = rich_behavior(seed=7)
    second = rich_behavior(seed=8, timesteps=4)
    comparison = compare_episode_behaviors(
        [
            EpisodeComparisonEntry(
                behavior=first,
                label="one",
                config_fingerprint="config-a",
                max_steps=10,
            ),
            EpisodeComparisonEntry(
                behavior=second,
                label="two",
                config_fingerprint="config-b",
                max_steps=20,
            ),
        ]
    )
    rendered = "\n".join(comparison["warnings"])
    assert "configuration fingerprints differ" in rendered
    assert "seeds" in rendered
    assert "maximum step limits" in rendered
    assert "episode lengths" in rendered
    assert "not directly equivalent" in rendered


def test_comparison_preserves_unavailable_outcomes_and_empty_episode():
    empty = analyze_events(
        [], start_x=0.0, start_y=0.0, timesteps=0, max_steps=5, seed=1
    )
    one = analyze_events(
        [MovementEvent(1, 5.0, 0.0, 50.0, 0.0, "right", True, False)],
        start_x=0.0,
        start_y=0.0,
        timesteps=1,
        max_steps=5,
        seed=1,
    )
    comparison = compare_episode_behaviors([empty, one])
    empty_row, one_row = comparison["episodes"]
    assert empty_row["timesteps"] == 0
    assert empty_row["idle_fraction"] is None
    assert empty_row["backward_fraction"] is None
    assert empty_row["landed_jump_fraction"] is None
    assert empty_row["obstacle_pass_rate"] is None
    assert empty_row["obstacle_collision_rate"] is None
    assert empty_row["jump_count"] == 0
    assert empty_row["enemy_confirmed_avoidances"] is None
    assert one_row["idle_fraction"] == pytest.approx(0.0)
    assert one_row["landed_jump_fraction"] is None
    assert one_row["obstacle_pass_rate"] is None
    assert any("episode lengths" in warning for warning in comparison["warnings"])


def test_comparison_counts_patterns_and_handles_loaded_and_invalid_entries():
    behavior = rich_behavior()
    loaded = LoadedBehaviorEpisode(
        experiment_dir=__import__("pathlib").Path("/tmp/experiment"),
        generation=0,
        genome_key=4,
        artifact_path=__import__("pathlib").Path(
            "/tmp/experiment/behavior/episode-g0-k4.json"
        ),
        behavior=behavior,
        summary={},
    )
    comparison = compare_episode_behaviors([loaded])
    row = comparison["episodes"][0]
    assert row["label"] == "experiment:g0:k4"
    assert row["generation"] == 0
    assert row["genome_key"] == 4
    assert row["fitness"] is None
    assert summarize_episode_entry(loaded) == row

    with pytest.raises(BehaviorValidationError, match="at least one"):
        compare_episode_behaviors([])
    with pytest.raises(BehaviorValidationError):
        compare_episode_behaviors([{"label": "missing behavior"}])
    with pytest.raises(TypeError, match="unknown comparison entry"):
        compare_episode_behaviors([{"behavior": behavior, "surprise": 1}])
    with pytest.raises(TypeError):
        compare_episode_behaviors([object()])
