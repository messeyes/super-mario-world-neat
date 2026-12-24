from __future__ import annotations

import math

import pytest

from ai.behavior import (
    BehaviorValidationError,
    EpisodeEvent,
    EpisodeReplay,
    JumpEvent,
    MovementEvent,
    ObstacleEvent,
    analyze_events,
)
from tests.test_behavior_reader import rich_behavior


def _movement(step, x=0.0, vx=0.0, direction="idle"):
    return MovementEvent(
        step, x, 0.0, vx, 0.0, direction, True, False
    )


def test_replay_initial_state_progression_and_deterministic_navigation():
    behavior = rich_behavior()
    replay = EpisodeReplay(behavior)
    snap = replay.snapshot()
    assert snap["step"] == 0
    assert snap["total_steps"] == 5
    assert snap["progress"] == 0.0
    assert snap["playing"] is False
    assert snap["position"]["x"] == 0.0
    assert snap["position"]["y"] == 0.0
    assert snap["position"]["source"] == "recorded_start"
    assert snap["position"]["direction"] is None

    assert replay.step_forward() == 1
    assert replay.current_position()["x"] == pytest.approx(0.0)
    replay.step_forward(3)
    assert replay.current_step == 4
    replay.step_backward(2)
    assert replay.current_step == 2
    assert replay.current_position()["x"] == pytest.approx(10.0)
    assert replay.current_position()["running"] is True
    assert replay.seek(99) == 5
    assert replay.playing is False
    assert replay.seek(-4) == 0
    assert replay.seek(3) == 3
    assert replay.current_step == 3
    assert replay.current_position()["direction"] == "idle"

    other = EpisodeReplay(rich_behavior())
    for step in (1, 2, 3, 4, 5):
        assert other.seek(step) == step
    assert replay.progress == pytest.approx(0.6)
    assert replay.seek(5) == 5
    assert replay.progress == pytest.approx(1.0)


def test_replay_play_pause_restart_and_speed_timing_are_presentation_only():
    behavior = rich_behavior()
    replay = EpisodeReplay(behavior, base_steps_per_second=10.0)
    before = behavior.events
    replay.play()
    assert replay.playing is True
    assert replay.update(0.05) == 0
    assert replay.update(0.05) == 1
    assert replay.current_step == 1
    replay.pause()
    assert replay.playing is False
    assert replay.update(10.0) == 1
    replay.play()
    replay.set_speed(2.0)
    assert replay.speed == 2.0
    assert replay.update(0.1) == 3
    assert replay.current_step == 3
    replay.decrease_speed()
    assert replay.speed == 1.0
    replay.increase_speed()
    replay.increase_speed()
    assert replay.speed == 4.0
    replay.restart()
    assert replay.current_step == 0
    assert replay.playing is False
    assert replay.snapshot()["progress"] == 0.0
    replay.play()
    replay.update(100.0)
    assert replay.current_step == 5
    assert replay.playing is False
    assert replay.update(1.0) == 5
    replay.play()
    assert replay.current_step == 0 and replay.playing is True
    assert behavior.events is before
    assert tuple(behavior.events) == before


def test_replay_markers_selection_and_event_metadata():
    replay = EpisodeReplay(rich_behavior())
    assert [marker.kind for marker in replay.markers] == [
        "jump_start",
        "obstacle_encounter",
        "jump_release",
        "enemy_encounter",
        "jump_landing",
        "episode_completion",
    ]
    assert replay.markers[1].label == "OBSTACLE PASSED"
    assert replay.markers[4].step == 4
    marker = replay.select_event(4)
    assert marker.step == 4
    assert replay.current_step == 4
    assert replay.selected_marker == marker
    details = replay.marker_details(4)
    assert details["label"] == "JUMP LANDING"
    assert details["event"]["duration"] == 3
    assert details["event"]["kind"] == "jump_landing"
    assert "step" in details["event"]
    with pytest.raises(IndexError):
        replay.select_event(99)
    with pytest.raises(TypeError):
        replay.select_event("1")


def test_replay_empty_and_gapped_positions_stay_unavailable():
    empty = analyze_events(
        [], start_x=5.0, start_y=6.0, timesteps=0, max_steps=5, seed=1
    )
    replay = EpisodeReplay(empty)
    assert replay.total_steps == 0
    assert replay.progress is None
    assert replay.markers == ()
    replay.play()
    assert replay.playing is False
    assert replay.update(1.0) == 0
    assert replay.position_at(0)["x"] == 5.0

    gapped = analyze_events(
        [_movement(1, x=1.0, vx=10.0, direction="right")],
        start_x=0.0,
        start_y=0.0,
        timesteps=3,
        max_steps=3,
        seed=1,
    )
    gap = EpisodeReplay(gapped)
    assert gap.position_at(1)["x"] == 1.0
    assert gap.position_at(2) is None
    gap.seek(2)
    assert gap.snapshot()["position"] is None
    assert gap.current_position() is None


def test_replay_rejects_invalid_ordering_arguments_and_is_repeatable():
    bad = analyze_events(
        [_movement(2), _movement(1)],
        start_x=0.0,
        start_y=0.0,
        timesteps=2,
        max_steps=2,
        seed=1,
    )
    with pytest.raises(BehaviorValidationError, match="ordered"):
        EpisodeReplay(bad)
    replay = EpisodeReplay(rich_behavior())
    with pytest.raises(TypeError):
        replay.seek(True)
    with pytest.raises(ValueError):
        replay.step_forward(-1)
    with pytest.raises(ValueError):
        replay.set_speed(0)
    with pytest.raises(ValueError):
        replay.update(-1)
    with pytest.raises(ValueError):
        replay.update(math.nan)
    first = [EpisodeReplay(rich_behavior()).marker_details(index) for index in range(6)]
    second = [EpisodeReplay(rich_behavior()).marker_details(index) for index in range(6)]
    assert first == second
