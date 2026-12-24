from __future__ import annotations

import pytest

from ai.behavior import (
    BehaviorThresholds,
    BehaviorValidationError,
    EnemyEvent,
    JumpEvent,
    MovementEvent,
    EpisodeEvent,
    ObstacleEvent,
    analyze_events,
    behavior_from_dict,
    behavior_summary_to_dict,
    behavior_to_dict,
    coerce_thresholds,
    validate_behavior_summary,
)


def move(step, x, vx, *, y=0.0, vy=0.0, direction=None, grounded=True, running=False):
    if direction is None:
        direction = "idle" if vx == 0 else "right" if vx > 0 else "left"
    return MovementEvent(
        step=step,
        x=x,
        y=y,
        vx=vx,
        vy=vy,
        direction=direction,
        grounded=grounded,
        running=running,
    )


def jump(kind, step, x, jump_id, *, start_step=None, start_x=None, duration=None, displacement=None):
    return JumpEvent(
        kind=kind,
        step=step,
        x=x,
        y=0.0,
        jump_id=jump_id,
        start_step=start_step,
        start_x=start_x,
        start_y=0.0 if start_x is not None else None,
        end_x=x if kind != "jump_start" else None,
        end_y=0.0 if kind != "jump_start" else None,
        duration=duration,
        horizontal_displacement=displacement,
    )


def test_movement_metrics_explicit_values_and_empty_episode():
    events = [
        move(1, 10.0, 100.0, grounded=True),
        move(2, 5.0, -50.0, grounded=False),
        move(3, 20.0, 0.0, grounded=True),
    ]
    behavior = analyze_events(
        events,
        start_x=0.0,
        start_y=0.0,
        timesteps=3,
        max_steps=5,
        thresholds=BehaviorThresholds(
            backtracking_min_backward_steps=10,
            idle_min_steps=30,
            progressive_min_steps=20,
        ),
    )
    metrics = behavior.movement
    assert metrics.sample_count == 3
    assert metrics.total_horizontal_displacement == pytest.approx(20.0)
    assert metrics.total_distance_traveled == pytest.approx(30.0)
    assert metrics.average_horizontal_velocity == pytest.approx(50.0 / 3.0)
    assert metrics.maximum_horizontal_velocity == pytest.approx(100.0)
    assert metrics.time_moving == 2
    assert metrics.time_idle == 1
    assert metrics.time_moving_backward == 1
    assert metrics.grounded_steps == 2
    assert metrics.movement_efficiency == pytest.approx(20.0 / 30.0)
    assert behavior.end_x == pytest.approx(20.0)

    empty = analyze_events([], start_x=5.0, start_y=6.0, timesteps=0, max_steps=10)
    assert empty.events == ()
    assert empty.end_x == pytest.approx(5.0)
    assert empty.end_y == pytest.approx(6.0)
    assert empty.movement.sample_count == 0
    assert empty.movement.total_horizontal_displacement == 0.0
    assert empty.movement.total_distance_traveled == 0.0
    assert empty.movement.average_horizontal_velocity is None
    assert empty.movement.maximum_horizontal_velocity is None
    assert empty.movement.movement_efficiency is None
    assert empty.movement.time_moving == 0
    assert empty.movement.time_idle == 0
    assert empty.jumps.jumps == 0
    assert empty.jumps.average_jump_duration is None
    assert empty.jumps.jump_frequency is None
    assert empty.obstacles.encounters == 0
    assert empty.obstacles.pass_rate is None
    assert empty.obstacles.average_encounter_distance is None
    assert empty.enemies.encounters == 0
    assert empty.enemies.confirmed_avoidances is None
    assert empty.patterns == ()


def test_jump_metrics_paired_durations_displacement_and_unlanded_cases():
    events = [
        jump("jump_start", 1, 10.0, 1, start_step=1, start_x=10.0),
        jump("jump_release", 2, 15.0, 1, start_step=1, start_x=10.0, duration=1, displacement=5.0),
        jump("jump_landing", 4, 30.0, 1, start_step=1, start_x=10.0, duration=3, displacement=20.0),
        jump("jump_start", 10, 40.0, 2, start_step=10, start_x=40.0),
        jump("jump_landing", 12, 60.0, 2, start_step=10, start_x=40.0, duration=2, displacement=20.0),
        jump("jump_start", 20, 70.0, 3, start_step=20, start_x=70.0),
    ]
    live = analyze_events(
        events, start_x=0.0, max_steps=30, died=False, timesteps=25
    )
    assert live.jumps.jumps == 3
    assert live.jumps.landed_jumps == 2
    assert live.jumps.unlanded_jumps == 1
    assert live.jumps.jump_releases == 1
    assert live.jumps.average_jump_duration == pytest.approx(2.5)
    assert live.jumps.maximum_jump_duration == 3
    assert live.jumps.average_horizontal_displacement_per_jump == pytest.approx(20.0)
    assert live.jumps.jump_frequency == pytest.approx(3 / 25)
    assert live.jumps.jumps_ending_in_death == 0
    assert live.jumps.jumps_ending_in_termination == 1

    died = analyze_events(
        events, start_x=0.0, max_steps=30, died=True, timesteps=25
    )
    assert died.jumps.jumps_ending_in_death == 1
    assert died.jumps.jumps_ending_in_termination == 0


def test_obstacle_and_enemy_metrics_with_denominators_and_unknown_values():
    obstacles = [
        ObstacleEvent(step=1, x=0, y=0, obstacle_id="o1", obstacle_kind="pipe", distance=10.0, outcome="passed"),
        ObstacleEvent(step=2, x=0, y=0, obstacle_id="o2", obstacle_kind="pipe", distance=20.0, outcome="collided"),
        ObstacleEvent(step=3, x=0, y=0, obstacle_id="gap-0", obstacle_kind="gap", distance=30.0, outcome="unresolved"),
    ]
    enemies = [
        EnemyEvent(step=1, x=0, y=0, enemy_id="e1", enemy_kind="walker", distance=12.0, relative_vertical=0.0, outcome="stomp", collision=True, interaction="stomp"),
        EnemyEvent(step=2, x=0, y=0, enemy_id="e2", enemy_kind="walker", distance=8.0, relative_vertical=1.0, outcome="damage", collision=True, interaction="hurt"),
        EnemyEvent(step=3, x=0, y=0, enemy_id="e3", enemy_kind="flyer", distance=20.0, relative_vertical=-5.0, outcome="no_collision", collision=False),
        EnemyEvent(step=4, x=0, y=0, enemy_id="e4", enemy_kind="walker", distance=25.0, relative_vertical=0.0, outcome="other_interaction", collision=False, interaction="stomp"),
        EnemyEvent(step=5, x=0, y=0, enemy_id="e5", enemy_kind="walker", distance=30.0, relative_vertical=0.0, outcome="unresolved", collision=False),
    ]
    behavior = analyze_events(obstacles + enemies, start_x=0.0, max_steps=10)
    assert behavior.obstacles.encounters == 3
    assert behavior.obstacles.passed == 1
    assert behavior.obstacles.collisions == 1
    assert behavior.obstacles.unresolved == 1
    assert behavior.obstacles.pass_rate == pytest.approx(1 / 3)
    assert behavior.obstacles.collision_rate == pytest.approx(1 / 3)
    assert behavior.obstacles.minimum_encounter_distance == pytest.approx(10.0)
    assert behavior.obstacles.average_encounter_distance == pytest.approx(20.0)
    assert behavior.obstacles.maximum_encounter_distance == pytest.approx(30.0)

    assert behavior.enemies.encounters == 5
    assert behavior.enemies.confirmed_collisions == 2
    assert behavior.enemies.confirmed_avoidances is None
    assert behavior.enemies.stomps == 1
    assert behavior.enemies.damage_collisions == 1
    assert behavior.enemies.no_collision_encounters == 1
    assert behavior.enemies.other_interactions == 1
    assert behavior.enemies.unresolved == 1
    assert behavior.enemies.minimum_encounter_distance == pytest.approx(8.0)
    assert behavior.enemies.average_encounter_distance == pytest.approx(19.0)


def test_idle_and_backtracking_patterns_are_configurable_and_explainable():
    idle_events = [
        move(1, 0.0, 0.0),
        move(2, 0.0, 0.0),
        move(3, 0.0, 0.0),
        move(4, 5.0, 100.0),
    ]
    thresholds = BehaviorThresholds(
        idle_min_steps=3,
        idle_min_fraction=0.7,
        backtracking_min_backward_steps=10,
        progressive_min_steps=20,
    )
    idle = analyze_events(
        idle_events, start_x=0.0, max_steps=5, timesteps=4, thresholds=thresholds
    )
    assert [pattern.identifier for pattern in idle.patterns] == ["IDLE"]
    pattern = idle.patterns[0]
    assert pattern.start_step == 1
    assert pattern.end_step == 3
    assert pattern.metrics["idle_steps"] == 3
    assert pattern.metrics["idle_fraction"] == pytest.approx(0.75)
    assert "threshold" in pattern.explanation

    backtrack_events = [
        move(1, -2.0, -50.0),
        move(2, -4.0, -50.0),
        move(3, -6.0, -50.0),
        move(4, -6.0, 0.0),
    ]
    back_thresholds = BehaviorThresholds(
        backtracking_min_backward_steps=3,
        backtracking_min_backward_fraction=0.5,
        backtracking_max_net_displacement=0.0,
        idle_min_steps=10,
        progressive_min_steps=10,
    )
    backtrack = analyze_events(
        backtrack_events,
        start_x=0.0,
        max_steps=5,
        timesteps=4,
        thresholds=back_thresholds,
    )
    assert [pattern.identifier for pattern in backtrack.patterns] == ["BACKTRACKING"]
    back = backtrack.patterns[0]
    assert back.start_step == 1
    assert back.end_step == 3
    assert back.metrics["backward_steps"] == 3
    assert back.metrics["net_horizontal_displacement"] == pytest.approx(-6.0)


def test_repetitive_and_unnecessary_jump_patterns_use_context_heuristics():
    jumps = [
        jump("jump_start", 1, 0.0, 1, start_step=1, start_x=0.0),
        jump("jump_landing", 3, 1.0, 1, start_step=1, start_x=0.0, duration=2, displacement=1.0),
        jump("jump_start", 8, 1.0, 2, start_step=8, start_x=1.0),
        jump("jump_landing", 10, 2.0, 2, start_step=8, start_x=1.0, duration=2, displacement=1.0),
        jump("jump_start", 15, 2.0, 3, start_step=15, start_x=2.0),
        jump("jump_landing", 17, 3.0, 3, start_step=15, start_x=2.0, duration=2, displacement=1.0),
    ]
    thresholds = BehaviorThresholds(
        repetitive_jump_min_jumps=3,
        repetitive_jump_window_steps=20,
        unnecessary_jump_min_jumps=3,
        unnecessary_jump_max_horizontal_displacement=5.0,
        unnecessary_jump_context_steps=5,
        idle_min_steps=100,
        progressive_min_steps=100,
    )
    behavior = analyze_events(
        jumps,
        start_x=0.0,
        max_steps=30,
        timesteps=20,
        thresholds=thresholds,
    )
    identifiers = [pattern.identifier for pattern in behavior.patterns]
    assert identifiers == ["REPETITIVE_JUMPING", "UNNECESSARY_JUMPING"]
    repetitive = behavior.patterns[0]
    assert repetitive.start_step == 1
    assert repetitive.end_step == 15
    assert repetitive.metrics["jumps_in_window"] == 3
    assert repetitive.metrics["window_steps"] == 14
    unnecessary = behavior.patterns[1]
    assert unnecessary.metrics["qualifying_jumps"] == 3
    assert "not an intention claim" in unnecessary.explanation

    obstacle = ObstacleEvent(
        step=15,
        x=0,
        y=0,
        obstacle_id="o1",
        obstacle_kind="pipe",
        distance=10.0,
        outcome="passed",
    )
    context = analyze_events(
        [*jumps, obstacle],
        start_x=0.0,
        max_steps=30,
        timesteps=20,
        thresholds=thresholds,
    )
    assert [pattern.identifier for pattern in context.patterns] == [
        "REPETITIVE_JUMPING"
    ]


def test_progressive_movement_pattern_requires_thresholds():
    events = [move(step, step * 10.0, 100.0) for step in range(1, 6)]
    thresholds = BehaviorThresholds(
        progressive_min_steps=5,
        progressive_min_displacement=50.0,
        progressive_min_forward_fraction=0.8,
        idle_min_steps=100,
    )
    behavior = analyze_events(
        events,
        start_x=0.0,
        max_steps=10,
        timesteps=5,
        thresholds=thresholds,
    )
    assert [pattern.identifier for pattern in behavior.patterns] == [
        "PROGRESSIVE_MOVEMENT"
    ]
    pattern = behavior.patterns[0]
    assert pattern.start_step == 1
    assert pattern.end_step == 5
    assert pattern.metrics["net_horizontal_displacement"] == pytest.approx(50.0)
    assert pattern.metrics["forward_fraction"] == pytest.approx(1.0)

    too_short = analyze_events(
        events,
        start_x=0.0,
        max_steps=10,
        timesteps=5,
        thresholds=BehaviorThresholds(
            progressive_min_steps=5,
            progressive_min_displacement=51.0,
            progressive_min_forward_fraction=0.8,
            idle_min_steps=100,
        ),
    )
    assert too_short.patterns == ()


def test_serialization_round_trip_and_validation_errors():
    events = [
        move(1, 10.0, 100.0),
        jump("jump_start", 2, 10.0, 1, start_step=2, start_x=10.0),
        ObstacleEvent(
            step=3,
            x=12,
            y=0,
            obstacle_id="o1",
            obstacle_kind="pipe",
            distance=5.0,
            outcome="passed",
            resolved_step=4,
            resolved_x=30,
            resolved_y=0,
        ),
        EpisodeEvent(
            kind="episode_termination",
            step=4,
            x=30,
            y=0,
            reason="max_steps",
        ),
    ]
    behavior = analyze_events(
        events,
        start_x=0.0,
        max_steps=5,
        timesteps=4,
        thresholds=BehaviorThresholds(idle_min_steps=100, progressive_min_steps=100),
    )
    data = behavior_to_dict(behavior)
    assert "events" in data
    assert behavior_from_dict(data) == behavior
    summary = behavior_summary_to_dict(behavior)
    assert "events" not in summary
    assert validate_behavior_summary(summary) is summary
    with pytest.raises(BehaviorValidationError, match="schema"):
        behavior_from_dict(dict(data, schema_version=99))
    with pytest.raises(BehaviorValidationError):
        validate_behavior_summary(dict(summary, patterns=[{"identifier": "UNKNOWN"}]))


def test_threshold_coercion_and_validation():
    assert coerce_thresholds(None) == BehaviorThresholds()
    custom = coerce_thresholds({"idle_min_steps": 4})
    assert custom.idle_min_steps == 4
    with pytest.raises(ValueError, match="between 0 and 1"):
        BehaviorThresholds(idle_min_fraction=1.5)
    with pytest.raises(TypeError, match="int"):
        BehaviorThresholds(idle_min_steps=True)
    with pytest.raises(ValueError, match="invalid behavior thresholds"):
        coerce_thresholds({"unknown": 1})
    with pytest.raises(TypeError, match="thresholds"):
        coerce_thresholds("bad")
