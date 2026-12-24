from __future__ import annotations

import math
from typing import Iterable, Mapping

from ai.behavior.models import (
    BEHAVIOR_SCHEMA_VERSION,
    BehaviorPattern,
    BehaviorThresholds,
    EnemyEvent,
    EnemyMetrics,
    EpisodeBehavior,
    EpisodeEvent,
    JumpEvent,
    JumpMetrics,
    MovementEvent,
    MovementMetrics,
    ObstacleEvent,
    ObstacleMetrics,
    coerce_thresholds,
)


def _finite(value, default: float = 0.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    result = float(value)
    return result if math.isfinite(result) else default


def _movement_metrics(events, *, start_x: float, thresholds: BehaviorThresholds):
    samples = [event for event in events if isinstance(event, MovementEvent)]
    if not samples:
        return MovementMetrics(
            sample_count=0,
            total_horizontal_displacement=0.0,
            total_distance_traveled=0.0,
            average_horizontal_velocity=None,
            maximum_horizontal_velocity=None,
            time_moving=0,
            time_idle=0,
            time_moving_backward=0,
            grounded_steps=0,
            running_steps=0,
            movement_efficiency=None,
        )
    previous_x = float(start_x)
    distance = 0.0
    velocities = []
    moving = idle = backward = grounded = running = 0
    for event in samples:
        distance += abs(event.x - previous_x)
        previous_x = event.x
        velocities.append(event.vx)
        if abs(event.vx) <= thresholds.idle_velocity_threshold:
            idle += 1
        else:
            moving += 1
            if event.vx < -thresholds.idle_velocity_threshold or event.direction == "left":
                backward += 1
        if event.grounded:
            grounded += 1
        if event.running:
            running += 1
    displacement = samples[-1].x - float(start_x)
    efficiency = displacement / distance if distance > 0.0 else None
    return MovementMetrics(
        sample_count=len(samples),
        total_horizontal_displacement=displacement,
        total_distance_traveled=distance,
        average_horizontal_velocity=sum(velocities) / len(velocities),
        maximum_horizontal_velocity=max(abs(value) for value in velocities),
        time_moving=moving,
        time_idle=idle,
        time_moving_backward=backward,
        grounded_steps=grounded,
        running_steps=running,
        movement_efficiency=efficiency,
    )


def _jump_metrics(events, *, timesteps: int, died: bool):
    jump_events = [event for event in events if isinstance(event, JumpEvent)]
    starts = {
        event.jump_id: event
        for event in jump_events
        if event.kind == "jump_start"
    }
    landings = {
        event.jump_id: event
        for event in jump_events
        if event.kind == "jump_landing"
    }
    releases = [
        event for event in jump_events if event.kind == "jump_release"
    ]
    landed_events = [
        landing for jump_id, landing in landings.items() if jump_id in starts
    ]
    jumps = len(starts)
    landed = len(landed_events)
    unlanded = max(0, jumps - landed)
    durations = []
    displacements = []
    for landing in landed_events:
        start = starts[landing.jump_id]
        duration = landing.duration
        if duration is None:
            duration = landing.step - (landing.start_step or start.step)
        durations.append(max(0, int(duration)))
        displacement = landing.horizontal_displacement
        if displacement is None:
            start_x = landing.start_x if landing.start_x is not None else start.x
            end_x = landing.end_x if landing.end_x is not None else landing.x
            displacement = end_x - start_x
        displacements.append(float(displacement))
    jumps_ending_in_death = unlanded if died else 0
    jumps_ending_in_termination = unlanded - jumps_ending_in_death
    return JumpMetrics(
        jumps=jumps,
        landed_jumps=landed,
        unlanded_jumps=unlanded,
        average_jump_duration=(
            sum(durations) / len(durations) if durations else None
        ),
        average_horizontal_displacement_per_jump=(
            sum(displacements) / len(displacements) if displacements else None
        ),
        maximum_jump_duration=max(durations) if durations else None,
        jump_releases=len(releases),
        jumps_ending_in_death=jumps_ending_in_death,
        jumps_ending_in_termination=jumps_ending_in_termination,
        jump_frequency=(jumps / timesteps if timesteps > 0 else None),
    )


def _obstacle_metrics(events):
    obstacles = [event for event in events if isinstance(event, ObstacleEvent)]
    count = len(obstacles)
    distances = [event.distance for event in obstacles]
    passed = sum(1 for event in obstacles if event.outcome == "passed")
    collisions = sum(1 for event in obstacles if event.outcome == "collided")
    unresolved = sum(1 for event in obstacles if event.outcome == "unresolved")
    return ObstacleMetrics(
        encounters=count,
        passed=passed,
        collisions=collisions,
        unresolved=unresolved,
        pass_rate=passed / count if count else None,
        collision_rate=collisions / count if count else None,
        minimum_encounter_distance=min(distances) if distances else None,
        average_encounter_distance=(
            sum(distances) / len(distances) if distances else None
        ),
        maximum_encounter_distance=max(distances) if distances else None,
    )


def _enemy_metrics(events):
    enemies = [event for event in events if isinstance(event, EnemyEvent)]
    count = len(enemies)
    distances = [event.distance for event in enemies]
    stomps = sum(1 for event in enemies if event.outcome == "stomp")
    damage = sum(1 for event in enemies if event.outcome == "damage")
    collisions = sum(1 for event in enemies if event.collision)
    no_collision = sum(
        1 for event in enemies if event.outcome == "no_collision"
    )
    other = sum(
        1 for event in enemies if event.outcome == "other_interaction"
    )
    unresolved = sum(1 for event in enemies if event.outcome == "unresolved")
    return EnemyMetrics(
        encounters=count,
        confirmed_collisions=collisions,
        confirmed_avoidances=None,
        minimum_encounter_distance=min(distances) if distances else None,
        average_encounter_distance=(
            sum(distances) / len(distances) if distances else None
        ),
        stomps=stomps,
        damage_collisions=damage,
        no_collision_encounters=no_collision,
        other_interactions=other,
        unresolved=unresolved,
    )


def _longest_idle_run(samples, threshold: float):
    best_start = None
    best_end = None
    best_length = 0
    current_start = None
    current_length = 0
    for event in samples:
        if abs(event.vx) <= threshold or event.direction == "idle":
            if current_start is None:
                current_start = event.step
            current_length += 1
            if current_length > best_length:
                best_length = current_length
                best_start = current_start
                best_end = event.step
        else:
            current_start = None
            current_length = 0
    return best_start, best_end, best_length


def _detect_idle(events, metrics: MovementMetrics, thresholds):
    samples = [event for event in events if isinstance(event, MovementEvent)]
    if not samples:
        return None
    start, end, longest = _longest_idle_run(
        samples, thresholds.idle_velocity_threshold
    )
    fraction = metrics.time_idle / metrics.sample_count
    if (
        longest < thresholds.idle_min_steps
        or fraction < thresholds.idle_min_fraction
    ):
        return None
    return BehaviorPattern(
        identifier="IDLE",
        start_step=start,
        end_step=end,
        metrics={
            "idle_steps": metrics.time_idle,
            "longest_idle_steps": longest,
            "idle_fraction": fraction,
            "sample_count": metrics.sample_count,
            "velocity_threshold": thresholds.idle_velocity_threshold,
        },
        explanation=(
            f"Longest idle run was {longest} steps; {metrics.time_idle} of "
            f"{metrics.sample_count} samples were at or below velocity "
            f"threshold {thresholds.idle_velocity_threshold:.4f}."
        ),
    )


def _detect_backtracking(events, metrics: MovementMetrics, thresholds):
    samples = [event for event in events if isinstance(event, MovementEvent)]
    if not samples:
        return None
    backward = [
        event
        for event in samples
        if event.vx < -thresholds.idle_velocity_threshold
        or event.direction == "left"
    ]
    fraction = len(backward) / metrics.sample_count
    if (
        len(backward) < thresholds.backtracking_min_backward_steps
        or fraction < thresholds.backtracking_min_backward_fraction
        or metrics.total_horizontal_displacement
        > thresholds.backtracking_max_net_displacement
    ):
        return None
    return BehaviorPattern(
        identifier="BACKTRACKING",
        start_step=backward[0].step,
        end_step=backward[-1].step,
        metrics={
            "backward_steps": len(backward),
            "backward_fraction": fraction,
            "net_horizontal_displacement": metrics.total_horizontal_displacement,
            "total_distance_traveled": metrics.total_distance_traveled,
        },
        explanation=(
            f"{len(backward)} of {metrics.sample_count} samples moved backward "
            f"(fraction {fraction:.3f}) with net displacement "
            f"{metrics.total_horizontal_displacement:.2f}."
        ),
    )


def _detect_repetitive_jumping(events, thresholds):
    jump_steps = sorted(
        event.step
        for event in events
        if isinstance(event, JumpEvent) and event.kind == "jump_start"
    )
    if len(jump_steps) < thresholds.repetitive_jump_min_jumps:
        return None
    window = thresholds.repetitive_jump_window_steps
    minimum = thresholds.repetitive_jump_min_jumps
    for start_index in range(len(jump_steps) - minimum + 1):
        end_index = start_index + minimum - 1
        if jump_steps[end_index] - jump_steps[start_index] <= window:
            while (
                end_index + 1 < len(jump_steps)
                and jump_steps[end_index + 1] - jump_steps[start_index] <= window
            ):
                end_index += 1
            count = end_index - start_index + 1
            average_interval = (
                (jump_steps[end_index] - jump_steps[start_index]) / (count - 1)
                if count > 1
                else 0.0
            )
            return BehaviorPattern(
                identifier="REPETITIVE_JUMPING",
                start_step=jump_steps[start_index],
                end_step=jump_steps[end_index],
                metrics={
                    "jumps_in_window": count,
                    "window_steps": jump_steps[end_index] - jump_steps[start_index],
                    "average_jump_interval": average_interval,
                },
                explanation=(
                    f"{count} jumps occurred within "
                    f"{jump_steps[end_index] - jump_steps[start_index]} steps "
                    f"(window threshold {window})."
                ),
            )
    return None


def _event_intervals(events):
    intervals = []
    for event in events:
        if not isinstance(event, (ObstacleEvent, EnemyEvent)):
            continue
        resolved = event.resolved_step if event.resolved_step is not None else event.step
        intervals.append((min(event.step, resolved), max(event.step, resolved)))
    return intervals


def _detect_unnecessary_jumping(events, thresholds):
    jump_events = [event for event in events if isinstance(event, JumpEvent)]
    starts = {
        event.jump_id: event
        for event in jump_events
        if event.kind == "jump_start"
    }
    landings = [
        event for event in jump_events if event.kind == "jump_landing"
    ]
    context = thresholds.unnecessary_jump_context_steps
    context_intervals = _event_intervals(events)
    qualifying = []
    low_displacement = 0
    for landing in sorted(landings, key=lambda item: (item.step, item.jump_id)):
        start = starts.get(landing.jump_id)
        if start is None:
            continue
        displacement = landing.horizontal_displacement
        if displacement is None:
            start_x = landing.start_x if landing.start_x is not None else start.x
            end_x = landing.end_x if landing.end_x is not None else landing.x
            displacement = end_x - start_x
        if abs(float(displacement)) > thresholds.unnecessary_jump_max_horizontal_displacement:
            continue
        low_displacement += 1
        window_start = min(start.step, landing.step) - context
        window_end = max(start.step, landing.step) + context
        near_context = any(
            interval_start <= window_end and interval_end >= window_start
            for interval_start, interval_end in context_intervals
        )
        if not near_context:
            qualifying.append((start.step, landing.step, float(displacement)))
    if len(qualifying) < thresholds.unnecessary_jump_min_jumps:
        return None
    return BehaviorPattern(
        identifier="UNNECESSARY_JUMPING",
        start_step=qualifying[0][0],
        end_step=qualifying[-1][1],
        metrics={
            "qualifying_jumps": len(qualifying),
            "low_displacement_jumps": low_displacement,
            "horizontal_displacement_threshold": (
                thresholds.unnecessary_jump_max_horizontal_displacement
            ),
            "context_steps": context,
        },
        explanation=(
            f"{len(qualifying)} landed jumps had horizontal displacement "
            f"<= {thresholds.unnecessary_jump_max_horizontal_displacement:.2f} "
            f"without an obstacle/enemy encounter within {context} steps; "
            "this is an observable heuristic, not an intention claim."
        ),
    )


def _detect_progressive_movement(events, metrics: MovementMetrics, thresholds):
    samples = [event for event in events if isinstance(event, MovementEvent)]
    if metrics.sample_count < thresholds.progressive_min_steps:
        return None
    forward_steps = sum(
        1
        for event in samples
        if event.vx > thresholds.idle_velocity_threshold
        or event.direction == "right"
    )
    fraction = forward_steps / metrics.sample_count
    if (
        metrics.total_horizontal_displacement
        < thresholds.progressive_min_displacement
        or fraction < thresholds.progressive_min_forward_fraction
    ):
        return None
    return BehaviorPattern(
        identifier="PROGRESSIVE_MOVEMENT",
        start_step=samples[0].step,
        end_step=samples[-1].step,
        metrics={
            "net_horizontal_displacement": metrics.total_horizontal_displacement,
            "forward_steps": forward_steps,
            "forward_fraction": fraction,
            "sample_count": metrics.sample_count,
        },
        explanation=(
            f"Net horizontal displacement was "
            f"{metrics.total_horizontal_displacement:.2f} with "
            f"{forward_steps} of {metrics.sample_count} forward samples "
            f"(fraction {fraction:.3f})."
        ),
    )


def detect_patterns(
    events: Iterable,
    movement: MovementMetrics,
    *,
    thresholds: BehaviorThresholds | None = None,
) -> tuple[BehaviorPattern, ...]:
    events = tuple(events)
    thresholds = coerce_thresholds(thresholds)
    detectors = (
        _detect_idle(events, movement, thresholds),
        _detect_backtracking(events, movement, thresholds),
        _detect_repetitive_jumping(events, thresholds),
        _detect_unnecessary_jumping(events, thresholds),
        _detect_progressive_movement(events, movement, thresholds),
    )
    return tuple(pattern for pattern in detectors if pattern is not None)


def analyze_events(
    events: Iterable,
    *,
    start_x: float = 0.0,
    start_y: float = 0.0,
    end_x: float | None = None,
    end_y: float | None = None,
    timesteps: int | None = None,
    max_steps: int = 1,
    seed: int | None = None,
    died: bool = False,
    completed: bool = False,
    final_state: str = "playing",
    thresholds: BehaviorThresholds | Mapping | None = None,
) -> EpisodeBehavior:
    resolved_thresholds = coerce_thresholds(thresholds)
    events = tuple(events)
    if timesteps is None:
        timesteps = max((event.step for event in events), default=0)
    movement = _movement_metrics(
        events, start_x=float(start_x), thresholds=resolved_thresholds
    )
    jumps = _jump_metrics(
        events,
        timesteps=int(timesteps),
        died=bool(died),
    )
    obstacles = _obstacle_metrics(events)
    enemies = _enemy_metrics(events)
    patterns = detect_patterns(
        events, movement, thresholds=resolved_thresholds
    )
    movement_samples = [
        event for event in events if isinstance(event, MovementEvent)
    ]
    if end_x is None:
        end_x = movement_samples[-1].x if movement_samples else float(start_x)
    if end_y is None:
        end_y = movement_samples[-1].y if movement_samples else float(start_y)
    return EpisodeBehavior(
        schema_version=BEHAVIOR_SCHEMA_VERSION,
        seed=seed,
        max_steps=int(max_steps),
        timesteps=int(timesteps),
        died=bool(died),
        completed=bool(completed),
        final_state=str(final_state),
        start_x=float(start_x),
        start_y=float(start_y),
        end_x=float(end_x),
        end_y=float(end_y),
        events=events,
        movement=movement,
        jumps=jumps,
        obstacles=obstacles,
        enemies=enemies,
        patterns=patterns,
    )
