from __future__ import annotations

import pytest

from ai.agent_runner import EpisodeResult
from ai.fitness import compute_fitness


def episode(
    *,
    timesteps: int = 0,
    distance_traveled: float = 0.0,
    max_progress: float = 0.0,
    died: bool = False,
    completed: bool = False,
) -> EpisodeResult:
    return EpisodeResult(
        timesteps=timesteps,
        distance_traveled=distance_traveled,
        final_state="completed" if completed else "dead" if died else "playing",
        stage=1,
        died=died,
        completed=completed,
        max_progress=max_progress,
    )


def test_stationary_agent_without_progress_gets_zero_fitness():
    result = episode(timesteps=1000, max_progress=0.0)

    assert compute_fitness(result, max_steps=1000) == 0.0


def test_backward_movement_does_not_earn_fitness():
    result = episode(
        timesteps=500,
        distance_traveled=-60.0,
        max_progress=0.0,
    )

    assert compute_fitness(result, max_steps=1000) == 0.0


def test_partial_progress_is_primary_fitness_source():
    result = episode(timesteps=250, max_progress=0.5)

    assert compute_fitness(result, max_steps=1000) == pytest.approx(51.25)


def test_partial_progress_is_preserved_after_death():
    result = episode(
        timesteps=200,
        distance_traveled=240.0,
        max_progress=0.4,
        died=True,
    )

    assert compute_fitness(result, max_steps=1000) == pytest.approx(40.8)


def test_completion_gets_significant_bonus_over_partial_progress():
    partial = episode(timesteps=1000, max_progress=0.99)
    completed = episode(timesteps=100, max_progress=1.0, completed=True)

    partial_fitness = compute_fitness(partial, max_steps=1000)
    completed_fitness = compute_fitness(completed, max_steps=1000)

    assert completed_fitness == pytest.approx(201.0)
    assert completed_fitness > partial_fitness


def test_completed_episode_beats_maximum_incomplete_episode():
    incomplete = episode(timesteps=1000, max_progress=1.0)
    completed = episode(timesteps=1, max_progress=1.0, completed=True)

    assert compute_fitness(completed, max_steps=1000) > compute_fitness(
        incomplete, max_steps=1000
    )


def test_progress_is_clamped_to_unit_interval():
    over = episode(timesteps=0, max_progress=1.5)
    under = episode(timesteps=0, max_progress=-0.5)

    assert compute_fitness(over, max_steps=1000) == pytest.approx(100.0)
    assert compute_fitness(under, max_steps=1000) == 0.0


def test_fitness_is_deterministic_for_same_episode():
    result = episode(timesteps=123, max_progress=0.37)

    first = compute_fitness(result, max_steps=500)
    second = compute_fitness(result, max_steps=500)

    assert first == second


def test_fitness_rejects_invalid_max_steps():
    result = episode(timesteps=1, max_progress=0.1)

    for invalid in (0, -1):
        with pytest.raises(ValueError):
            compute_fitness(result, max_steps=invalid)
    for invalid in (True, 1.5, "10"):
        with pytest.raises(TypeError):
            compute_fitness(result, max_steps=invalid)
