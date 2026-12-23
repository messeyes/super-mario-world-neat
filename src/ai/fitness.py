from __future__ import annotations

import math

from ai.agent_runner import EpisodeResult

PROGRESS_WEIGHT = 100.0
COMPLETION_BONUS = 100.0
SURVIVAL_WEIGHT = 10.0


def compute_fitness(episode: EpisodeResult, max_steps: int) -> float:
    """Score an episode with forward progress as the primary objective.

    fitness = 100 * progress
            + 100 if completed else 0
            + 10 * (timesteps / max_steps) * progress

    Progress is the maximum normalized progress reached during the episode,
    clamped to [0, 1]. Survival only scales existing progress, so an agent
    that never advances receives 0.0 regardless of how long it survives.
    """
    if isinstance(max_steps, bool) or not isinstance(max_steps, int):
        raise TypeError("max_steps must be an int")
    if max_steps <= 0:
        raise ValueError("max_steps must be positive")

    progress = float(episode.max_progress)
    if not math.isfinite(progress):
        raise ValueError("episode progress must be finite")
    progress = min(1.0, max(0.0, progress))

    timesteps = max(0, int(episode.timesteps))
    survival_ratio = min(1.0, timesteps / max_steps)
    completion_bonus = COMPLETION_BONUS if episode.completed else 0.0

    return (
        PROGRESS_WEIGHT * progress
        + completion_bonus
        + SURVIVAL_WEIGHT * survival_ratio * progress
    )
