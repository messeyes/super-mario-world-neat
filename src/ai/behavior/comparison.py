from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping

from ai.behavior.models import BehaviorValidationError, EpisodeBehavior
from ai.behavior.reader import LoadedBehaviorEpisode

COMPARISON_SCHEMA_VERSION = 1

COMPARISON_FIELDS = (
    ("Fitness", "fitness"),
    ("Progress", "progress"),
    ("Completed", "completed"),
    ("Final state", "final_state"),
    ("Timesteps", "timesteps"),
    ("Total distance", "total_distance"),
    ("Movement efficiency", "movement_efficiency"),
    ("Idle fraction", "idle_fraction"),
    ("Backward steps", "backward_steps"),
    ("Backward fraction", "backward_fraction"),
    ("Jump count", "jump_count"),
    ("Landed jump fraction", "landed_jump_fraction"),
    ("Obstacle encounters", "obstacle_encounters"),
    ("Obstacle pass rate", "obstacle_pass_rate"),
    ("Obstacle collision rate", "obstacle_collision_rate"),
    ("Enemy encounters", "enemy_encounters"),
    ("Enemy confirmed collisions", "enemy_confirmed_collisions"),
    ("Enemy stomps", "enemy_stomps"),
    ("Enemy damage collisions", "enemy_damage_collisions"),
    ("Enemy no-collision encounters", "enemy_no_collision_encounters"),
    ("Enemy other interactions", "enemy_other_interactions"),
    ("Enemy unresolved", "enemy_unresolved"),
    ("Enemy confirmed avoidances", "enemy_confirmed_avoidances"),
    ("Detected patterns", "patterns"),
    ("Pattern counts", "pattern_counts"),
    ("Seed", "seed"),
    ("Maximum steps", "max_steps"),
    ("Configuration fingerprint", "config_fingerprint"),
)


@dataclass(frozen=True)
class EpisodeComparisonEntry:
    behavior: EpisodeBehavior
    label: str | None = None
    experiment: str | None = None
    generation: int | None = None
    genome_key: int | None = None
    artifact: str | None = None
    config_fingerprint: str | None = None
    fitness: float | None = None
    progress: float | None = None
    seed: int | None = None
    max_steps: int | None = None


def _number(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def _safe_ratio(numerator, denominator) -> float | None:
    numerator = _number(numerator)
    denominator = _number(denominator)
    if numerator is None or denominator is None or denominator == 0:
        return None
    return numerator / denominator


def _entry_from_mapping(data: Mapping) -> EpisodeComparisonEntry:
    behavior = data.get("behavior")
    if isinstance(behavior, LoadedBehaviorEpisode):
        behavior = behavior.behavior
    if not isinstance(behavior, EpisodeBehavior):
        raise BehaviorValidationError(
            "comparison entry requires an EpisodeBehavior or LoadedBehaviorEpisode"
        )
    allowed = set(EpisodeComparisonEntry.__dataclass_fields__) - {"behavior"}
    unknown = set(data) - allowed - {"behavior", "episode"}
    if unknown:
        raise TypeError(f"unknown comparison entry fields: {sorted(unknown)}")
    return EpisodeComparisonEntry(behavior=behavior, **{
        key: value for key, value in data.items() if key in allowed
    })


def _entry_from_loaded(
    loaded: LoadedBehaviorEpisode,
    *,
    config_fingerprint: str | None = None,
    fitness: float | None = None,
    progress: float | None = None,
) -> EpisodeComparisonEntry:
    return EpisodeComparisonEntry(
        behavior=loaded.behavior,
        label=f"{loaded.experiment_dir.name}:g{loaded.generation}:k{loaded.genome_key}",
        experiment=loaded.experiment_dir.name,
        generation=loaded.generation,
        genome_key=loaded.genome_key,
        artifact=str(loaded.artifact_path),
        config_fingerprint=config_fingerprint,
        fitness=fitness,
        progress=progress,
    )


def _normalize_entry(entry) -> EpisodeComparisonEntry:
    if isinstance(entry, EpisodeComparisonEntry):
        return entry
    if isinstance(entry, EpisodeBehavior):
        return EpisodeComparisonEntry(behavior=entry)
    if isinstance(entry, LoadedBehaviorEpisode):
        return _entry_from_loaded(entry)
    if isinstance(entry, Mapping):
        if isinstance(entry.get("behavior"), LoadedBehaviorEpisode):
            loaded = entry["behavior"]
            values = {key: value for key, value in entry.items() if key != "behavior"}
            base = _entry_from_loaded(loaded)
            allowed = set(EpisodeComparisonEntry.__dataclass_fields__) - {"behavior"}
            unknown = set(values) - allowed
            if unknown:
                raise TypeError(f"unknown comparison entry fields: {sorted(unknown)}")
            return EpisodeComparisonEntry(
                behavior=base.behavior,
                **{
                    key: (getattr(base, key) if values.get(key) is None else values.get(key))
                    for key in allowed
                },
            )
        return _entry_from_mapping(entry)
    raise TypeError(
        "comparison entries must be EpisodeComparisonEntry, LoadedBehaviorEpisode, or mappings"
    )


def summarize_episode_entry(entry) -> dict:
    entry = _normalize_entry(entry)
    behavior = entry.behavior
    movement = behavior.movement
    jumps = behavior.jumps
    obstacles = behavior.obstacles
    enemies = behavior.enemies
    idle_fraction = _safe_ratio(movement.time_idle, movement.sample_count)
    backward_fraction = _safe_ratio(
        movement.time_moving_backward, movement.sample_count
    )
    landed_jump_fraction = _safe_ratio(jumps.landed_jumps, jumps.jumps)
    pattern_counts: dict[str, int] = {}
    for pattern in behavior.patterns:
        pattern_counts[pattern.identifier] = (
            pattern_counts.get(pattern.identifier, 0) + 1
        )
    label = entry.label
    if label is None:
        pieces = []
        if entry.experiment is not None:
            pieces.append(str(entry.experiment))
        if entry.generation is not None:
            pieces.append(f"g{entry.generation}")
        if entry.genome_key is not None:
            pieces.append(f"k{entry.genome_key}")
        label = ":".join(pieces) or "episode"
    seed = behavior.seed if entry.seed is None else entry.seed
    max_steps = behavior.max_steps if entry.max_steps is None else entry.max_steps
    return {
        "label": label,
        "experiment": entry.experiment,
        "generation": entry.generation,
        "genome_key": entry.genome_key,
        "artifact": entry.artifact,
        "fitness": _number(entry.fitness),
        "progress": _number(entry.progress),
        "completed": bool(behavior.completed),
        "final_state": behavior.final_state,
        "timesteps": int(behavior.timesteps),
        "total_distance": float(movement.total_distance_traveled),
        "movement_efficiency": _number(movement.movement_efficiency),
        "idle_fraction": idle_fraction,
        "backward_steps": int(movement.time_moving_backward),
        "backward_fraction": backward_fraction,
        "jump_count": int(jumps.jumps),
        "landed_jump_fraction": landed_jump_fraction,
        "obstacle_encounters": int(obstacles.encounters),
        "obstacle_pass_rate": _number(obstacles.pass_rate),
        "obstacle_collision_rate": _number(obstacles.collision_rate),
        "enemy_encounters": int(enemies.encounters),
        "enemy_confirmed_collisions": int(enemies.confirmed_collisions),
        "enemy_stomps": int(enemies.stomps),
        "enemy_damage_collisions": int(enemies.damage_collisions),
        "enemy_no_collision_encounters": int(enemies.no_collision_encounters),
        "enemy_other_interactions": int(enemies.other_interactions),
        "enemy_unresolved": int(enemies.unresolved),
        "enemy_confirmed_avoidances": enemies.confirmed_avoidances,
        "patterns": tuple(pattern.identifier for pattern in behavior.patterns),
        "pattern_counts": pattern_counts,
        "seed": seed,
        "max_steps": int(max_steps),
        "config_fingerprint": entry.config_fingerprint,
    }


def compare_episode_behaviors(entries) -> dict:
    entries = list(entries)
    if not entries:
        raise BehaviorValidationError(
            "at least one episode is required for comparison"
        )
    episodes = [summarize_episode_entry(entry) for entry in entries]
    warnings = []
    fingerprints = {item["config_fingerprint"] for item in episodes}
    if len(fingerprints) > 1:
        warnings.append(
            "configuration fingerprints differ; episodes are "
            "not directly equivalent"
        )
    elif any(item["config_fingerprint"] is None for item in episodes):
        warnings.append(
            "configuration fingerprints are unavailable; compatibility cannot "
            "be confirmed"
        )
    if any(item["seed"] is None for item in episodes):
        warnings.append(
            "one or more episode seeds are unavailable; compatibility cannot "
            "be confirmed"
        )
    for field, label in (
        ("seed", "seeds"),
        ("max_steps", "maximum step limits"),
        ("timesteps", "recorded episode lengths"),
    ):
        values = {item[field] for item in episodes}
        if len(values) > 1:
            warnings.append(
                f"episodes have different {label}; comparisons may not be directly equivalent"
            )
    if any(
        item["fitness"] is None or item["progress"] is None
        for item in episodes
    ):
        warnings.append(
            "fitness or progress is unavailable in behavior artifacts; "
            "unavailable values are shown as unavailable rather than zero"
        )
    return {
        "schema_version": COMPARISON_SCHEMA_VERSION,
        "episodes": episodes,
        "warnings": warnings,
        "fields": [
            {"label": label, "key": key}
            for label, key in COMPARISON_FIELDS
        ],
    }
