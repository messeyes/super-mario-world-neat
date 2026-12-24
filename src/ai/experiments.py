from __future__ import annotations

import csv
import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from ai.behavior import BEHAVIOR_SCHEMA_VERSION

PROJECT_NAME = "super-mario-world-neat"
EXPERIMENT_SCHEMA_VERSION = 1
EXPERIMENT_FILENAME = "experiment.json"
TRAINING_METADATA_FILENAME = "training.json"

STATUS_CREATED = "CREATED"
STATUS_RUNNING = "RUNNING"
STATUS_COMPLETED = "COMPLETED"
STATUS_INTERRUPTED = "INTERRUPTED"
STATUS_FAILED = "FAILED"
VALID_STATUSES = (
    STATUS_CREATED,
    STATUS_RUNNING,
    STATUS_COMPLETED,
    STATUS_INTERRUPTED,
    STATUS_FAILED,
)


class ExperimentError(RuntimeError):
    pass


def _utc_now() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )


def _atomic_write_json(path: Path, data: dict) -> None:
    payload = (json.dumps(data, indent=2) + "\n").encode("utf-8")
    temporary_path = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(
            prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
        )
        temporary_path = Path(temporary)
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    except OSError as exc:
        raise ExperimentError(f"failed to write experiment metadata {path}: {exc}") from exc
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _slug(value: str) -> str:
    normalized = re.sub(r"[^a-z0-9]+", "-", value.strip().lower()).strip("-")
    return normalized or "experiment"


def _validate_timestamp(value, name: str, *, optional=False):
    if value is None and optional:
        return None
    if not isinstance(value, str) or not value:
        raise ExperimentError(f"invalid experiment metadata: {name} must be a timestamp")
    return value


def _validate_number(value, name: str):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ExperimentError(f"invalid experiment metadata: {name} must be a number or null")
    return float(value)


def _validate_int(value, name: str, *, minimum=0):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ExperimentError(f"invalid experiment metadata: {name} must be an int or null")
    if value < minimum:
        raise ExperimentError(f"invalid experiment metadata: {name} must be >= {minimum}")
    return value


def _validate_fingerprint(value):
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise ExperimentError(
            "invalid experiment metadata: neat_config_fingerprint must be a string or null"
        )
    return value


def _validate_behavior_record(data: dict, *, version: int):
    if version not in (0, BEHAVIOR_SCHEMA_VERSION):
        raise ExperimentError(
            f"unsupported experiment behavior schema version: {version!r}"
        )
    behavior = data.get("behavior")
    if behavior is None:
        return None
    if not isinstance(behavior, dict):
        raise ExperimentError(
            "invalid experiment metadata: behavior must be an object or null"
        )
    schema_version = behavior.get("schema_version")
    if schema_version != BEHAVIOR_SCHEMA_VERSION:
        raise ExperimentError(
            f"unsupported experiment behavior schema version: {schema_version!r}"
        )
    pattern_counts = behavior.get("pattern_counts", {})
    if not isinstance(pattern_counts, dict):
        raise ExperimentError(
            "invalid experiment metadata: behavior.pattern_counts must be an object"
        )
    for value in pattern_counts.values():
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ExperimentError(
                "invalid experiment metadata: behavior pattern counts must be non-negative ints"
            )
    return dict(behavior)


def _normalize_record(data: dict, directory: Path) -> dict:
    if not isinstance(data, dict):
        raise ExperimentError("invalid experiment metadata: expected an object")
    version = data.get("schema_version", EXPERIMENT_SCHEMA_VERSION)
    if isinstance(version, bool) or not isinstance(version, int):
        raise ExperimentError("invalid experiment metadata: schema_version must be an int")
    if version < 0 or version > EXPERIMENT_SCHEMA_VERSION:
        raise ExperimentError(
            f"unsupported experiment schema version: {version!r} "
            f"(supported: {EXPERIMENT_SCHEMA_VERSION})"
        )
    experiment_id = data.get("id") or directory.name
    name = data.get("name") or experiment_id
    if not isinstance(experiment_id, str) or not experiment_id:
        raise ExperimentError("invalid experiment metadata: id must be a string")
    if not isinstance(name, str) or not name:
        raise ExperimentError("invalid experiment metadata: name must be a string")
    status = data.get("status", STATUS_CREATED)
    if status not in VALID_STATUSES:
        raise ExperimentError(
            f"invalid experiment metadata: unsupported status {status!r}"
        )
    now = _utc_now()
    created_at = _validate_timestamp(data.get("created_at"), "created_at") or now
    updated_at = _validate_timestamp(data.get("updated_at"), "updated_at") or created_at
    fingerprint = _validate_fingerprint(data.get("neat_config_fingerprint"))
    seed = _validate_int(data.get("seed"), "seed")
    env_seed = _validate_int(data.get("env_seed"), "env_seed")
    max_steps = _validate_int(data.get("max_steps"), "max_steps", minimum=1)
    checkpoint_every = _validate_int(
        data.get("checkpoint_every"), "checkpoint_every", minimum=1
    )
    generations_executed = _validate_int(
        data.get("generations_executed"), "generations_executed"
    )
    latest_checkpoint = data.get("latest_checkpoint")
    if latest_checkpoint is not None and not isinstance(latest_checkpoint, str):
        raise ExperimentError(
            "invalid experiment metadata: latest_checkpoint must be a string or null"
        )
    behavior_version = data.get("behavior_schema_version", 0)
    if isinstance(behavior_version, bool) or not isinstance(behavior_version, int):
        raise ExperimentError(
            "invalid experiment metadata: behavior_schema_version must be an int"
        )
    behavior = _validate_behavior_record(data, version=behavior_version)
    training_config = data.get("training_config")
    if training_config is None:
        training_config = {
            "neat_config_fingerprint": fingerprint,
            "seed": seed,
            "env_seed": env_seed,
            "max_steps": max_steps,
            "checkpoint_every": checkpoint_every,
        }
    elif not isinstance(training_config, dict):
        raise ExperimentError(
            "invalid experiment metadata: training_config must be an object"
        )
    return {
        "schema_version": EXPERIMENT_SCHEMA_VERSION,
        "project": data.get("project", PROJECT_NAME),
        "id": experiment_id,
        "name": name,
        "status": status,
        "created_at": created_at,
        "updated_at": updated_at,
        "training_config": dict(training_config),
        "neat_config_fingerprint": fingerprint,
        "seed": seed,
        "env_seed": env_seed,
        "max_steps": max_steps,
        "checkpoint_every": checkpoint_every,
        "generations_executed": generations_executed,
        "best_fitness": _validate_number(data.get("best_fitness"), "best_fitness"),
        "best_generation": _validate_int(
            data.get("best_generation"), "best_generation"
        ),
        "best_progress": _validate_number(data.get("best_progress"), "best_progress"),
        "mean_fitness": _validate_number(data.get("mean_fitness"), "mean_fitness"),
        "evaluated": _validate_int(data.get("evaluated"), "evaluated"),
        "completed_episodes": _validate_int(
            data.get("completed_episodes"), "completed_episodes"
        ),
        "completion_rate": _validate_number(
            data.get("completion_rate"), "completion_rate"
        ),
        "death_count": _validate_int(data.get("death_count"), "death_count"),
        "death_rate": _validate_number(data.get("death_rate"), "death_rate"),
        "species_count": _validate_int(data.get("species_count"), "species_count"),
        "average_node_count": _validate_number(
            data.get("average_node_count"), "average_node_count"
        ),
        "average_connection_count": _validate_number(
            data.get("average_connection_count"), "average_connection_count"
        ),
        "checkpoint_dir": str(directory),
        "latest_checkpoint": latest_checkpoint,
        "training_metadata": TRAINING_METADATA_FILENAME,
        "behavior_schema_version": behavior_version,
        "behavior": behavior,
        "error": data.get("error"),
    }


def _summary_from_training_metadata(metadata: dict) -> dict:
    history = metadata.get("history") or []
    analytics_history = metadata.get("analytics_history") or []
    last_stats = history[-1] if history else {}
    last_analytics = analytics_history[-1] if analytics_history else None
    progress_values = [
        item.get("best_progress")
        for item in history
        if isinstance(item.get("best_progress"), (int, float))
        and not isinstance(item.get("best_progress"), bool)
    ]
    if last_analytics is not None:
        episode_progress = last_analytics.get("episodes", {}).get("best_progress")
        if isinstance(episode_progress, (int, float)):
            progress_values.append(episode_progress)
    best_progress = max(progress_values) if progress_values else None
    evaluated = last_stats.get("evaluated")
    completed = last_stats.get("completed")
    completion_rate = (
        float(completed) / float(evaluated)
        if isinstance(evaluated, int)
        and isinstance(completed, int)
        and evaluated > 0
        else None
    )
    analytics_episodes = (
        last_analytics.get("episodes", {}) if last_analytics is not None else {}
    )
    analytics_complexity = (
        last_analytics.get("complexity", {}) if last_analytics is not None else {}
    )
    death_count = analytics_episodes.get("death_count")
    death_rate = analytics_episodes.get("death_rate")
    if last_analytics is not None and analytics_episodes.get("completion_rate") is not None:
        completion_rate = analytics_episodes["completion_rate"]
    behavior_history = metadata.get("behavior_history") or []
    behavior = None
    if behavior_history:
        latest_behavior = behavior_history[-1]
        pattern_counts = {}
        episodes = latest_behavior.get("episodes") or []
        for episode in episodes:
            patterns = (episode.get("summary") or {}).get("patterns") or []
            for pattern in patterns:
                identifier = pattern.get("identifier")
                if isinstance(identifier, str):
                    pattern_counts[identifier] = pattern_counts.get(identifier, 0) + 1
        behavior = {
            "schema_version": metadata.get("behavior_schema_version", 1),
            "generation": latest_behavior.get("generation"),
            "episodes_analyzed": len(episodes),
            "pattern_counts": pattern_counts,
            "artifact_directory": metadata.get("behavior_artifacts") or "behavior",
            "training_metadata_key": "behavior_history",
        }
    return {
        "generations_executed": metadata.get("current_generation", 0),
        "best_fitness": metadata.get("best_fitness"),
        "best_generation": metadata.get("best_generation"),
        "best_progress": best_progress,
        "mean_fitness": last_stats.get("mean_fitness"),
        "evaluated": evaluated,
        "completed_episodes": completed,
        "completion_rate": completion_rate,
        "death_count": death_count,
        "death_rate": death_rate,
        "species_count": last_stats.get("species_count"),
        "average_node_count": analytics_complexity.get("average_node_count"),
        "average_connection_count": analytics_complexity.get("average_connection_count"),
        "latest_checkpoint": metadata.get("latest_checkpoint"),
        "behavior_schema_version": metadata.get("behavior_schema_version", 0),
        "behavior": behavior,
    }


class ExperimentStore:
    def __init__(self, directory: str | Path, record: dict):
        self.directory = Path(directory)
        self.path = self.directory / EXPERIMENT_FILENAME
        self.record = _normalize_record(record, self.directory)

    @property
    def id(self) -> str:
        return self.record["id"]

    @property
    def name(self) -> str:
        return self.record["name"]

    @property
    def status(self) -> str:
        return self.record["status"]

    def _write(self) -> None:
        self.record["updated_at"] = _utc_now()
        self.record = _normalize_record(self.record, self.directory)
        _atomic_write_json(self.path, self.record)

    def set_status(self, status: str, *, error: str | None = None) -> None:
        if status not in VALID_STATUSES:
            raise ExperimentError(f"unsupported experiment status: {status!r}")
        self.record["status"] = status
        if error is not None:
            self.record["error"] = str(error)
        self._write()

    def start(self) -> None:
        self.set_status(STATUS_RUNNING)

    def note_checkpoint(self, path: str | Path) -> None:
        self.record["latest_checkpoint"] = Path(path).name
        self._write()

    def record_generation(
        self,
        stats,
        *,
        analytics=None,
        current_generation: int | None = None,
        best_record: dict | None = None,
        latest_checkpoint: str | None = None,
        behavior: dict | None = None,
    ) -> None:
        record = self.record
        if current_generation is None:
            current_generation = stats.generation + 1
        record["generations_executed"] = max(
            record.get("generations_executed") or 0, current_generation
        )
        if best_record is not None:
            record["best_fitness"] = best_record.get("fitness")
            record["best_generation"] = best_record.get("generation")
        elif record.get("best_fitness") is None:
            record["best_fitness"] = stats.best_fitness
            record["best_generation"] = stats.generation
        record["mean_fitness"] = stats.mean_fitness
        record["evaluated"] = stats.evaluated
        record["completed_episodes"] = stats.completed
        record["completion_rate"] = (
            stats.completed / stats.evaluated if stats.evaluated > 0 else None
        )
        record["death_count"] = None
        record["death_rate"] = None
        progress = stats.best_progress
        if analytics is not None and analytics.episodes.episode_count:
            progress = analytics.episodes.best_progress
        if progress is not None:
            previous = record.get("best_progress")
            record["best_progress"] = (
                max(previous, progress) if previous is not None else progress
            )
        record["species_count"] = stats.species_count
        if analytics is not None:
            if analytics.episodes.episode_count:
                record["completion_rate"] = analytics.episodes.completion_rate
                record["death_count"] = analytics.episodes.death_count
                record["death_rate"] = analytics.episodes.death_rate
            record["average_node_count"] = analytics.complexity.average_node_count
            record["average_connection_count"] = (
                analytics.complexity.average_connection_count
            )
        if latest_checkpoint is not None:
            record["latest_checkpoint"] = Path(latest_checkpoint).name
        if behavior is not None:
            record["behavior"] = dict(behavior)
            record["behavior_schema_version"] = behavior.get(
                "schema_version", BEHAVIOR_SCHEMA_VERSION
            )
        self._write()

    def sync_from_training_metadata(self, metadata: dict) -> None:
        summary = _summary_from_training_metadata(metadata)
        self.record.update(summary)
        self.record["neat_config_fingerprint"] = metadata.get(
            "neat_config_fingerprint", self.record.get("neat_config_fingerprint")
        )
        self.record["seed"] = metadata.get("seed", self.record.get("seed"))
        self.record["env_seed"] = metadata.get(
            "env_seed", self.record.get("env_seed")
        )
        self.record["max_steps"] = metadata.get(
            "max_steps", self.record.get("max_steps")
        )
        self.record["checkpoint_every"] = metadata.get(
            "checkpoint_every", self.record.get("checkpoint_every")
        )
        training_config = dict(self.record.get("training_config") or {})
        training_config.update(
            {
                "neat_config_fingerprint": self.record["neat_config_fingerprint"],
                "seed": self.record["seed"],
                "env_seed": self.record["env_seed"],
                "max_steps": self.record["max_steps"],
                "checkpoint_every": self.record["checkpoint_every"],
            }
        )
        self.record["training_config"] = training_config
        self._write()

    def finish(self, status: str = STATUS_COMPLETED) -> None:
        if status not in (STATUS_COMPLETED, STATUS_INTERRUPTED):
            raise ExperimentError(f"invalid finishing status: {status!r}")
        self.set_status(status)

    def fail(self, error) -> None:
        self.set_status(STATUS_FAILED, error=str(error))


def _find_available_directory(base: Path, slug: str) -> Path:
    try:
        base.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ExperimentError(
            f"cannot create experiment base directory {base}: {exc}"
        ) from exc
    suffix = 1
    while True:
        name = slug if suffix == 1 else f"{slug}-{suffix}"
        candidate = base / name
        try:
            candidate.mkdir()
        except FileExistsError:
            suffix += 1
            continue
        except OSError as exc:
            raise ExperimentError(
                f"cannot create experiment directory {candidate}: {exc}"
            ) from exc
        return candidate


def create_experiment(
    base_directory: str | Path | None = None,
    *,
    name: str | None = None,
    directory: str | Path | None = None,
    config=None,
    seed: int | None = None,
    env_seed: int = 0,
    max_steps: int = 1000,
    checkpoint_every: int = 1,
    existing_training_metadata: dict | None = None,
    _allow_existing: bool = False,
) -> ExperimentStore:
    if directory is None and base_directory is None:
        raise ValueError("an experiment base directory or explicit directory is required")
    if name is not None and (not isinstance(name, str) or not name.strip()):
        raise TypeError("experiment name must be a non-empty string or None")
    if directory is not None:
        experiment_dir = Path(directory)
        if experiment_dir.exists():
            if not experiment_dir.is_dir():
                raise ExperimentError(
                    f"experiment directory path is not a directory: {experiment_dir}"
                )
            if not _allow_existing and any(experiment_dir.iterdir()):
                raise ExperimentError(
                    f"experiment directory already exists and is not empty: {experiment_dir}"
                )
        else:
            try:
                experiment_dir.mkdir(parents=True)
            except OSError as exc:
                raise ExperimentError(
                    f"cannot create experiment directory {experiment_dir}: {exc}"
                ) from exc
    else:
        base = Path(base_directory)
        if base.exists() and not base.is_dir():
            raise ExperimentError(f"experiment base path is not a directory: {base}")
        if name is not None:
            experiment_dir = _find_available_directory(base, _slug(name))
        else:
            experiment_dir = _find_available_directory(base, "experiment")

    fingerprint = None
    population_size = None
    if config is not None:
        from ai.persistence import neat_config_fingerprint

        fingerprint = neat_config_fingerprint(config)
        population = getattr(config, "population_size", None)
        if population is None:
            population = getattr(config, "pop_size", None)
        if isinstance(population, bool) or not isinstance(population, int):
            population = None
        population_size = population
    training_metadata = existing_training_metadata or {}
    summary = (
        _summary_from_training_metadata(training_metadata)
        if training_metadata
        else {}
    )
    if training_metadata:
        fingerprint = fingerprint or training_metadata.get(
            "neat_config_fingerprint"
        )
        seed = training_metadata.get("seed", seed)
        env_seed = training_metadata.get("env_seed", env_seed)
        max_steps = training_metadata.get("max_steps", max_steps)
        checkpoint_every = training_metadata.get(
            "checkpoint_every", checkpoint_every
        )
    now = _utc_now()
    experiment_id = experiment_dir.name
    experiment_name = name.strip() if name is not None else experiment_id
    created_at = now
    record = {
        "schema_version": EXPERIMENT_SCHEMA_VERSION,
        "project": PROJECT_NAME,
        "id": experiment_id,
        "name": experiment_name,
        "status": (
            STATUS_COMPLETED
            if summary.get("generations_executed")
            else STATUS_CREATED
        ),
        "created_at": created_at,
        "updated_at": now,
        "training_config": {
            "neat_config_fingerprint": fingerprint,
            "seed": seed,
            "env_seed": env_seed,
            "max_steps": max_steps,
            "checkpoint_every": checkpoint_every,
            "population_size": population_size,
        },
        "neat_config_fingerprint": fingerprint,
        "seed": seed,
        "env_seed": env_seed,
        "max_steps": max_steps,
        "checkpoint_every": checkpoint_every,
        "generations_executed": summary.get("generations_executed", 0),
        "best_fitness": summary.get("best_fitness"),
        "best_generation": summary.get("best_generation"),
        "best_progress": summary.get("best_progress"),
        "mean_fitness": summary.get("mean_fitness"),
        "evaluated": summary.get("evaluated"),
        "completed_episodes": summary.get("completed_episodes"),
        "completion_rate": summary.get("completion_rate"),
        "death_count": summary.get("death_count"),
        "death_rate": summary.get("death_rate"),
        "species_count": summary.get("species_count"),
        "average_node_count": summary.get("average_node_count"),
        "average_connection_count": summary.get("average_connection_count"),
        "checkpoint_dir": str(experiment_dir),
        "latest_checkpoint": summary.get("latest_checkpoint"),
        "training_metadata": TRAINING_METADATA_FILENAME,
        "behavior_schema_version": summary.get("behavior_schema_version", 0),
        "behavior": summary.get("behavior"),
        "error": None,
    }
    store = ExperimentStore(experiment_dir, record)
    store._write()
    return store


def load_experiment(directory: str | Path) -> ExperimentStore:
    experiment_dir = Path(directory)
    path = experiment_dir / EXPERIMENT_FILENAME
    if not path.is_file():
        raise ExperimentError(f"experiment metadata not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ExperimentError(f"invalid experiment metadata {path}: {exc}") from exc
    return ExperimentStore(experiment_dir, _normalize_record(data, experiment_dir))


def load_experiment_or_none(directory: str | Path) -> ExperimentStore | None:
    if (Path(directory) / EXPERIMENT_FILENAME).is_file():
        return load_experiment(directory)
    return None


def load_or_adopt_experiment(
    directory: str | Path,
    *,
    name: str | None = None,
    metadata: dict | None = None,
) -> ExperimentStore:
    experiment_dir = Path(directory)
    existing = load_experiment_or_none(experiment_dir)
    if existing is not None:
        return existing
    training_metadata = metadata
    if training_metadata is None:
        metadata_path = experiment_dir / TRAINING_METADATA_FILENAME
        if metadata_path.is_file():
            from ai.persistence import load_metadata

            training_metadata = load_metadata(experiment_dir)
    if training_metadata is None:
        raise ExperimentError(f"training metadata not found: {experiment_dir}")
    return create_experiment(
        directory=experiment_dir,
        name=name,
        config=None,
        seed=training_metadata.get("seed"),
        env_seed=training_metadata.get("env_seed", 0),
        max_steps=training_metadata.get("max_steps", 1000),
        checkpoint_every=training_metadata.get("checkpoint_every", 1),
        existing_training_metadata=training_metadata,
        _allow_existing=True,
    )


def _record_from_directory(directory: Path) -> tuple[dict | None, str | None]:
    try:
        experiment = load_experiment(directory)
        return _comparison_summary(experiment.record, directory), None
    except ExperimentError as exc:
        experiment_path = directory / EXPERIMENT_FILENAME
        if experiment_path.is_file():
            return (
                {
                    "id": directory.name,
                    "name": directory.name,
                    "status": "INVALID",
                    "directory": str(directory),
                    "error": str(exc),
                },
                str(exc),
            )
    metadata_path = directory / TRAINING_METADATA_FILENAME
    if not metadata_path.is_file():
        return None, None
    try:
        from ai.persistence import load_metadata

        metadata = load_metadata(directory)
    except Exception as exc:
        return (
            {
                "id": directory.name,
                "name": directory.name,
                "status": "INVALID",
                "directory": str(directory),
                "error": str(exc),
            },
            str(exc),
        )
    summary = _summary_from_training_metadata(metadata)
    return (
        {
            "id": directory.name,
            "name": directory.name,
            "status": "UNKNOWN",
            "directory": str(directory),
            "created_at": None,
            "updated_at": metadata.get("updated_at"),
            "neat_config_fingerprint": metadata.get("neat_config_fingerprint"),
            "seed": metadata.get("seed"),
            "env_seed": metadata.get("env_seed"),
            "max_steps": metadata.get("max_steps"),
            **summary,
        },
        None,
    )


def list_experiments(base_directory: str | Path = "checkpoints") -> list[dict]:
    base = Path(base_directory)
    if not base.exists():
        return []
    if not base.is_dir():
        raise ExperimentError(f"experiment base path is not a directory: {base}")
    directories = set()
    if (base / EXPERIMENT_FILENAME).is_file() or (
        base / TRAINING_METADATA_FILENAME
    ).is_file():
        directories.add(base)
    for path in base.rglob(EXPERIMENT_FILENAME):
        directories.add(path.parent)
    for path in base.rglob(TRAINING_METADATA_FILENAME):
        directories.add(path.parent)
    summaries = []
    for directory in sorted(directories, key=lambda item: str(item)):
        summary, _ = _record_from_directory(directory)
        if summary is not None:
            summaries.append(summary)
    summaries.sort(
        key=lambda item: (
            item.get("created_at") or "",
            str(item.get("directory", "")),
        )
    )
    return summaries


def _comparison_summary(record: dict, directory: Path) -> dict:
    return {
        "id": record.get("id"),
        "name": record.get("name"),
        "status": record.get("status"),
        "directory": str(directory),
        "created_at": record.get("created_at"),
        "updated_at": record.get("updated_at"),
        "neat_config_fingerprint": record.get("neat_config_fingerprint"),
        "seed": record.get("seed"),
        "env_seed": record.get("env_seed"),
        "max_steps": record.get("max_steps"),
        "generations_executed": record.get("generations_executed"),
        "best_fitness": record.get("best_fitness"),
        "best_generation": record.get("best_generation"),
        "mean_fitness": record.get("mean_fitness"),
        "best_progress": record.get("best_progress"),
        "completed_episodes": record.get("completed_episodes"),
        "evaluated": record.get("evaluated"),
        "completion_rate": record.get("completion_rate"),
        "death_count": record.get("death_count"),
        "death_rate": record.get("death_rate"),
        "species_count": record.get("species_count"),
        "average_node_count": record.get("average_node_count"),
        "average_connection_count": record.get("average_connection_count"),
        "checkpoint_dir": record.get("checkpoint_dir", str(directory)),
        "latest_checkpoint": record.get("latest_checkpoint"),
        "behavior_schema_version": record.get("behavior_schema_version", 0),
        "behavior": record.get("behavior"),
        "error": record.get("error"),
    }


def resolve_experiment(
    identifier: str | Path, base_directory: str | Path = "checkpoints"
) -> Path:
    candidate = Path(identifier)
    if candidate.is_dir():
        return candidate
    base = Path(base_directory)
    direct = base / identifier
    if direct.is_dir():
        return direct
    summaries = list_experiments(base)
    matches = [
        item
        for item in summaries
        if item.get("id") == str(identifier) or item.get("name") == str(identifier)
    ]
    unique_directories = {item["directory"] for item in matches}
    if not unique_directories:
        raise ExperimentError(f"experiment not found: {identifier}")
    if len(unique_directories) > 1:
        raise ExperimentError(
            f"ambiguous experiment identifier {identifier!r}; use experiment ID or path"
        )
    return Path(next(iter(unique_directories)))


COMPARISON_FIELDS = (
    ("Experiment name", "name"),
    ("Experiment ID", "id"),
    ("Status", "status"),
    ("NEAT configuration fingerprint", "neat_config_fingerprint"),
    ("Training seed", "seed"),
    ("Environment seed", "env_seed"),
    ("Maximum episode steps", "max_steps"),
    ("Generations executed", "generations_executed"),
    ("Best fitness", "best_fitness"),
    ("Best generation", "best_generation"),
    ("Last mean fitness", "mean_fitness"),
    ("Best progress", "best_progress"),
    ("Completed episodes", "completed_episodes"),
    ("Evaluated genomes", "evaluated"),
    ("Completion rate", "completion_rate"),
    ("Death count", "death_count"),
    ("Death rate", "death_rate"),
    ("Species count", "species_count"),
    ("Average node count", "average_node_count"),
    ("Average connection count", "average_connection_count"),
    ("Latest checkpoint", "latest_checkpoint"),
    ("Checkpoint directory", "checkpoint_dir"),
)


def compare_experiments(
    identifiers,
    base_directory: str | Path = "checkpoints",
) -> dict:
    identifiers = list(identifiers)
    if len(identifiers) < 2:
        raise ExperimentError("at least two experiments are required for comparison")
    summaries = []
    warnings = []
    for identifier in identifiers:
        directory = resolve_experiment(identifier, base_directory)
        summary, error = _record_from_directory(directory)
        if summary is None:
            raise ExperimentError(
                f"no experiment or training metadata found in {directory}"
            )
        summaries.append(summary)
        if error is not None:
            warnings.append(f"{identifier}: {error}")
        if summary.get("status") in ("INVALID", "UNKNOWN"):
            warnings.append(
                f"{summary.get('name', identifier)} has status "
                f"{summary.get('status')}; metrics may be incomplete"
            )
    fingerprints = {
        item.get("neat_config_fingerprint") for item in summaries
    }
    if len(fingerprints) > 1:
        warnings.append(
            "experiments use different NEAT configurations (fingerprints differ); "
            "results are not directly equivalent"
        )
    for field, label in (
        ("seed", "training seeds"),
        ("env_seed", "environment seeds"),
        ("max_steps", "maximum episode steps"),
    ):
        if len({item.get(field) for item in summaries}) > 1:
            warnings.append(
                f"experiments use different {label}; results are not directly equivalent"
            )
    if any(
        item.get("status") not in (STATUS_COMPLETED,)
        for item in summaries
    ):
        warnings.append(
            "one or more experiments are incomplete or interrupted"
        )
    return {
        "schema_version": 1,
        "experiments": summaries,
        "warnings": warnings,
        "fields": [
            {"label": label, "key": key}
            for label, key in COMPARISON_FIELDS
        ],
    }


def _format_value(value) -> str:
    if value is None:
        return "unavailable"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def format_comparison(comparison: dict) -> str:
    headers = ["Metric"] + [
        str(item.get("id") or item.get("name"))
        for item in comparison["experiments"]
    ]
    rows = [
        [entry["label"]]
        + [_format_value(item.get(entry["key"])) for item in comparison["experiments"]]
        for entry in comparison["fields"]
    ]
    widths = [
        max(len(headers[index]), *(len(row[index]) for row in rows))
        for index in range(len(headers))
    ]
    lines = [
        "Experiment comparison",
        " | ".join(
            text.ljust(widths[index]) for index, text in enumerate(headers)
        ),
        "-+-".join("-" * width for width in widths),
    ]
    lines.extend(
        " | ".join(
            text.ljust(widths[index]) for index, text in enumerate(row)
        )
        for row in rows
    )
    if comparison["warnings"]:
        lines.append("")
        lines.append("Warnings:")
        lines.extend(f"- {warning}" for warning in comparison["warnings"])
    return "\n".join(lines)


def format_experiment_list(summaries: list[dict], base_directory: str | Path) -> str:
    if not summaries:
        return f"No experiments found in {base_directory}."
    headers = ["ID", "NAME", "STATUS", "GENERATIONS", "BEST_FITNESS", "CHECKPOINT"]
    rows = [
        [
            _format_value(item.get("id")),
            _format_value(item.get("name")),
            _format_value(item.get("status")),
            _format_value(item.get("generations_executed")),
            _format_value(item.get("best_fitness")),
            _format_value(item.get("latest_checkpoint")),
        ]
        for item in summaries
    ]
    widths = [
        max(len(headers[index]), *(len(row[index]) for row in rows))
        for index in range(len(headers))
    ]
    lines = [
        f"Experiments in {base_directory}:",
        " | ".join(
            text.ljust(widths[index]) for index, text in enumerate(headers)
        ),
        "-+-".join("-" * width for width in widths),
    ]
    lines.extend(
        " | ".join(
            text.ljust(widths[index]) for index, text in enumerate(row)
        )
        for row in rows
    )
    return "\n".join(lines)


def export_comparison(path: str | Path, comparison: dict) -> None:
    output = Path(path)
    suffix = output.suffix.lower()
    if suffix == ".json":
        _atomic_write_json(output, comparison)
        return
    if suffix == ".csv":
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = None
        try:
            descriptor, temporary = tempfile.mkstemp(
                prefix=f".{output.name}.", suffix=".tmp", dir=str(output.parent)
            )
            temporary_path = Path(temporary)
            with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(
                    ["experiment_id", "metric", "value", "status", "configuration_fingerprint"]
                )
                for item in comparison["experiments"]:
                    for field, key in COMPARISON_FIELDS:
                        writer.writerow(
                            [
                                item.get("id"),
                                field,
                                "" if item.get(key) is None else item.get(key),
                                item.get("status"),
                                item.get("neat_config_fingerprint"),
                            ]
                        )
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_path, output)
        except OSError as exc:
            raise ExperimentError(
                f"failed to write comparison export {output}: {exc}"
            ) from exc
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
        return
    raise ExperimentError(
        f"unsupported comparison export format {suffix!r}; use .json or .csv"
    )
