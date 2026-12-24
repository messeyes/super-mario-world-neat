from __future__ import annotations

import difflib
import gzip
import hashlib
import json
import math
import os
import pickle
import random
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import neat

from ai.agent_runner import EpisodeResult
from ai.analytics import (
    ANALYTICS_SCHEMA_VERSION,
    AnalyticsValidationError,
    GenerationAnalytics,
    analytics_from_dict,
    analytics_to_dict,
    apply_analytics_to_stats,
)
from ai.config_loader import NeatConfigurationError, validate_neat_config

PROJECT_NAME = "super-mario-world-neat"
FORMAT_VERSION = 1
METADATA_FILENAME = "training.json"
BEST_GENOME_FILENAME = "best_genome.pkl"
CHECKPOINT_PREFIX = "neat-checkpoint-"

_BEST_RECORD_FIELDS = {
    "key",
    "fitness",
    "generation",
    "snapshot",
    "file",
    "episode",
}


class PersistenceError(RuntimeError):
    pass


class CheckpointError(PersistenceError):
    pass


class ConfigurationMismatchError(CheckpointError):
    pass


@dataclass(frozen=True)
class RestoredTrainingState:
    population: neat.Population
    config: neat.Config
    saved_config: neat.Config
    metadata: dict
    history: list
    analytics_history: list[GenerationAnalytics]
    best_history: list[dict]
    best_genome: neat.DefaultGenome | None
    best_generation: int | None
    best_fitness: float | None
    best_episode: EpisodeResult | None
    generation: int
    seed: int | None
    env_seed: int
    max_steps: int
    checkpoint_every: int
    directory: Path
    latest_checkpoint: str
    checkpoint_created_at: str | None


def _utc_now() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )


def _path_timestamp(path: Path) -> str:
    return (
        datetime.fromtimestamp(path.stat().st_mtime, timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    path = Path(path)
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
        raise CheckpointError(
            f"failed to atomically write {path}: {exc}"
        ) from exc
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def atomic_write_json(path: Path, data: dict) -> None:
    payload = (json.dumps(data, indent=2) + "\n").encode("utf-8")
    _atomic_write_bytes(path, payload)


def atomic_write_pickle(path: Path, value) -> None:
    _atomic_write_bytes(
        path, pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)
    )


def _serialized_config(config: neat.Config) -> str:
    with tempfile.TemporaryDirectory() as temporary:
        path = Path(temporary) / "neat.ini"
        config.save(str(path))
        return path.read_text(encoding="utf-8")


def neat_config_fingerprint(config: neat.Config) -> str:
    return hashlib.sha256(_serialized_config(config).encode("utf-8")).hexdigest()


def config_differences(saved: neat.Config, current: neat.Config) -> str:
    differences = list(
        difflib.unified_diff(
            _serialized_config(saved).splitlines(),
            _serialized_config(current).splitlines(),
            fromfile="saved-config",
            tofile="current-config",
            lineterm="",
        )
    )
    return "\n".join(differences[:200])


def _require_int(
    value, name: str, *, minimum: int | None = None, allow_none: bool = False
) -> int | None:
    if value is None and allow_none:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise CheckpointError(f"invalid training metadata: {name} must be an int")
    if minimum is not None and value < minimum:
        raise CheckpointError(
            f"invalid training metadata: {name} must be >= {minimum}"
        )
    return value


def _require_number(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CheckpointError(
            f"invalid training metadata: {name} must be a number"
        )
    result = float(value)
    if not math.isfinite(result):
        raise CheckpointError(
            f"invalid training metadata: {name} must be finite"
        )
    return result


def _episode_to_dict(episode: EpisodeResult) -> dict:
    return {
        "timesteps": int(episode.timesteps),
        "distance_traveled": float(episode.distance_traveled),
        "final_state": str(episode.final_state),
        "stage": int(episode.stage),
        "died": bool(episode.died),
        "completed": bool(episode.completed),
        "max_progress": float(episode.max_progress),
    }


def _episode_from_dict(data) -> EpisodeResult:
    if not isinstance(data, dict):
        raise CheckpointError(
            "invalid training metadata: episode must be an object"
        )
    required = {
        "timesteps",
        "distance_traveled",
        "final_state",
        "stage",
        "died",
        "completed",
        "max_progress",
    }
    if not required.issubset(data):
        raise CheckpointError(
            "invalid training metadata: episode is missing fields"
        )
    if not isinstance(data["died"], bool) or not isinstance(
        data["completed"], bool
    ):
        raise CheckpointError(
            "invalid training metadata: episode flags must be booleans"
        )
    if not isinstance(data["final_state"], str):
        raise CheckpointError(
            "invalid training metadata: episode final_state must be a string"
        )
    return EpisodeResult(
        timesteps=_require_int(data["timesteps"], "episode.timesteps", minimum=0),
        distance_traveled=_require_number(
            data["distance_traveled"], "episode.distance_traveled"
        ),
        final_state=data["final_state"],
        stage=_require_int(data["stage"], "episode.stage", minimum=0),
        died=data["died"],
        completed=data["completed"],
        max_progress=_require_number(
            data["max_progress"], "episode.max_progress"
        ),
    )


def _stats_to_dict(stats) -> dict:
    return {
        "generation": int(stats.generation),
        "best_fitness": float(stats.best_fitness),
        "mean_fitness": float(stats.mean_fitness),
        "min_fitness": float(stats.min_fitness),
        "species_count": int(stats.species_count),
        "evaluated": int(stats.evaluated),
        "best_progress": float(stats.best_progress),
        "completed": int(stats.completed),
    }


def _stats_from_dict(data):
    from ai.evolution import GenerationStats

    if not isinstance(data, dict):
        raise CheckpointError(
            "invalid training metadata: history entries must be objects"
        )
    required = {
        "generation",
        "best_fitness",
        "mean_fitness",
        "min_fitness",
        "species_count",
        "evaluated",
        "best_progress",
        "completed",
    }
    if not required.issubset(data):
        raise CheckpointError(
            "invalid training metadata: history entry is missing fields"
        )
    return GenerationStats(
        generation=_require_int(
            data["generation"], "history.generation", minimum=0
        ),
        best_fitness=_require_number(
            data["best_fitness"], "history.best_fitness"
        ),
        mean_fitness=_require_number(
            data["mean_fitness"], "history.mean_fitness"
        ),
        min_fitness=_require_number(
            data["min_fitness"], "history.min_fitness"
        ),
        species_count=_require_int(
            data["species_count"], "history.species_count", minimum=0
        ),
        evaluated=_require_int(
            data["evaluated"], "history.evaluated", minimum=0
        ),
        best_progress=_require_number(
            data["best_progress"], "history.best_progress"
        ),
        completed=_require_int(
            data["completed"], "history.completed", minimum=0
        ),
    )


def _validate_snapshot_name(value, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise CheckpointError(
            f"invalid training metadata: {name} must be a filename"
        )
    path = Path(value)
    if path.name != value or value in {".", ".."}:
        raise CheckpointError(
            f"invalid training metadata: {name} must be a plain filename"
        )
    return value


def _validate_best_record(data, current_generation: int) -> dict:
    if not isinstance(data, dict) or set(data) != _BEST_RECORD_FIELDS:
        raise CheckpointError(
            "invalid training metadata: best genome record is malformed"
        )
    record = {
        "key": _require_int(data["key"], "best_history.key"),
        "fitness": _require_number(data["fitness"], "best_history.fitness"),
        "generation": _require_int(
            data["generation"],
            "best_history.generation",
            minimum=0,
        ),
        "snapshot": _validate_snapshot_name(
            data["snapshot"], "best_history.snapshot"
        ),
        "file": data["file"],
        "episode": (
            None
            if data["episode"] is None
            else _episode_to_dict(_episode_from_dict(data["episode"]))
        ),
    }
    if record["generation"] >= current_generation:
        raise CheckpointError(
            "invalid training metadata: best genome generation is out of range"
        )
    if record["file"] != BEST_GENOME_FILENAME:
        raise CheckpointError(
            "invalid training metadata: unexpected best genome filename"
        )
    return record


def validate_metadata(data: dict) -> dict:
    if not isinstance(data, dict):
        raise CheckpointError("invalid training metadata: expected an object")

    if data.get("format_version") != FORMAT_VERSION:
        raise CheckpointError(
            "unsupported training metadata format_version: "
            f"{data.get('format_version')!r}"
        )
    if data.get("project") != PROJECT_NAME:
        raise CheckpointError(
            f"unexpected training metadata project: {data.get('project')!r}"
        )
    fingerprint = data.get("neat_config_fingerprint")
    if not isinstance(fingerprint, str) or not fingerprint:
        raise CheckpointError(
            "invalid training metadata: neat_config_fingerprint is required"
        )

    _require_int(data.get("seed"), "seed", allow_none=True)
    _require_int(data.get("env_seed"), "env_seed")
    _require_int(data.get("max_steps"), "max_steps", minimum=1)
    _require_int(data.get("checkpoint_every"), "checkpoint_every", minimum=1)
    current_generation = _require_int(
        data.get("current_generation"), "current_generation", minimum=0
    )

    history_data = data.get("history")
    if not isinstance(history_data, list):
        raise CheckpointError(
            "invalid training metadata: history must be a list"
        )
    parsed_history = [_stats_from_dict(item) for item in history_data]
    history = [_stats_to_dict(parsed) for parsed in parsed_history]
    if [item["generation"] for item in history] != list(range(current_generation)):
        raise CheckpointError(
            "invalid training metadata: history generations must be contiguous"
        )

    analytics_version = data.get("analytics_schema_version", 0)
    if isinstance(analytics_version, bool) or not isinstance(
        analytics_version, int
    ):
        raise CheckpointError(
            "invalid training metadata: analytics_schema_version must be an int"
        )
    if analytics_version < 0 or analytics_version > ANALYTICS_SCHEMA_VERSION:
        raise CheckpointError(
            "unsupported analytics schema version: "
            f"{analytics_version!r} (supported: {ANALYTICS_SCHEMA_VERSION})"
        )
    analytics_data = data.get("analytics_history", [])
    if not isinstance(analytics_data, list):
        raise CheckpointError(
            "invalid training metadata: analytics_history must be a list"
        )
    if analytics_version == 0 and analytics_data:
        raise CheckpointError(
            "invalid training metadata: analytics_history requires "
            "analytics_schema_version"
        )
    analytics_history = []
    for item in analytics_data:
        try:
            parsed_analytics = analytics_from_dict(item)
        except AnalyticsValidationError as exc:
            raise CheckpointError(
                f"invalid analytics metadata: {exc}"
            ) from exc
        if parsed_analytics.generation >= current_generation:
            raise CheckpointError(
                "invalid analytics metadata: generation is out of range"
            )
        if (
            analytics_history
            and parsed_analytics.generation
            <= analytics_history[-1]["generation"]
        ):
            raise CheckpointError(
                "invalid analytics metadata: analytics generations must increase"
            )
        analytics_history.append(analytics_to_dict(parsed_analytics))

    best_data = data.get("best_history")
    if not isinstance(best_data, list):
        raise CheckpointError(
            "invalid training metadata: best_history must be a list"
        )
    best_history = [
        _validate_best_record(item, current_generation)
        for item in best_data
    ]
    for previous, current in zip(best_history, best_history[1:]):
        if current["generation"] <= previous["generation"]:
            raise CheckpointError(
                "invalid training metadata: best_history generations must increase"
            )
        if current["fitness"] <= previous["fitness"]:
            raise CheckpointError(
                "invalid training metadata: best_history fitness must improve"
            )

    best_genome = data.get("best_genome")
    if best_history:
        expected_best = best_history[-1]
        if best_genome != expected_best:
            raise CheckpointError(
                "invalid training metadata: best_genome does not match best_history"
            )
        if data.get("best_fitness") != expected_best["fitness"]:
            raise CheckpointError(
                "invalid training metadata: best_fitness does not match best_genome"
            )
        if data.get("best_generation") != expected_best["generation"]:
            raise CheckpointError(
                "invalid training metadata: best_generation does not match best_genome"
            )
    else:
        if best_genome is not None:
            raise CheckpointError(
                "invalid training metadata: best_genome requires best_history"
            )
        if data.get("best_fitness") is not None or data.get(
            "best_generation"
        ) is not None:
            raise CheckpointError(
                "invalid training metadata: empty best_history requires empty best fields"
            )

    latest_checkpoint = data.get("latest_checkpoint")
    if latest_checkpoint is not None:
        _validate_snapshot_name(latest_checkpoint, "latest_checkpoint")
    checkpoint_created_at = data.get("checkpoint_created_at")
    if checkpoint_created_at is not None and not isinstance(
        checkpoint_created_at, str
    ):
        raise CheckpointError(
            "invalid training metadata: checkpoint_created_at must be a string or null"
        )
    updated_at = data.get("updated_at")
    if not isinstance(updated_at, str):
        raise CheckpointError(
            "invalid training metadata: updated_at must be a string"
        )

    return {
        "format_version": FORMAT_VERSION,
        "project": PROJECT_NAME,
        "neat_config_fingerprint": fingerprint,
        "seed": data.get("seed"),
        "env_seed": data.get("env_seed"),
        "max_steps": data.get("max_steps"),
        "checkpoint_every": data.get("checkpoint_every"),
        "current_generation": current_generation,
        "history": history,
        "analytics_schema_version": analytics_version,
        "analytics_history": analytics_history,
        "best_history": best_history,
        "best_genome": best_genome,
        "best_fitness": data.get("best_fitness"),
        "best_generation": data.get("best_generation"),
        "latest_checkpoint": latest_checkpoint,
        "checkpoint_created_at": checkpoint_created_at,
        "updated_at": updated_at,
    }


def load_metadata(directory: str | Path) -> dict:
    path = Path(directory) / METADATA_FILENAME
    if not path.is_file():
        raise CheckpointError(f"training metadata not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CheckpointError(
            f"invalid training metadata {path}: {exc}"
        ) from exc
    return validate_metadata(data)


def _load_best_record(
    directory: Path, record: dict
) -> neat.DefaultGenome:
    path = directory / record["snapshot"]
    if not path.is_file():
        raise CheckpointError(f"saved best genome file not found: {path}")
    try:
        with path.open("rb") as handle:
            genome = pickle.load(handle)
    except Exception as exc:
        raise CheckpointError(
            f"invalid or corrupt saved best genome {path}: {exc}"
        ) from exc
    if not isinstance(genome, neat.DefaultGenome):
        raise CheckpointError(
            f"invalid saved best genome {path}: expected a NEAT genome"
        )
    if genome.key != record["key"]:
        raise CheckpointError(
            f"saved best genome {path} key does not match metadata"
        )
    genome.fitness = float(record["fitness"])
    return genome


def _metadata_directory(path: str | Path) -> Path:
    resolved = Path(path)
    if resolved.is_dir():
        return resolved
    if resolved.name == METADATA_FILENAME:
        return resolved.parent
    if resolved.name.startswith(CHECKPOINT_PREFIX):
        return resolved.parent
    if resolved.exists():
        return resolved.parent
    return resolved


def load_best_genome(path: str | Path) -> neat.DefaultGenome | None:
    directory = _metadata_directory(path)
    metadata = load_metadata(directory)
    record = metadata["best_genome"]
    if record is None:
        return None
    return _load_best_record(directory, record)


class TrainingPersistence:
    def __init__(
        self,
        directory: str | Path,
        *,
        config: neat.Config,
        seed: int | None,
        env_seed: int,
        max_steps: int,
        checkpoint_every: int = 1,
        history=None,
        analytics_history=None,
        best_history=None,
        current_generation: int = 0,
        latest_checkpoint: str | None = None,
        checkpoint_created_at: str | None = None,
        experiment=None,
    ):
        self.directory = Path(directory)
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise CheckpointError(
                f"cannot create checkpoint directory {self.directory}: {exc}"
            ) from exc
        self.metadata_path = self.directory / METADATA_FILENAME
        self.best_genome_path = self.directory / BEST_GENOME_FILENAME
        self.config_fingerprint = neat_config_fingerprint(config)
        self.seed = seed
        self.env_seed = env_seed
        self.max_steps = max_steps
        self.checkpoint_every = checkpoint_every
        self.history = list(history or ())
        self.analytics_history = list(analytics_history or ())
        self.best_history = [dict(item) for item in (best_history or ())]
        self.current_generation = current_generation
        self.latest_checkpoint = latest_checkpoint
        self.checkpoint_created_at = checkpoint_created_at
        self.experiment = experiment

    def metadata(self) -> dict:
        best_record = self.best_history[-1] if self.best_history else None
        return {
            "format_version": FORMAT_VERSION,
            "project": PROJECT_NAME,
            "neat_config_fingerprint": self.config_fingerprint,
            "seed": self.seed,
            "env_seed": self.env_seed,
            "max_steps": self.max_steps,
            "checkpoint_every": self.checkpoint_every,
            "current_generation": self.current_generation,
            "history": [_stats_to_dict(item) for item in self.history],
            "analytics_schema_version": ANALYTICS_SCHEMA_VERSION,
            "analytics_history": [
                analytics_to_dict(item) for item in self.analytics_history
            ],
            "best_history": [dict(item) for item in self.best_history],
            "best_genome": dict(best_record) if best_record else None,
            "best_fitness": (
                best_record["fitness"] if best_record else None
            ),
            "best_generation": (
                best_record["generation"] if best_record else None
            ),
            "latest_checkpoint": self.latest_checkpoint,
            "checkpoint_created_at": self.checkpoint_created_at,
            "updated_at": _utc_now(),
        }

    def write_metadata(self) -> None:
        atomic_write_json(self.metadata_path, self.metadata())

    def sync_latest_best(self) -> None:
        if not self.best_history:
            self.best_genome_path.unlink(missing_ok=True)
            return
        record = self.best_history[-1]
        snapshot_path = self.directory / record["snapshot"]
        if not snapshot_path.is_file():
            raise CheckpointError(
                f"saved best genome file not found: {snapshot_path}"
            )
        _atomic_write_bytes(
            self.best_genome_path, snapshot_path.read_bytes()
        )

    def record_generation(
        self,
        stats,
        *,
        best_genome: neat.DefaultGenome | None,
        best_generation: int | None,
        best_fitness: float | None,
        best_episode: EpisodeResult | None,
        analytics: GenerationAnalytics | None = None,
    ) -> None:
        if analytics is None:
            analytics = getattr(stats, "analytics", None)
        if analytics is not None and not isinstance(analytics, GenerationAnalytics):
            raise CheckpointError("invalid analytics record for completed generation")
        self.history = [
            item for item in self.history if item.generation != stats.generation
        ]
        self.history.append(stats)
        self.history.sort(key=lambda item: item.generation)
        self.analytics_history = [
            item
            for item in self.analytics_history
            if item.generation != stats.generation
        ]
        if analytics is not None:
            self.analytics_history.append(analytics)
            self.analytics_history.sort(key=lambda item: item.generation)
        self.current_generation = stats.generation + 1

        if best_genome is not None and best_fitness is not None:
            if (
                not self.best_history
                or best_fitness > self.best_history[-1]["fitness"]
            ):
                snapshot = (
                    f"best-genome-g{best_generation}-k{best_genome.key}.pkl"
                )
                atomic_write_pickle(self.directory / snapshot, best_genome)
                atomic_write_pickle(self.best_genome_path, best_genome)
                self.best_history.append(
                    {
                        "key": int(best_genome.key),
                        "fitness": float(best_fitness),
                        "generation": int(best_generation),
                        "snapshot": snapshot,
                        "file": BEST_GENOME_FILENAME,
                        "episode": (
                            None
                            if best_episode is None
                            else _episode_to_dict(best_episode)
                        ),
                    }
                )
        self.write_metadata()
        if self.experiment is not None:
            self.experiment.record_generation(
                stats,
                analytics=analytics,
                current_generation=self.current_generation,
                best_record=(
                    dict(self.best_history[-1]) if self.best_history else None
                ),
                latest_checkpoint=self.latest_checkpoint,
            )

    def note_checkpoint(self, path: str | Path, generation: int) -> None:
        checkpoint_path = Path(path)
        self.latest_checkpoint = checkpoint_path.name
        if checkpoint_path.is_file():
            self.checkpoint_created_at = _path_timestamp(checkpoint_path)
        else:
            self.checkpoint_created_at = _utc_now()
        self.write_metadata()
        if self.experiment is not None:
            self.experiment.note_checkpoint(checkpoint_path)


class AtomicCheckpointer(neat.Checkpointer):
    def __init__(
        self,
        generation_interval,
        time_interval_seconds=None,
        filename_prefix: str = CHECKPOINT_PREFIX,
        *,
        preserve_existing: bool = False,
        last_generation: int = 0,
        on_checkpoint: Callable[[Path, int], None] | None = None,
    ):
        super().__init__(
            generation_interval,
            time_interval_seconds,
            filename_prefix=filename_prefix,
        )
        self.preserve_existing = preserve_existing
        self.last_generation_checkpoint = last_generation
        self.on_checkpoint = on_checkpoint

    def save_checkpoint(self, config, population, species_set, generation):
        filename = Path(f"{self.filename_prefix}{generation}")
        if self.preserve_existing and filename.exists():
            if self.on_checkpoint is not None:
                self.on_checkpoint(filename, generation)
            return
        payload = (
            generation,
            config,
            population,
            species_set,
            random.getstate(),
        )
        reporters = getattr(species_set, "reporters", None)
        if reporters is not None:
            species_set.reporters = neat.reporting.ReporterSet()
        try:
            serialized = pickle.dumps(
                payload, protocol=pickle.HIGHEST_PROTOCOL
            )
        finally:
            if reporters is not None:
                species_set.reporters = reporters
        compressed = gzip.compress(serialized, compresslevel=5)
        _atomic_write_bytes(filename, compressed)
        if self.on_checkpoint is not None:
            self.on_checkpoint(filename, generation)


def _official_restore(filename: Path, new_config=None):
    return neat.Checkpointer.restore_checkpoint(
        str(filename), new_config=new_config
    )


def restore_population(
    checkpoint_path: str | Path,
    new_config: neat.Config | None = None,
) -> tuple[neat.Population, neat.Config]:
    path = Path(checkpoint_path)
    if not path.is_file():
        raise CheckpointError(f"checkpoint file not found: {path}")
    try:
        probe = _official_restore(path, None)
    except Exception as exc:
        raise CheckpointError(
            f"invalid or corrupt checkpoint {path}: {exc}"
        ) from exc
    saved_config = probe.config
    config = new_config if new_config is not None else saved_config
    has_seed = hasattr(config, "seed")
    original_seed = getattr(config, "seed", None)
    try:
        if has_seed and original_seed is not None:
            config.seed = None
        restored = _official_restore(path, config)
    except Exception as exc:
        raise CheckpointError(
            f"invalid or corrupt checkpoint {path}: {exc}"
        ) from exc
    finally:
        if has_seed:
            config.seed = original_seed
    return restored, saved_config


def restore_training_state(
    checkpoint_path: str | Path,
    *,
    metadata: dict | None = None,
    current_config: neat.Config | None = None,
) -> RestoredTrainingState:
    path = Path(checkpoint_path)
    directory = path.parent
    if metadata is None:
        metadata = load_metadata(directory)

    try:
        restored_population, saved_config = restore_population(
            path, new_config=current_config
        )
        saved_config = validate_neat_config(saved_config)
        if current_config is not None:
            current_config = validate_neat_config(current_config)
    except NeatConfigurationError as exc:
        raise CheckpointError(
            f"checkpoint contains invalid NEAT configuration: {exc}"
        ) from exc

    saved_fingerprint = neat_config_fingerprint(saved_config)
    if saved_fingerprint != metadata["neat_config_fingerprint"]:
        raise CheckpointError(
            "training metadata does not match checkpoint configuration"
        )
    if current_config is not None:
        current_fingerprint = neat_config_fingerprint(current_config)
        if current_fingerprint != saved_fingerprint:
            raise ConfigurationMismatchError(
                "NEAT configuration differs from saved checkpoint:\n"
                + config_differences(saved_config, current_config)
            )

    generation = int(restored_population.generation)
    if generation > metadata["current_generation"]:
        raise CheckpointError(
            "training metadata generation "
            f"{metadata['current_generation']} is older than checkpoint "
            f"generation {generation}"
        )

    analytics_history = []
    for item in metadata.get("analytics_history", []):
        parsed = analytics_from_dict(item)
        if parsed.generation < generation:
            analytics_history.append(parsed)
    analytics_by_generation = {
        item.generation: item for item in analytics_history
    }
    history = []
    for raw_stats in metadata["history"]:
        stats = _stats_from_dict(raw_stats)
        if stats.generation < generation:
            history.append(
                apply_analytics_to_stats(
                    stats, analytics_by_generation.get(stats.generation)
                )
            )
    best_history = [
        dict(item)
        for item in metadata["best_history"]
        if item["generation"] < generation
    ]
    best_record = best_history[-1] if best_history else None
    best_genome = (
        _load_best_record(directory, best_record)
        if best_record is not None
        else None
    )
    best_episode = (
        _episode_from_dict(best_record["episode"])
        if best_record is not None and best_record["episode"] is not None
        else None
    )

    if (
        metadata["latest_checkpoint"] == path.name
        and metadata["checkpoint_created_at"] is not None
    ):
        created_at = metadata["checkpoint_created_at"]
    else:
        created_at = _path_timestamp(path)

    return RestoredTrainingState(
        population=restored_population,
        config=current_config if current_config is not None else saved_config,
        saved_config=saved_config,
        metadata=metadata,
        history=history,
        analytics_history=analytics_history,
        best_history=best_history,
        best_genome=best_genome,
        best_generation=(
            best_record["generation"] if best_record is not None else None
        ),
        best_fitness=(
            best_record["fitness"] if best_record is not None else None
        ),
        best_episode=best_episode,
        generation=generation,
        seed=metadata["seed"],
        env_seed=metadata["env_seed"],
        max_steps=metadata["max_steps"],
        checkpoint_every=metadata["checkpoint_every"],
        directory=directory,
        latest_checkpoint=path.name,
        checkpoint_created_at=created_at,
    )
