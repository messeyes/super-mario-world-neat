from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ai.behavior.models import (
    BehaviorValidationError,
    EpisodeBehavior,
    JumpEvent,
    MovementEvent,
)

_EVENT_PRIORITY = {
    "movement": 0,
    "jump_start": 1,
    "jump_release": 1,
    "jump_landing": 1,
    "obstacle_encounter": 2,
    "enemy_encounter": 3,
    "episode_death": 4,
    "episode_completion": 4,
    "episode_termination": 4,
}


def validate_event_order(events) -> None:
    previous_step = -1
    previous_priority = -1
    previous_kind = None
    for event in events:
        step = getattr(event, "step", None)
        kind = getattr(event, "kind", None)
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise BehaviorValidationError(
                "invalid behavior data: event step must be a non-negative int"
            )
        priority = _EVENT_PRIORITY.get(kind)
        if priority is None:
            raise BehaviorValidationError(
                f"invalid behavior data: unsupported event kind: {kind!r}"
            )
        if step < previous_step:
            raise BehaviorValidationError(
                "invalid behavior data: events must be ordered by step"
            )
        if step == previous_step and priority < previous_priority:
            raise BehaviorValidationError(
                "invalid behavior data: events at the same step are not ordered by kind"
            )
        previous_step = step
        previous_priority = priority
        previous_kind = kind


@dataclass(frozen=True)
class ArtifactEpisodeReference:
    experiment_dir: Path
    generation: int
    genome_key: int
    artifact: str
    artifact_path: Path
    summary: dict


@dataclass(frozen=True)
class LoadedBehaviorEpisode:
    experiment_dir: Path
    generation: int
    genome_key: int
    artifact_path: Path
    behavior: EpisodeBehavior
    summary: dict


def _artifact_directory(path: Path) -> Path:
    if path.name.endswith(".json"):
        if path.parent.name == "behavior":
            return path.parent.parent
        return path.parent
    if path.is_dir():
        return path
    if path.name.startswith("neat-checkpoint-"):
        return path.parent
    return path.parent


def read_episode_artifact(path: str | Path) -> EpisodeBehavior:
    from ai.persistence import CheckpointError, load_episode_behavior

    artifact_path = Path(path)
    if not artifact_path.is_file():
        raise CheckpointError(f"behavior artifact not found: {artifact_path}")
    behavior = load_episode_behavior(artifact_path)
    validate_event_order(behavior.events)
    return behavior


class BehaviorArtifactReader:
    def __init__(self, directory: str | Path, *, metadata: dict | None = None):
        self.directory = _artifact_directory(Path(directory))
        self._metadata = metadata
        self._reference_cache: dict[int, tuple[ArtifactEpisodeReference, ...]] = {}

    @property
    def metadata(self) -> dict:
        if self._metadata is None:
            from ai.persistence import load_metadata

            self._metadata = load_metadata(self.directory)
        return self._metadata

    @property
    def experiment_id(self) -> str:
        return self.directory.name

    @property
    def latest_generation(self) -> int | None:
        history = self.metadata.get("behavior_history") or []
        return int(history[-1]["generation"]) if history else None

    def generations(self) -> tuple[int, ...]:
        return tuple(
            int(item["generation"])
            for item in self.metadata.get("behavior_history") or []
        )

    def episodes(
        self, generation: int | None = None
    ) -> tuple[ArtifactEpisodeReference, ...]:
        if generation is None:
            generation = self.latest_generation
        if generation is None:
            return ()
        if isinstance(generation, bool) or not isinstance(generation, int):
            raise TypeError("generation must be an int or None")
        if generation < 0:
            raise ValueError("generation must be non-negative")
        if generation in self._reference_cache:
            return self._reference_cache[generation]
        history = self.metadata.get("behavior_history") or []
        selected = None
        for item in history:
            if int(item["generation"]) == generation:
                selected = item
                break
        if selected is None:
            self._reference_cache[generation] = ()
            return ()
        from ai.persistence import behavior_artifact_path

        references = []
        for episode in selected["episodes"]:
            genome_key = int(episode["genome_key"])
            artifact_path = behavior_artifact_path(
                self.directory, generation, genome_key
            )
            references.append(
                ArtifactEpisodeReference(
                    experiment_dir=self.directory,
                    generation=generation,
                    genome_key=genome_key,
                    artifact=episode["artifact"],
                    artifact_path=artifact_path,
                    summary=episode["summary"],
                )
            )
        result = tuple(references)
        self._reference_cache[generation] = result
        return result

    def select(
        self,
        generation: int | None = None,
        genome_key: int | None = None,
    ) -> ArtifactEpisodeReference:
        from ai.persistence import CheckpointError

        references = self.episodes(generation)
        if not references:
            label = (
                f"generation {generation}"
                if generation is not None
                else "any generation"
            )
            raise CheckpointError(
                f"no behavior episodes available for {self.directory} ({label})"
            )
        if genome_key is None:
            return references[0]
        if isinstance(genome_key, bool) or not isinstance(genome_key, int):
            raise TypeError("genome_key must be an int or None")
        for reference in references:
            if reference.genome_key == genome_key:
                return reference
        raise CheckpointError(
            f"behavior episode genome {genome_key} not found in generation "
            f"{references[0].generation} of {self.directory}"
        )

    def load_reference(
        self, reference: ArtifactEpisodeReference
    ) -> LoadedBehaviorEpisode:
        behavior = read_episode_artifact(reference.artifact_path)
        return LoadedBehaviorEpisode(
            experiment_dir=reference.experiment_dir,
            generation=reference.generation,
            genome_key=reference.genome_key,
            artifact_path=reference.artifact_path,
            behavior=behavior,
            summary=reference.summary,
        )

    def load(
        self,
        generation: int | None = None,
        genome_key: int | None = None,
    ) -> LoadedBehaviorEpisode:
        return self.load_reference(self.select(generation, genome_key))

    def load_path(self, path: str | Path) -> LoadedBehaviorEpisode:
        artifact_path = Path(path)
        behavior = read_episode_artifact(artifact_path)
        directory = _artifact_directory(artifact_path)
        name = artifact_path.stem
        generation = 0
        genome_key = 0
        if name.startswith("episode-g") and "-k" in name:
            try:
                generation_text, key_text = name[len("episode-g") :].split(
                    "-k", 1
                )
                generation = int(generation_text)
                genome_key = int(key_text)
            except ValueError:
                pass
        return LoadedBehaviorEpisode(
            experiment_dir=directory,
            generation=generation,
            genome_key=genome_key,
            artifact_path=artifact_path,
            behavior=behavior,
            summary={},
        )

    def movement_events(self, episode: LoadedBehaviorEpisode):
        return tuple(
            event
            for event in episode.behavior.events
            if isinstance(event, MovementEvent)
        )

    def jump_events(self, episode: LoadedBehaviorEpisode):
        return tuple(
            event
            for event in episode.behavior.events
            if isinstance(event, JumpEvent)
        )


def reader_for_experiment(
    identifier: str | Path,
    base_directory: str | Path = "checkpoints",
) -> BehaviorArtifactReader:
    from ai.experiments import resolve_experiment

    directory = resolve_experiment(identifier, base_directory)
    return BehaviorArtifactReader(directory)
