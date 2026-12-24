from __future__ import annotations

import pygame

from collections import Counter

from ai.analytics import apply_analytics_to_stats
from ai.behavior import (
    PATTERN_IDS,
    BehaviorArtifactReader,
    EpisodeReplay,
    LoadedBehaviorEpisode,
    compare_episode_behaviors,
    event_to_dict,
    read_episode_artifact,
)
from ai.evolution import GenerationStats
from ai.visualizer.window import VisualWindow
from game.config import GameConfig
from visualization.renderer import GOLD, CREAM, CYAN, GREEN, RED


PANEL_RECT = pygame.Rect(964, 8, 312, 524)
VIEWS = ("overview", "fitness", "species", "diversity", "experiments")
BEHAVIOR_VIEWS = (
    "movement",
    "jumps",
    "obstacles",
    "enemies",
    "behavior",
    "comparison",
)
DASHBOARD_VIEWS = VIEWS + BEHAVIOR_VIEWS
_VIEW_KEYS = {
    pygame.K_1: "overview",
    pygame.K_2: "fitness",
    pygame.K_3: "species",
    pygame.K_4: "diversity",
    pygame.K_5: "experiments",
    pygame.K_6: "movement",
    pygame.K_7: "jumps",
    pygame.K_8: "obstacles",
    pygame.K_9: "enemies",
    pygame.K_0: "behavior",
    pygame.K_c: "comparison",
}


class TrainingViewer:
    def __init__(
        self,
        config: GameConfig,
        *,
        fps: int = 60,
        render_every: int = 1,
        window: VisualWindow | None = None,
    ):
        if isinstance(render_every, bool) or not isinstance(render_every, int):
            raise TypeError("render_every must be an int")
        if render_every <= 0:
            raise ValueError("render_every must be positive")
        self.config = config
        self.render_every = render_every
        self.window = (
            window
            if window is not None
            else VisualWindow(config, fps=fps, title="Super Mario World NEAT - Training")
        )
        self.generation: int | None = None
        self.total_genomes = 0
        self.evaluated = 0
        self.generation_stats: GenerationStats | None = None
        self.history: list[GenerationStats] = []
        self.best_fitness: float | None = None
        self.mean_fitness: float | None = None
        self.best_progress: float | None = None
        self.completed = 0
        self.species_count = 0
        self.current_genome_key: int | None = None
        self.current_fitness: float | None = None
        self.current_calculating = False
        self.current_progress = 0.0
        self.current_timesteps = 0
        self.current_max_steps = 0
        self.current_distance = 0.0
        self.current_player_state = "-"
        self.current_final_state = "-"
        self.current_died = False
        self.current_completed = False
        self._render_current = False
        self.view_index = 0
        self.view = VIEWS[0]
        self.analytics_history = []
        self.experiment_record: dict | None = None
        self.behavior_reader: BehaviorArtifactReader | None = None
        self.selected_generation: int | None = None
        self.selected_genome_key: int | None = None
        self.selected_artifact_ref = None
        self.loaded_episode: LoadedBehaviorEpisode | None = None
        self.loaded_behavior = None
        self.behavior_error: str | None = None
        self.behavior_cache: dict | None = None
        self.comparison: dict | None = None
        self.comparison_entries: list = []
        self.replay: EpisodeReplay | None = None
        self.replay_active = False
        self.replay_error: str | None = None
        self.replay_cache: dict | None = None
        self.replay_marker_index: int | None = None
        self._last_replay_tick: int | None = None
        if hasattr(self.window, "key_callback"):
            self.window.key_callback = self.handle_dashboard_key

    @property
    def views(self) -> tuple[str, ...]:
        return VIEWS

    @property
    def dashboard_views(self) -> tuple[str, ...]:
        return DASHBOARD_VIEWS

    def handle_dashboard_key(self, key: int) -> bool:
        if self.replay_active:
            return self._handle_replay_key(key)
        if key in (pygame.K_TAB, pygame.K_RIGHT):
            self.next_view()
            return True
        if key == pygame.K_LEFT:
            self.previous_view()
            return True
        if key == pygame.K_PAGEDOWN:
            self._cycle_dashboard_view(1)
            return True
        if key == pygame.K_PAGEUP:
            self._cycle_dashboard_view(-1)
            return True
        if key in _VIEW_KEYS:
            self.set_view(_VIEW_KEYS[key])
            return True
        if key == pygame.K_g:
            self.cycle_generation(1)
            return True
        if key == pygame.K_LEFTBRACKET:
            self.cycle_episode(-1)
            return True
        if key == pygame.K_RIGHTBRACKET:
            self.cycle_episode(1)
            return True
        if key == pygame.K_a:
            self.add_selected_to_comparison()
            self.set_view("comparison")
            return True
        if key in (pygame.K_RETURN, pygame.K_KP_ENTER):
            self.open_replay()
            return True
        return False

    def _handle_replay_key(self, key: int) -> bool:
        replay = self.replay
        if replay is None:
            return False
        if key == pygame.K_r:
            self.close_replay()
            return True
        if key == pygame.K_SPACE:
            replay.toggle_play()
            self._last_replay_tick = None
            self._draw_side_panel()
            self.window.present()
            return True
        if key == pygame.K_LEFT:
            replay.step_backward()
            self._draw_side_panel()
            self.window.present()
            return True
        if key == pygame.K_RIGHT:
            replay.step_forward()
            self._draw_side_panel()
            self.window.present()
            return True
        if key == pygame.K_UP:
            self.select_replay_marker(-1)
            return True
        if key == pygame.K_DOWN:
            self.select_replay_marker(1)
            return True
        if key == pygame.K_HOME:
            replay.restart()
            self.replay_marker_index = None
            self._draw_side_panel()
            self.window.present()
            return True
        if key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
            replay.increase_speed()
            self._draw_side_panel()
            self.window.present()
            return True
        if key in (pygame.K_MINUS, pygame.K_KP_MINUS, pygame.K_UNDERSCORE):
            replay.decrease_speed()
            self._draw_side_panel()
            self.window.present()
            return True
        if key == pygame.K_TAB:
            self.select_replay_marker(1)
            return True
        return False

    def _cycle_dashboard_view(self, delta: int) -> None:
        index = DASHBOARD_VIEWS.index(self.view)
        self.set_view(DASHBOARD_VIEWS[(index + delta) % len(DASHBOARD_VIEWS)])

    def set_view(self, view: str) -> None:
        normalized = str(view).lower()
        if normalized not in DASHBOARD_VIEWS:
            raise ValueError(f"unknown dashboard view: {view!r}")
        self.replay_active = False
        self.view_index = DASHBOARD_VIEWS.index(normalized)
        self.view = normalized
        if not self.window.closed:
            if normalized in BEHAVIOR_VIEWS:
                self._ensure_loaded_episode()
            self._draw_side_panel()
            self.window.present()

    def next_view(self) -> str:
        index = VIEWS.index(self.view) if self.view in VIEWS else 0
        self.set_view(VIEWS[(index + 1) % len(VIEWS)])
        return self.view

    def previous_view(self) -> str:
        index = VIEWS.index(self.view) if self.view in VIEWS else 0
        self.set_view(VIEWS[(index - 1) % len(VIEWS)])
        return self.view

    def set_behavior_reader(self, reader: BehaviorArtifactReader | None) -> None:
        if reader is not None and not isinstance(reader, BehaviorArtifactReader):
            raise TypeError("reader must be a BehaviorArtifactReader or None")
        self.behavior_reader = reader
        self.loaded_episode = None
        self.loaded_behavior = None
        self.behavior_cache = None
        self.selected_artifact_ref = None
        self.behavior_error = None
        self.selected_generation = None
        self.selected_genome_key = None
        if reader is None:
            return
        generations = reader.generations()
        if generations:
            self.select_generation(generations[-1])

    def select_behavior_experiment(
        self,
        identifier: str | Path,
        base_directory: str | Path = "checkpoints",
    ) -> BehaviorArtifactReader:
        from ai.behavior import reader_for_experiment

        reader = reader_for_experiment(identifier, base_directory)
        self.set_behavior_reader(reader)
        return reader

    def _ensure_behavior_reader(self) -> BehaviorArtifactReader | None:
        if self.behavior_reader is not None:
            return self.behavior_reader
        if self.experiment_record:
            directory = self.experiment_record.get("checkpoint_dir")
            if directory:
                try:
                    from pathlib import Path

                    candidate = Path(directory)
                    if (candidate / "training.json").is_file():
                        self.set_behavior_reader(BehaviorArtifactReader(candidate))
                except Exception as exc:
                    self.behavior_error = str(exc)
        return self.behavior_reader

    def available_generations(self) -> tuple[int, ...]:
        reader = self._ensure_behavior_reader()
        return reader.generations() if reader is not None else ()

    def select_generation(self, generation: int | None = None) -> int | None:
        reader = self._ensure_behavior_reader()
        if reader is None:
            return None
        generations = reader.generations()
        if not generations:
            self.selected_generation = None
            return None
        if generation is None:
            generation = generations[-1]
        if generation not in generations:
            raise ValueError(f"behavior generation not found: {generation}")
        references = reader.episodes(generation)
        self.selected_generation = generation
        self.selected_artifact_ref = references[0] if references else None
        self.selected_genome_key = (
            references[0].genome_key if references else None
        )
        self._clear_loaded_behavior()
        return generation

    def cycle_generation(self, delta: int) -> int | None:
        reader = self._ensure_behavior_reader()
        if reader is None:
            return None
        generations = reader.generations()
        if not generations:
            return None
        if self.selected_generation not in generations:
            index = len(generations) - 1
        else:
            index = generations.index(self.selected_generation)
        generation = generations[(index + delta) % len(generations)]
        return self.select_generation(generation)

    def select_episode(self, genome_key: int | None = None) -> int | None:
        reader = self._ensure_behavior_reader()
        if reader is None:
            return None
        generation = self.selected_generation
        if generation is None and reader.generations():
            generation = reader.latest_generation
        references = reader.episodes(generation)
        if not references:
            self.selected_artifact_ref = None
            self.selected_genome_key = None
            return None
        if genome_key is None:
            reference = references[0]
        else:
            reference = reader.select(generation, genome_key)
        self.selected_artifact_ref = reference
        self.selected_generation = reference.generation
        self.selected_genome_key = reference.genome_key
        self._clear_loaded_behavior()
        return reference.genome_key

    def cycle_episode(self, delta: int) -> int | None:
        reader = self._ensure_behavior_reader()
        if reader is None:
            return None
        generation = self.selected_generation
        if generation is None and reader.generations():
            generation = reader.latest_generation
        references = reader.episodes(generation)
        if not references:
            return None
        keys = [item.genome_key for item in references]
        if self.selected_genome_key in keys:
            index = keys.index(self.selected_genome_key)
        else:
            index = 0
        return self.select_episode(keys[(index + delta) % len(keys)])

    def _clear_loaded_behavior(self) -> None:
        self.loaded_episode = None
        self.loaded_behavior = None
        self.behavior_cache = None
        self.behavior_error = None
        if self.replay is None or not self.replay_active:
            self.replay = None
            self.replay_cache = None

    def _ensure_loaded_episode(self) -> bool:
        if self.loaded_behavior is not None:
            return True
        if self.selected_artifact_ref is None:
            reader = self._ensure_behavior_reader()
            if reader is not None and self.selected_genome_key is None:
                if reader.generations():
                    self.select_generation(self.selected_generation)
        if self.selected_artifact_ref is None:
            return False
        try:
            loaded = self.behavior_reader.load_reference(
                self.selected_artifact_ref
            )
        except Exception as exc:
            self._clear_loaded_behavior()
            self.behavior_error = str(exc)
            return False
        self.set_loaded_episode(loaded)
        return True

    def set_loaded_episode(self, episode) -> None:
        if isinstance(episode, LoadedBehaviorEpisode):
            loaded = episode
            behavior = loaded.behavior
            self.loaded_episode = loaded
        else:
            from ai.behavior import EpisodeBehavior

            if not isinstance(episode, EpisodeBehavior):
                raise TypeError(
                    "episode must be a LoadedBehaviorEpisode or EpisodeBehavior"
                )
            loaded = None
            behavior = episode
            self.loaded_episode = None
        self.loaded_behavior = behavior
        self.behavior_error = None
        self.behavior_cache = self._prepare_behavior_cache(behavior, loaded)
        if self.replay_active:
            self.close_replay()

    def _prepare_behavior_cache(self, behavior, loaded) -> dict:
        jumps = tuple(
            event for event in behavior.events if event.kind.startswith("jump_")
        )
        obstacles = tuple(
            event for event in behavior.events if event.kind == "obstacle_encounter"
        )
        enemies = tuple(
            event for event in behavior.events if event.kind == "enemy_encounter"
        )
        movement = tuple(
            event for event in behavior.events if event.kind == "movement"
        )
        landed = tuple(
            event for event in jumps if event.kind == "jump_landing"
        )
        return {
            "label": (
                f"{loaded.experiment_dir.name}:g{loaded.generation}:k{loaded.genome_key}"
                if loaded is not None
                else "selected episode"
            ),
            "movement": movement,
            "jumps": jumps,
            "landed_jumps": landed,
            "obstacles": obstacles,
            "enemies": enemies,
            "position_series": self._downsample_points(
                [(event.step, event.x) for event in movement]
            ),
            "velocity_series": self._downsample_points(
                [(event.step, event.vx) for event in movement]
            ),
            "jump_durations": self._downsample_points(
                [
                    (index + 1, event.duration)
                    for index, event in enumerate(landed)
                    if event.duration is not None
                ]
            ),
            "jump_displacements": self._downsample_points(
                [
                    (index + 1, event.horizontal_displacement)
                    for index, event in enumerate(landed)
                    if event.horizontal_displacement is not None
                ]
            ),
            "obstacle_distances": self._downsample_points(
                [
                    (index + 1, event.distance)
                    for index, event in enumerate(obstacles)
                ]
            ),
            "enemy_distances": self._downsample_points(
                [
                    (index + 1, event.distance)
                    for index, event in enumerate(enemies)
                ]
            ),
            "obstacle_events": self._downsample_points(
                [(event.step, 1.0) for event in obstacles], max_points=144
            ),
            "enemy_events": self._downsample_points(
                [(event.step, 1.0) for event in enemies], max_points=144
            ),
            "jump_events": self._downsample_points(
                [(event.step, 1.0) for event in jumps], max_points=144
            ),
            "movement_timeline": self._downsample_items(movement, max_points=144),
            "jump_timeline": self._downsample_items(jumps, max_points=64),
            "obstacle_timeline": self._downsample_items(obstacles, max_points=64),
            "enemy_timeline": self._downsample_items(enemies, max_points=64),
            "patterns": tuple(behavior.patterns),
        }

    @staticmethod
    def _downsample_items(items, *, max_points: int = 64):
        items = tuple(items)
        if len(items) <= max_points:
            return items
        stride = len(items) / float(max_points)
        selected = [
            items[min(len(items) - 1, int(index * stride))]
            for index in range(max_points - 1)
        ]
        selected.append(items[-1])
        return tuple(selected)

    @staticmethod
    def _downsample_points(points, *, max_points: int = 288):
        points = [(float(x), float(y)) for x, y in points]
        if len(points) <= max_points:
            return tuple(points)
        stride = len(points) / float(max_points)
        selected = [
            points[min(len(points) - 1, int(index * stride))]
            for index in range(max_points - 1)
        ]
        selected.append(points[-1])
        return tuple(selected)

    def open_replay(self, generation=None, genome_key=None) -> EpisodeReplay | None:
        if generation is not None or genome_key is not None:
            reader = self._ensure_behavior_reader()
            if reader is None:
                return None
            try:
                if generation is not None:
                    self.select_generation(generation)
                if genome_key is not None:
                    self.select_episode(genome_key)
            except Exception as exc:
                self.replay_error = str(exc)
                return None
        if not self._ensure_loaded_episode():
            return None
        return self.start_replay(self.loaded_behavior)

    def open_replay_path(self, path) -> EpisodeReplay | None:
        try:
            behavior = read_episode_artifact(path)
        except Exception as exc:
            self.replay_error = str(exc)
            return None
        self.set_loaded_episode(behavior)
        return self.start_replay(behavior)

    def start_replay(self, behavior) -> EpisodeReplay | None:
        try:
            replay = EpisodeReplay(behavior)
        except Exception as exc:
            self.replay_error = str(exc)
            return None
        self.replay = replay
        self.replay_active = True
        self.replay_error = None
        self.replay_marker_index = None
        self._last_replay_tick = None
        self.replay_cache = {
            "path": self._downsample_points(
                [(point[1], point[2]) for point in replay.trajectory],
                max_points=144,
            ),
            "markers": self._downsample_items(replay.markers, max_points=64),
        }
        if not self.window.closed:
            self._draw_side_panel()
            self.window.present()
        return replay

    def close_replay(self) -> str:
        self.replay_active = False
        self.replay = None
        self.replay_cache = None
        self.replay_marker_index = None
        self._last_replay_tick = None
        if not self.window.closed:
            self._draw_side_panel()
            self.window.present()
        return self.view

    def select_replay_marker(self, direction: int) -> int | None:
        replay = self.replay
        if replay is None or not replay.markers:
            return None
        step = replay.current_step
        if direction > 0:
            candidates = [
                item for item in replay.markers if item.step > step
            ]
            marker = candidates[0] if candidates else replay.markers[0]
        else:
            candidates = [
                item for item in replay.markers if item.step < step
            ]
            marker = candidates[-1] if candidates else replay.markers[-1]
        replay.select_event(marker.index)
        self.replay_marker_index = marker.index
        if not self.window.closed:
            self._draw_side_panel()
            self.window.present()
        return marker.index

    def compare_behaviors(self, entries) -> dict:
        comparison = compare_episode_behaviors(entries)
        self.set_comparison(comparison)
        return comparison

    def add_selected_to_comparison(self):
        if not self._ensure_loaded_episode():
            return None
        self.comparison_entries.append(self.loaded_episode or self.loaded_behavior)
        self.comparison = compare_episode_behaviors(self.comparison_entries)
        return self.comparison

    def set_comparison(self, comparison: dict | None) -> None:
        self.comparison = comparison

    def load_history(self, history, *, analytics_history=None) -> None:
        analytics_by_generation = {
            item.generation: item for item in (analytics_history or ())
        }
        loaded = []
        for stats in history:
            analytics = getattr(stats, "analytics", None)
            if analytics is None:
                analytics = analytics_by_generation.get(stats.generation)
            loaded.append(apply_analytics_to_stats(stats, analytics))
        self.history = loaded
        self.analytics_history = [
            item for item in (analytics_history or ()) if item is not None
        ]
        if not loaded:
            return
        last = loaded[-1]
        self.generation_stats = last
        self.generation = last.generation
        while len(self.analytics_history) < len(loaded):
            analytics = getattr(last, "analytics", None)
            if analytics is None:
                break
            self.analytics_history.append(analytics)
            break
        self.total_genomes = last.evaluated
        self.evaluated = last.evaluated
        self.best_fitness = last.best_fitness
        self.mean_fitness = last.mean_fitness
        self.best_progress = last.best_progress
        self.completed = last.completed
        self.species_count = last.species_count

    def set_experiment(self, record: dict | None) -> None:
        self.experiment_record = dict(record) if record is not None else None

    def generation_started(self, generation: int, *, total_genomes: int) -> None:
        self.generation = generation
        self.total_genomes = total_genomes
        self.evaluated = 0
        self.generation_stats = None
        self.best_fitness = None
        self.mean_fitness = None
        self.best_progress = None
        self.completed = 0
        self.species_count = 0
        self.current_genome_key = None
        self.current_fitness = None
        self.current_calculating = False
        self.current_progress = 0.0
        self.current_timesteps = 0
        self.current_max_steps = 0
        self.current_distance = 0.0
        self.current_player_state = "-"
        self.current_final_state = "-"
        self.current_died = False
        self.current_completed = False

    def genome_started(
        self,
        genome_key: int,
        index: int,
        total: int,
        max_steps: int,
    ) -> None:
        if self.replay_active:
            self.window.process_events()
            self._advance_replay_presentation()
            self._draw_side_panel()
            self.window.present()
            return
        self.current_genome_key = genome_key
        self.current_fitness = None
        self.current_calculating = True
        self.current_progress = 0.0
        self.current_timesteps = 0
        self.current_max_steps = max_steps
        self.current_distance = 0.0
        self.current_player_state = "-"
        self.current_final_state = "PLAYING"
        self.current_died = False
        self.current_completed = False
        self._render_current = index % self.render_every == 0

    def episode_step(
        self,
        env,
        genome_key: int,
        timesteps: int,
        max_progress: float,
        distance: float,
    ) -> None:
        self.current_genome_key = genome_key
        self.current_fitness = None
        self.current_calculating = True
        self.current_timesteps = int(timesteps)
        self.current_progress = min(1.0, max(0.0, float(max_progress)))
        self.current_distance = float(distance)
        player_state = env.get_player_state()
        self.current_player_state = str(player_state.get("form", "-")).upper()
        self.current_final_state = env.state.value.upper()
        self.current_died = bool(env.is_dead)
        self.current_completed = bool(env.is_completed)

        if not self._render_current:
            self.window.process_events()
            if self.window.paused:
                self.window.wait_if_paused(self._draw_paused_panel)
            return

        self.window.process_events()
        if self.window.paused:
            self.window.wait_if_paused(
                lambda: self._draw_episode(env, paused=True)
            )
        terminal = (
            env.done
            or env.is_dead
            or (
                self.current_max_steps > 0
                and self.current_timesteps >= self.current_max_steps
            )
        )
        stride = max(1, int(round(self.window.speed)))
        should_draw = (
            self.current_timesteps == 0
            or terminal
            or self.current_timesteps % stride == 0
        )
        if should_draw:
            self._draw_episode(env)
        self.window.pace_step()

    def _advance_replay_presentation(self) -> None:
        if not self.replay_active or self.replay is None:
            return
        now = pygame.time.get_ticks()
        elapsed = (
            0.0
            if self._last_replay_tick is None
            else max(0.0, (now - self._last_replay_tick) / 1000.0)
        )
        self._last_replay_tick = now
        if self.replay.playing:
            self.replay.update(elapsed)

    def genome_finished(self, evaluation, index: int, total: int) -> None:
        self.current_genome_key = evaluation.genome_key
        self.current_fitness = float(evaluation.fitness)
        self.current_calculating = False
        episode = evaluation.episode
        self.current_timesteps = episode.timesteps
        self.current_progress = min(1.0, max(0.0, episode.max_progress))
        self.current_distance = float(episode.distance_traveled)
        self.current_died = episode.died
        self.current_completed = episode.completed
        self.current_final_state = episode.final_state.upper()
        self.evaluated = max(self.evaluated, index + 1)
        if self._render_current:
            self._draw_side_panel()
            self.window.present()

    def generation_finished(self, stats: GenerationStats) -> None:
        if self.history and self.history[-1].generation == stats.generation:
            self.history[-1] = stats
        else:
            self.history.append(stats)
        if stats.analytics is not None:
            if (
                self.analytics_history
                and self.analytics_history[-1].generation == stats.generation
            ):
                self.analytics_history[-1] = stats.analytics
            else:
                self.analytics_history.append(stats.analytics)
        self.generation_stats = stats
        self.generation = stats.generation
        if not self.total_genomes:
            self.total_genomes = stats.evaluated
        self.evaluated = stats.evaluated
        self.best_fitness = stats.best_fitness
        self.mean_fitness = stats.mean_fitness
        self.best_progress = stats.best_progress
        self.completed = stats.completed
        self.species_count = stats.species_count
        self._draw_side_panel()
        self.window.present()

    def _draw_episode(self, env, *, paused: bool = False) -> None:
        renderer = self.window.renderer
        renderer.draw(env)
        if paused:
            self._draw_pause_overlay()
        self._draw_side_panel()
        self.window.present()

    def _draw_pause_overlay(self) -> None:
        renderer = self.window.renderer
        renderer._overlay(130)
        renderer._text(
            "PAUSED",
            renderer.width // 2,
            220,
            GOLD,
            scale=4,
            center=True,
        )
        renderer._text(
            "SPACE: RESUME",
            renderer.width // 2,
            280,
            CREAM,
            scale=2,
            center=True,
        )
        renderer._text(
            "ESC: STOP  +/-: SPEED",
            renderer.width // 2,
            310,
            CYAN,
            scale=1,
            center=True,
        )

    def _draw_paused_panel(self) -> None:
        self._draw_side_panel()

    def _draw_side_panel(self) -> None:
        renderer = self.window.renderer
        renderer._panel(PANEL_RECT)
        if self.replay_active:
            self._draw_replay_panel()
            return
        self._text("VISUAL TRAINING", 976, 16, GOLD, scale=2)
        if self.view == "overview":
            self._draw_overview_view()
        elif self.view == "fitness":
            self._draw_fitness_view()
        elif self.view == "species":
            self._draw_species_view()
        elif self.view == "diversity":
            self._draw_diversity_view()
        elif self.view == "experiments":
            self._draw_experiments_view()
        elif self.view == "movement":
            self._draw_movement_view()
        elif self.view == "jumps":
            self._draw_jumps_view()
        elif self.view == "obstacles":
            self._draw_obstacles_view()
        elif self.view == "enemies":
            self._draw_enemies_view()
        elif self.view == "behavior":
            self._draw_behavior_view()
        else:
            self._draw_comparison_view()
        if self.view in VIEWS:
            footer = f"VIEW {self.view_index + 1}/{len(VIEWS)}: {self.view.upper()} | TAB/ARROWS"
        else:
            footer = (
                f"VIEW {self.view_index + 1}/{len(DASHBOARD_VIEWS)}: "
                f"{self.view.upper()} | PGUP/PGDN | 1-9,0,C"
            )
        self._text(footer, 976, 518, CREAM, scale=1)

    def _draw_overview_view(self) -> None:
        generation = "-" if self.generation is None else str(self.generation)
        total = "-" if not self.total_genomes else str(self.total_genomes)
        self._text(f"GENERATION: {generation}", 976, 40, CREAM)
        self._text(f"POPULATION: {total}", 976, 55, CREAM)
        self._text(f"EVALUATED: {self.evaluated}", 976, 70, CREAM)
        self._text(
            f"BEST FITNESS: {self._format_float(self.best_fitness)}",
            976,
            85,
            GOLD,
        )
        self._text(
            f"MEAN FITNESS: {self._format_float(self.mean_fitness)}",
            976,
            100,
            CYAN,
        )
        self._text(
            f"BEST PROGRESS: {self._format_progress(self.best_progress)}",
            976,
            115,
            GREEN,
        )
        self._text(
            f"COMPLETION RATE: {self._format_progress(self._completion_rate())} | DONE: {self.completed}",
            976,
            130,
            CREAM,
        )
        self._text(f"SPECIES: {self.species_count}", 976, 145, CREAM)

        self._text("EPISODE", 976, 160, GOLD)
        genome = "-" if self.current_genome_key is None else str(self.current_genome_key)
        self._text(f"GENOME: {genome}", 976, 174, CREAM)
        fitness = (
            "CALCULATING"
            if self.current_calculating
            else self._format_float(self.current_fitness)
        )
        self._text(f"FITNESS: {fitness}", 976, 189, GOLD)
        self._text(
            f"PROGRESS: {self._format_progress(self.current_progress)}",
            976,
            204,
            GREEN,
        )
        steps_total = (
            str(self.current_max_steps) if self.current_max_steps else "-"
        )
        self._text(
            f"STEPS: {self.current_timesteps}/{steps_total}",
            976,
            219,
            CREAM,
        )
        self._text(f"MARIO: {self.current_player_state}", 976, 234, GREEN)
        self._text(f"STATE: {self.current_final_state}", 976, 249, CYAN)
        self._text(
            f"DISTANCE: {self.current_distance:.2f}",
            976,
            264,
            CREAM,
        )
        self._text(
            f"DIED: {'YES' if self.current_died else 'NO'}",
            976,
            279,
            RED if self.current_died else CREAM,
        )
        self._text(
            f"COMPLETED: {'YES' if self.current_completed else 'NO'}",
            976,
            294,
            GREEN if self.current_completed else CREAM,
        )

        self._text("HISTORY", 976, 308, GOLD)
        self._draw_history_graph()

    def _draw_fitness_view(self) -> None:
        last = self.generation_stats
        previous = self.history[-2] if len(self.history) > 1 else None
        improvement = (
            last.best_fitness - previous.best_fitness
            if last is not None and previous is not None
            else None
        )
        self._text(
            f"GENERATION: {'-' if self.generation is None else self.generation}",
            976,
            40,
            CREAM,
        )
        self._text(
            f"BEST: {self._format_float(None if last is None else last.best_fitness)}",
            976,
            56,
            GOLD,
        )
        self._text(
            f"MEAN: {self._format_float(None if last is None else last.mean_fitness)}",
            976,
            72,
            CYAN,
        )
        self._text(
            f"MIN: {self._format_float(None if last is None else last.min_fitness)}",
            976,
            88,
            CREAM,
        )
        stddev = getattr(last, "fitness_stddev", None)
        self._text(f"STD DEV: {self._format_float(stddev)}", 976, 104, CREAM)
        self._text(
            f"IMPROVEMENT: {self._format_float(improvement)}",
            976,
            120,
            GREEN if improvement is not None and improvement > 0 else CREAM,
        )
        self._text(
            f"COMPLETION RATE: {self._format_progress(self._completion_rate())}",
            976,
            136,
            GREEN,
        )
        self._text("FITNESS BY GENERATION", 976, 160, GOLD)
        self._draw_series_graph(
            (
                ([item.best_fitness for item in self.history], GOLD, "BEST"),
                ([item.mean_fitness for item in self.history], CYAN, "MEAN"),
                ([item.min_fitness for item in self.history], RED, "MIN"),
            ),
            pygame.Rect(976, 174, 288, 326),
        )

    def _draw_species_view(self) -> None:
        analytics = self._latest_analytics()
        species = analytics.species if analytics is not None else None
        self._text(
            f"SPECIES COUNT: {self.species_count}",
            976,
            40,
            GOLD,
        )
        self._text(
            "LARGEST: "
            f"{'-' if species is None or species.largest_size is None else species.largest_size}",
            976,
            56,
            CREAM,
        )
        self._text(
            "SMALLEST: "
            f"{'-' if species is None or species.smallest_size is None else species.smallest_size}",
            976,
            72,
            CREAM,
        )
        self._text(
            f"AVERAGE SIZE: {self._format_float(None if species is None else species.average_size)}",
            976,
            88,
            CREAM,
        )
        self._text(
            "APPEARING/DISAPPEARED: "
            f"{'-' if species is None else species.new_species_count}/"
            f"{'-' if species is None else species.disappeared_species_count}",
            976,
            104,
            CYAN,
        )
        self._text("SPECIES COUNT HISTORY", 976, 128, GOLD)
        self._draw_series_graph(
            (
                (
                    [item.species_count for item in self.history],
                    GOLD,
                    "SPECIES",
                ),
            ),
            pygame.Rect(976, 142, 288, 142),
        )
        self._text("LATEST SPECIES", 976, 294, GOLD)
        if species is None or not species.species:
            self._text("NO SPECIES ANALYTICS YET", 976, 310, CYAN)
            return
        y = 310
        for item in species.species[:8]:
            self._text(
                f"ID {item.id}: SIZE {item.population_size} "
                f"BEST {self._format_float(item.best_fitness)} "
                f"AGE {self._empty_dash(item.age_generations)} "
                f"STAG {self._empty_dash(item.stagnation_generations)}",
                976,
                y,
                CREAM,
                scale=1,
            )
            y += 13

    def _draw_diversity_view(self) -> None:
        analytics = self._latest_analytics()
        complexity = analytics.complexity if analytics is not None else None
        diversity = analytics.diversity if analytics is not None else None
        self._text(
            f"AVG NODES: {self._format_float(None if complexity is None else complexity.average_node_count)}",
            976,
            40,
            GOLD,
        )
        self._text(
            "AVG CONNECTIONS: "
            f"{self._format_float(None if complexity is None else complexity.average_connection_count)}",
            976,
            56,
            CYAN,
        )
        self._text(
            "NODE RANGE: "
            f"{self._empty_dash(None if complexity is None else complexity.minimum_node_count)}-"
            f"{self._empty_dash(None if complexity is None else complexity.maximum_node_count)}",
            976,
            72,
            CREAM,
        )
        self._text(
            "CONNECTION RANGE: "
            f"{self._empty_dash(None if complexity is None else complexity.minimum_connection_count)}-"
            f"{self._empty_dash(None if complexity is None else complexity.maximum_connection_count)}",
            976,
            88,
            CREAM,
        )
        self._text(
            "DISTINCT STRUCTURES: "
            f"{self._empty_dash(None if diversity is None else diversity.distinct_structure_count)}",
            976,
            104,
            CREAM,
        )
        self._text(
            "STRUCTURE RATIO: "
            f"{self._format_float(None if diversity is None else diversity.structure_diversity_ratio)}",
            976,
            120,
            CREAM,
        )
        self._text(
            "SPECIES SIZE ENTROPY: "
            f"{self._format_float(None if diversity is None else diversity.species_size_entropy)}",
            976,
            136,
            CREAM,
        )
        self._text("COMPLEXITY HISTORY", 976, 160, GOLD)
        self._draw_series_graph(
            (
                (
                    [self._metric(item, "avg_node_count") for item in self.history],
                    GOLD,
                    "NODES",
                ),
                (
                    [
                        self._metric(item, "avg_connection_count")
                        for item in self.history
                    ],
                    CYAN,
                    "CONN",
                ),
            ),
            pygame.Rect(976, 174, 288, 204),
        )
        self._text("STAGNATION OBSERVATIONS", 976, 392, GOLD)
        warnings = (
            analytics.stagnation.warnings if analytics is not None else ()
        )
        if not warnings:
            self._text("NO ANALYTICS WARNINGS", 976, 408, GREEN)
            return
        y = 408
        for warning in warnings[:6]:
            for chunk in self._wrap_text(warning, 41):
                self._text(chunk, 976, y, GOLD, scale=1)
                y += 13

    def _draw_experiments_view(self) -> None:
        record = self.experiment_record
        if not record:
            self._text("NO EXPERIMENT METADATA", 976, 40, CYAN)
            self._text("LEGACY TRAINING SESSION", 976, 56, CREAM)
            return
        fingerprint = record.get("neat_config_fingerprint") or "-"
        training_config = record.get("training_config") or {}
        rows = (
            ("ID", record.get("id")),
            ("NAME", record.get("name")),
            ("STATUS", record.get("status")),
            ("GENERATIONS", record.get("generations_executed")),
            ("BEST FITNESS", self._format_float(record.get("best_fitness"))),
            ("BEST PROGRESS", self._format_progress(record.get("best_progress"))),
            ("TRAINING SEED", record.get("seed")),
            ("ENV SEED", record.get("env_seed")),
            ("MAX STEPS", record.get("max_steps")),
            ("POPULATION", training_config.get("population_size")),
            ("CONFIG", str(fingerprint)[:24]),
            ("CHECKPOINT", record.get("latest_checkpoint")),
            ("DIRECTORY", record.get("checkpoint_dir")),
        )
        y = 40
        for label, value in rows:
            rendered = "-" if value is None else str(value)
            for line in self._wrap_text(f"{label}: {rendered}", 43):
                color = GOLD if label in ("ID", "STATUS") else CREAM
                self._text(line, 976, y, color, scale=1)
                y += 14
            if y > 500:
                break

    @staticmethod
    def _value(value, digits: int = 4) -> str:
        if value is None:
            return "-"
        if isinstance(value, bool):
            return "YES" if value else "NO"
        if isinstance(value, int):
            return str(value)
        if isinstance(value, float):
            return f"{value:.{digits}f}"
        return str(value)

    def _behavior_cache_or_placeholder(self) -> dict | None:
        if self.loaded_behavior is None:
            self._ensure_loaded_episode()
        if self.behavior_cache is None:
            return None
        return self.behavior_cache

    def _draw_behavior_header(self, cache: dict | None) -> int:
        if cache is None:
            self._text("NO BEHAVIOR EPISODE AVAILABLE", 976, 40, CYAN)
            if self.behavior_error:
                for line in self._wrap_text(self.behavior_error, 42)[:3]:
                    self._text(line, 976, 56, RED, scale=1)
                    break
            return 70
        label = str(cache["label"])
        self._text(f"EPISODE: {label[:31]}", 976, 40, CREAM, scale=1)
        behavior = self.loaded_behavior
        self._text(
            f"STEPS: {behavior.timesteps} | SEED: {self._empty_dash(behavior.seed)} | "
            f"DONE: {self._value(behavior.completed)}",
            976,
            54,
            CYAN,
            scale=1,
        )
        return 70

    def _draw_timeline_events(
        self,
        events,
        rect: pygame.Rect,
        *,
        color_for,
        row_for=None,
    ) -> None:
        renderer = self.window.renderer
        pygame.draw.rect(renderer.screen, (14, 11, 26), rect)
        pygame.draw.rect(renderer.screen, (84, 62, 48), rect, 1)
        events = tuple(events)
        if not events:
            renderer._text(
                "NO EVENTS RECORDED",
                rect.centerx,
                rect.centery - 3,
                (150, 140, 180),
                scale=1,
                center=True,
                shadow=None,
            )
            return
        total = max(1, int(self.loaded_behavior.timesteps))
        left = rect.x + 6
        right = rect.right - 6
        top = rect.y + 5
        bottom = rect.bottom - 5
        for event in events:
            fraction = min(1.0, max(0.0, float(event.step) / float(total)))
            x = round(left + (right - left) * fraction)
            row_fraction = 0.5 if row_for is None else float(row_for(event))
            y = round(top + (bottom - top) * min(1.0, max(0.0, row_fraction)))
            color = color_for(event)
            pygame.draw.line(renderer.screen, color, (x, top), (x, bottom), 1)
            pygame.draw.circle(renderer.screen, color, (x, y), 2)

    def _draw_plot_points(
        self,
        points,
        rect: pygame.Rect,
        *,
        color=GOLD,
        empty_label="NO RECORDED DATA",
    ) -> None:
        renderer = self.window.renderer
        pygame.draw.rect(renderer.screen, (14, 11, 26), rect)
        pygame.draw.rect(renderer.screen, (84, 62, 48), rect, 1)
        points = tuple(points)
        if not points:
            renderer._text(
                empty_label,
                rect.centerx,
                rect.centery - 3,
                (150, 140, 180),
                scale=1,
                center=True,
                shadow=None,
            )
            return
        xs = [float(point[0]) for point in points]
        ys = [float(point[1]) for point in points]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        if max_x == min_x:
            max_x = min_x + 1.0
        if max_y == min_y:
            max_y = min_y + 1.0
        left, right = rect.x + 8, rect.right - 8
        top, bottom = rect.y + 8, rect.bottom - 8
        for fraction in (0.5, 1.0):
            y = round(bottom - (bottom - top) * fraction)
            pygame.draw.line(
                renderer.screen,
                (38, 30, 56),
                (left, y),
                (right, y),
            )
        screen_points = []
        for x_value, y_value in zip(xs, ys):
            x = round(left + (right - left) * (x_value - min_x) / (max_x - min_x))
            y = round(
                bottom
                - (bottom - top) * (y_value - min_y) / (max_y - min_y)
            )
            screen_points.append((x, y))
        if len(screen_points) > 1:
            pygame.draw.lines(renderer.screen, color, False, screen_points, 2)
        else:
            pygame.draw.circle(renderer.screen, color, screen_points[0], 3)

    def _draw_bar_values(
        self,
        values,
        rect: pygame.Rect,
        *,
        color=CYAN,
        empty_label="NO RECORDED DATA",
    ) -> None:
        renderer = self.window.renderer
        pygame.draw.rect(renderer.screen, (14, 11, 26), rect)
        pygame.draw.rect(renderer.screen, (84, 62, 48), rect, 1)
        values = [float(value) for value in values]
        if not values:
            renderer._text(
                empty_label,
                rect.centerx,
                rect.centery - 3,
                (150, 140, 180),
                scale=1,
                center=True,
                shadow=None,
            )
            return
        low = min(0.0, min(values))
        high = max(0.0, max(values))
        if high == low:
            high = low + 1.0
        left, right = rect.x + 8, rect.right - 8
        top, bottom = rect.y + 8, rect.bottom - 8
        baseline_y = round(bottom - (bottom - top) * (0.0 - low) / (high - low))
        pygame.draw.line(
            renderer.screen,
            (84, 62, 48),
            (left, baseline_y),
            (right, baseline_y),
        )
        width = max(1, int((right - left) / max(1, len(values))))
        for index, value in enumerate(values):
            x = round(left + (right - left) * index / max(1, len(values)))
            y = round(bottom - (bottom - top) * (value - low) / (high - low))
            pygame.draw.rect(
                renderer.screen,
                color,
                (x, min(y, baseline_y), max(1, width - 1), abs(baseline_y - y) + 1),
            )

    def _draw_movement_view(self) -> None:
        cache = self._behavior_cache_or_placeholder()
        y = self._draw_behavior_header(cache)
        if cache is None:
            return
        movement = self.loaded_behavior.movement
        rows = (
            ("TOTAL H DISPLACEMENT", movement.total_horizontal_displacement),
            ("TOTAL HORIZONTAL DISTANCE", movement.total_distance_traveled),
            ("AVG H VELOCITY", movement.average_horizontal_velocity),
            ("MAX H VELOCITY", movement.maximum_horizontal_velocity),
            ("MOVING STEPS", movement.time_moving),
            ("IDLE STEPS", movement.time_idle),
            ("BACKWARD STEPS", movement.time_moving_backward),
            ("MOVEMENT EFFICIENCY", movement.movement_efficiency),
        )
        for label, value in rows:
            self._text(f"{label}: {self._value(value)}", 976, y, CREAM, scale=1)
            y += 15
        self._text("HORIZONTAL POSITION BY STEP", 976, y, GOLD, scale=1)
        self._draw_plot_points(
            cache["position_series"],
            pygame.Rect(976, y + 12, 288, 58),
            color=GOLD,
        )
        y += 78
        self._text("HORIZONTAL VELOCITY BY STEP", 976, y, GOLD, scale=1)
        self._draw_plot_points(
            cache["velocity_series"],
            pygame.Rect(976, y + 12, 288, 58),
            color=CYAN,
        )
        y += 78
        self._text("DIRECTION TIMELINE", 976, y, GOLD, scale=1)
        direction_colors = {"right": GREEN, "left": RED, "idle": CYAN}
        self._draw_timeline_events(
            cache["movement_timeline"],
            pygame.Rect(976, y + 12, 288, 26),
            color_for=lambda event: direction_colors.get(event.direction, CREAM),
        )
        y += 44
        self._text(
            f"MOVING {movement.time_moving} | IDLE {movement.time_idle} | "
            f"BACKWARD {movement.time_moving_backward}",
            976,
            y,
            CREAM,
            scale=1,
        )
        self._draw_bar_values(
            [movement.time_moving, movement.time_idle, movement.time_moving_backward],
            pygame.Rect(976, y + 14, 288, 18),
            empty_label="NO MOVEMENT SAMPLES",
        )

    def _draw_jumps_view(self) -> None:
        cache = self._behavior_cache_or_placeholder()
        y = self._draw_behavior_header(cache)
        if cache is None:
            return
        jumps = self.loaded_behavior.jumps
        rows = (
            ("TOTAL JUMPS", jumps.jumps),
            ("LANDED JUMPS", jumps.landed_jumps),
            ("UNLANDED JUMPS", jumps.unlanded_jumps),
            ("AVG LANDED DURATION", jumps.average_jump_duration),
            ("MAX DURATION", jumps.maximum_jump_duration),
            ("AVG LANDED X DISPLACEMENT", jumps.average_horizontal_displacement_per_jump),
            ("JUMP FREQUENCY", jumps.jump_frequency),
            ("JUMP RELEASES", jumps.jump_releases),
        )
        for label, value in rows:
            self._text(f"{label}: {self._value(value)}", 976, y, CREAM, scale=1)
            y += 14
        self._text("JUMP EVENT TIMELINE", 976, y, GOLD, scale=1)
        self._draw_timeline_events(
            cache["jump_timeline"],
            pygame.Rect(976, y + 12, 288, 28),
            color_for=lambda event: GOLD if event.kind == "jump_landing" else CYAN,
        )
        y += 48
        self._text("LANDED JUMP DURATION DISTRIBUTION", 976, y, GOLD, scale=1)
        self._draw_bar_values(
            [point[1] for point in cache["jump_durations"]],
            pygame.Rect(976, y + 12, 288, 78),
            color=GREEN,
            empty_label="NO LANDED JUMP DURATIONS",
        )
        y += 98
        self._text("LANDED JUMP DISPLACEMENT DISTRIBUTION", 976, y, GOLD, scale=1)
        self._draw_bar_values(
            [point[1] for point in cache["jump_displacements"]],
            pygame.Rect(976, y + 12, 288, 78),
            color=CYAN,
            empty_label="NO LANDED JUMP DISPLACEMENTS",
        )
        self._text(
            f"OUTCOMES: LANDED {jumps.landed_jumps} | UNLANDED {jumps.unlanded_jumps} "
            f"| DEATH {jumps.jumps_ending_in_death}",
            976,
            504,
            CREAM,
            scale=1,
        )

    def _draw_obstacles_view(self) -> None:
        cache = self._behavior_cache_or_placeholder()
        y = self._draw_behavior_header(cache)
        if cache is None:
            return
        metrics = self.loaded_behavior.obstacles
        rows = (
            ("ENCOUNTERS", metrics.encounters),
            ("PASSED", metrics.passed),
            ("COLLISIONS", metrics.collisions),
            ("UNRESOLVED", metrics.unresolved),
            ("PASS RATE", metrics.pass_rate),
            ("COLLISION RATE", metrics.collision_rate),
            ("MIN DISTANCE", metrics.minimum_encounter_distance),
            ("AVG DISTANCE", metrics.average_encounter_distance),
            ("MAX DISTANCE", metrics.maximum_encounter_distance),
        )
        for label, value in rows:
            self._text(f"{label}: {self._value(value)}", 976, y, CREAM, scale=1)
            y += 15
        self._text("OBSTACLE ENCOUNTER TIMELINE", 976, y, GOLD, scale=1)
        outcome_colors = {"passed": GREEN, "collided": RED, "unresolved": CYAN}
        self._draw_timeline_events(
            cache["obstacle_timeline"],
            pygame.Rect(976, y + 12, 288, 30),
            color_for=lambda event: outcome_colors.get(event.outcome, CREAM),
        )
        y += 52
        self._text(
            f"PASSED {metrics.passed} | COLLIDED {metrics.collisions} | "
            f"UNRESOLVED {metrics.unresolved}",
            976,
            y,
            CREAM,
            scale=1,
        )
        y += 16
        self._text("ENCOUNTER DISTANCE DISTRIBUTION", 976, y, GOLD, scale=1)
        self._draw_bar_values(
            [point[1] for point in cache["obstacle_distances"]],
            pygame.Rect(976, y + 12, 288, 120),
            color=GOLD,
            empty_label="NO OBSTACLE ENCOUNTERS",
        )
        self._text(
            "UNAVAILABLE RATES SHOW AS '-', NOT ZERO",
            976,
            498,
            CYAN,
            scale=1,
        )

    def _draw_enemies_view(self) -> None:
        cache = self._behavior_cache_or_placeholder()
        y = self._draw_behavior_header(cache)
        if cache is None:
            return
        metrics = self.loaded_behavior.enemies
        rows = (
            ("ENCOUNTERS", metrics.encounters),
            ("CONFIRMED COLLISIONS", metrics.confirmed_collisions),
            ("STOMPS", metrics.stomps),
            ("DAMAGE COLLISIONS", metrics.damage_collisions),
            ("NO-COLLISION ENCOUNTERS", metrics.no_collision_encounters),
            ("OTHER INTERACTIONS", metrics.other_interactions),
            ("UNRESOLVED", metrics.unresolved),
            ("MIN DISTANCE", metrics.minimum_encounter_distance),
            ("AVG DISTANCE", metrics.average_encounter_distance),
            ("CONFIRMED AVOIDANCES", metrics.confirmed_avoidances),
        )
        for label, value in rows:
            display = "UNAVAILABLE" if value is None else self._value(value)
            self._text(f"{label}: {display}", 976, y, CREAM, scale=1)
            y += 14
        self._text("NO-COLLISION IS NOT INTENTIONAL AVOIDANCE", 976, y, CYAN, scale=1)
        y += 14
        self._text("ENEMY ENCOUNTER TIMELINE", 976, y, GOLD, scale=1)
        outcome_colors = {
            "stomp": GREEN,
            "damage": RED,
            "no_collision": CYAN,
            "other_interaction": CREAM,
            "unresolved": (150, 140, 180),
        }
        self._draw_timeline_events(
            cache["enemy_timeline"],
            pygame.Rect(976, y + 12, 288, 30),
            color_for=lambda event: outcome_colors.get(event.outcome, CREAM),
        )
        y += 52
        self._text("ENEMY ENCOUNTER DISTANCE DISTRIBUTION", 976, y, GOLD, scale=1)
        self._draw_bar_values(
            [point[1] for point in cache["enemy_distances"]],
            pygame.Rect(976, y + 12, 288, 110),
            color=CYAN,
            empty_label="NO ENEMY ENCOUNTERS",
        )

    def _draw_behavior_view(self) -> None:
        cache = self._behavior_cache_or_placeholder()
        y = self._draw_behavior_header(cache)
        if cache is None:
            return
        patterns = cache["patterns"]
        counts = Counter(pattern.identifier for pattern in patterns)
        self._text(
            f"DETECTED PATTERNS: {len(patterns)} | OBSERVED KINDS: {len(counts)}",
            976,
            y,
            GOLD,
            scale=1,
        )
        y += 16
        for identifier in PATTERN_IDS:
            count = counts.get(identifier, 0)
            if count == 0:
                self._text(f"{identifier}: NOT DETECTED", 976, y, CREAM, scale=1)
                y += 15
                continue
            occurrences = [
                pattern
                for pattern in patterns
                if pattern.identifier == identifier
            ]
            first = occurrences[0]
            self._text(
                f"{identifier}: DETECTED x{count} | STEPS "
                f"{self._empty_dash(first.start_step)}-{self._empty_dash(first.end_step)}",
                976,
                y,
                GREEN,
                scale=1,
            )
            y += 14
            explanation_lines = self._wrap_text(first.explanation, 42)
            for line in explanation_lines[:2]:
                self._text(f"  {line}", 976, y, CREAM, scale=1)
                y += 12
            metrics_text = ", ".join(
                f"{key}={self._value(value, 2)}"
                for key, value in sorted(first.metrics.items())
            )
            if metrics_text:
                for line in self._wrap_text(f"  METRICS: {metrics_text}", 42)[:2]:
                    self._text(line, 976, y, CYAN, scale=1)
                    y += 12
            if count > 1:
                self._text(
                    f"  +{count - 1} MORE OCCURRENCE(S); SEE TIMELINE/ARTIFACT",
                    976,
                    y,
                    CYAN,
                    scale=1,
                )
                y += 14
            if y > 498:
                self._text("MORE PATTERNS BELOW", 976, 504, GOLD, scale=1)
                break

    def _draw_comparison_view(self) -> None:
        self._text("EPISODE COMPARISON", 976, 40, GOLD, scale=1)
        comparison = self.comparison
        if comparison is None and self.comparison_entries:
            comparison = compare_episode_behaviors(self.comparison_entries)
        if comparison is None:
            self._text("NO EPISODES SELECTED FOR COMPARISON", 976, 58, CYAN, scale=1)
            self._text("SELECT EPISODE, THEN PRESS A TO ADD", 976, 74, CREAM, scale=1)
            self._text("COMPARE MULTIPLE EPISODES/GENOMES", 976, 88, CREAM, scale=1)
            return
        episodes = comparison["episodes"][:3]
        if len(comparison["episodes"]) > 3:
            self._text(
                f"SHOWING 3 OF {len(comparison['episodes'])} EPISODES",
                976,
                54,
                CYAN,
                scale=1,
            )
        columns = [f"EP{index + 1}" for index in range(len(episodes))]
        label_x = 976
        value_x = 1118
        col_width = (
            int((1264 - value_x) / len(episodes))
            if len(episodes) > 1
            else 140
        )
        value_chars = max(5, col_width // 5)
        for index, episode in enumerate(episodes):
            x = value_x + index * col_width
            name = str(episode.get("label") or "episode")[:10]
            self._text(f"{columns[index]}:{name}", x, 40, CYAN, scale=1)
        y = 56
        for field in comparison["fields"]:
            label = str(field["label"])[:26]
            self._text(label, label_x, y, GOLD, scale=1)
            for index, episode in enumerate(episodes):
                value = self._comparison_cell(episode.get(field["key"]))
                x = value_x + index * col_width
                self._text(value[:value_chars], x, y, CREAM, scale=1)
            y += 12
            if y > 436:
                break
        warnings = comparison.get("warnings") or []
        if warnings:
            self._text(f"WARNINGS: {len(warnings)} ISSUE(S)", 976, 456, GOLD, scale=1)
            y = 468
            visible = list(warnings[:5])
            for warning in visible:
                self._text(str(warning)[:47], 976, y, RED, scale=1)
                y += 10
            if len(warnings) > len(visible):
                self._text(
                    f"+{len(warnings) - len(visible)} MORE WARNINGS (COMPARISON DATA)",
                    976,
                    508,
                    RED,
                    scale=1,
                )
        else:
            self._text("NO COMPATIBILITY WARNINGS", 976, 468, GREEN, scale=1)

    def _comparison_cell(self, value) -> str:
        if value is None:
            return "-"
        if isinstance(value, bool):
            return "YES" if value else "NO"
        if isinstance(value, float):
            return f"{value:.3f}"
        if isinstance(value, dict):
            return ",".join(f"{key}:{item}" for key, item in value.items()) or "-"
        if isinstance(value, (tuple, list)):
            return ",".join(str(item) for item in value) or "-"
        return str(value)

    def _draw_replay_panel(self) -> None:
        self._text("EPISODE REPLAY", 976, 16, GOLD, scale=2)
        replay = self.replay
        if replay is None:
            self._text("NO REPLAY LOADED", 976, 44, CYAN, scale=1)
            if self.replay_error:
                for line in self._wrap_text(self.replay_error, 42)[:3]:
                    self._text(line, 976, 60, RED, scale=1)
                    break
            self._text("PRESS R TO RETURN", 976, 500, CREAM, scale=1)
            return
        if self.loaded_episode is not None:
            label = (
                f"{self.loaded_episode.experiment_dir.name}:"
                f"g{self.loaded_episode.generation}:k{self.loaded_episode.genome_key}"
            )
        else:
            label = "selected episode"
        self._text(f"EPISODE: {label[:31]}", 976, 40, CREAM, scale=1)
        status = "PLAYING" if replay.playing else "PAUSED"
        snap = replay.snapshot()
        self._text(
            f"STEP: {snap['step']}/{snap['total_steps']} | "
            f"PROGRESS: {self._format_progress(snap['progress'])} | "
            f"{status} | SPEED: {replay.speed:g}x",
            976,
            54,
            CYAN,
            scale=1,
        )
        position = snap["position"]
        if position is None:
            self._text(
                f"POSITION: UNAVAILABLE AT STEP {snap['step']}",
                976,
                68,
                RED,
                scale=1,
            )
        else:
            self._text(
                f"X: {position['x']:.2f} Y: {position['y']:.2f} | "
                f"DIR: {self._empty_dash(position['direction'])} | "
                f"GROUND: {self._empty_dash(position['grounded'])}",
                976,
                68,
                CREAM,
                scale=1,
            )
        self._draw_replay_timeline(pygame.Rect(976, 92, 288, 32))
        event = self._selected_replay_event(replay)
        if event is None:
            self._text("EVENT: SELECT WITH UP/DOWN", 976, 136, GOLD, scale=1)
        else:
            self._text(
                f"EVENT: {self._event_label(event)} | STEP {event.step} | "
                f"X {event.x:.2f} Y {event.y:.2f}",
                976,
                136,
                GOLD,
                scale=1,
            )
            metadata = self._event_metadata_text(event)
            if metadata:
                meta_y = 150
                for line in self._wrap_text(f"META: {metadata}", 42)[:2]:
                    self._text(line, 976, meta_y, CREAM, scale=1)
                    meta_y += 11
        self._text(
            "RECORDED POSITION SCHEMATIC", 976, 176, GOLD, scale=1
        )
        self._draw_replay_trajectory(pygame.Rect(976, 190, 288, 170))
        self._text(
            "SCHEMATIC ONLY: NO WORLD GEOMETRY OR ACTIONS",
            976,
            366,
            CYAN,
            scale=1,
        )
        self._text(
            f"RECORDED SAMPLES: {len(replay.samples)} | "
            f"EVENT MARKERS: {len(replay.markers)}",
            976,
            380,
            CREAM,
            scale=1,
        )
        self._text(
            "SPACE PLAY/PAUSE | LEFT/RIGHT STEP",
            976,
            410,
            CREAM,
            scale=1,
        )
        self._text(
            "UP/DOWN SELECT EVENT | HOME RESTART",
            976,
            426,
            CREAM,
            scale=1,
        )
        self._text(
            "+/- SPEED | R BACK TO ANALYTICS",
            976,
            442,
            CREAM,
            scale=1,
        )
        self._text(
            "POSITION SHOWN ONLY WHEN RECORDED FOR STEP",
            976,
            466,
            GREEN,
            scale=1,
        )
        self._text(
            "REPLAY | R: BACK | SPACE: PLAY/PAUSE",
            976,
            518,
            CREAM,
            scale=1,
        )

    def _draw_replay_timeline(self, rect: pygame.Rect) -> None:
        renderer = self.window.renderer
        pygame.draw.rect(renderer.screen, (14, 11, 26), rect)
        pygame.draw.rect(renderer.screen, (84, 62, 48), rect, 1)
        replay = self.replay
        if replay is None:
            return
        total = max(1, replay.total_steps)
        left, right = rect.x + 6, rect.right - 6
        center_y = rect.centery
        pygame.draw.line(
            renderer.screen,
            (84, 62, 48),
            (left, center_y),
            (right, center_y),
            1,
        )
        markers = (self.replay_cache or {}).get("markers") or ()
        for marker in markers:
            fraction = min(1.0, max(0.0, marker.step / float(total)))
            x = round(left + (right - left) * fraction)
            selected = (
                self.replay_marker_index == marker.index
                or marker.step == replay.current_step
            )
            color = GOLD if selected else (
                GREEN if marker.kind == "jump_landing" else CYAN
            )
            pygame.draw.circle(
                renderer.screen, color, (x, center_y), 4 if selected else 2
            )
        fraction = min(1.0, max(0.0, replay.current_step / float(total)))
        x = round(left + (right - left) * fraction)
        pygame.draw.line(
            renderer.screen, RED, (x, rect.y + 3), (x, rect.bottom - 3), 2
        )

    def _draw_replay_trajectory(self, rect: pygame.Rect) -> None:
        renderer = self.window.renderer
        pygame.draw.rect(renderer.screen, (14, 11, 26), rect)
        pygame.draw.rect(renderer.screen, (84, 62, 48), rect, 1)
        replay = self.replay
        if replay is None:
            return
        points = (self.replay_cache or {}).get("path") or ()
        if not points:
            renderer._text(
                "NO RECORDED MOVEMENT SAMPLES",
                rect.centerx,
                rect.centery - 3,
                (150, 140, 180),
                scale=1,
                center=True,
                shadow=None,
            )
            return
        xs = [point[0] for point in points]
        ys = [point[1] for point in points]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        if max_x == min_x:
            max_x = min_x + 1.0
        if max_y == min_y:
            max_y = min_y + 1.0
        left, right = rect.x + 10, rect.right - 10
        top, bottom = rect.y + 10, rect.bottom - 10

        def map_point(x_value, y_value):
            x = round(left + (right - left) * (x_value - min_x) / (max_x - min_x))
            y = round(bottom - (bottom - top) * (y_value - min_y) / (max_y - min_y))
            return (x, y)

        mapped = [map_point(x, y) for x, y in points]
        if len(mapped) > 1:
            pygame.draw.lines(renderer.screen, GOLD, False, mapped, 2)
        pygame.draw.circle(renderer.screen, GREEN, mapped[0], 3)
        if len(mapped) > 1:
            pygame.draw.circle(renderer.screen, CYAN, mapped[-1], 3)
        for marker in replay.markers[:64]:
            if not hasattr(marker.event, "x") or not hasattr(marker.event, "y"):
                continue
            point = map_point(float(marker.event.x), float(marker.event.y))
            color = RED if marker.kind.startswith("episode_") else CYAN
            pygame.draw.circle(renderer.screen, color, point, 2)
        current = replay.current_position()
        if current is not None:
            point = map_point(current["x"], current["y"])
            pygame.draw.circle(renderer.screen, RED, point, 4)
        if not replay.samples:
            renderer._text(
                "START ONLY; NO STEP SAMPLES",
                rect.centerx,
                rect.bottom - 14,
                (150, 140, 180),
                scale=1,
                center=True,
                shadow=None,
            )

    def _selected_replay_event(self, replay: EpisodeReplay):
        if replay is None:
            return None
        selected_index = self.replay_marker_index
        if selected_index is None:
            selected_index = replay.selected_event_index
        if selected_index is not None:
            if 0 <= selected_index < len(replay.markers):
                return replay.markers[selected_index].event
        step_events = replay.events_by_step.get(replay.current_step, ())
        if step_events:
            return step_events[0]
        return None

    @staticmethod
    def _event_label(event) -> str:
        kind = event.kind
        if kind == "jump_start":
            return "JUMP START"
        if kind == "jump_release":
            return "JUMP RELEASE"
        if kind == "jump_landing":
            return "JUMP LANDING"
        if kind == "obstacle_encounter":
            return f"OBSTACLE {str(event.outcome).upper()}"
        if kind == "enemy_encounter":
            return f"ENEMY {str(event.outcome).upper()}"
        if kind == "episode_death":
            return "DEATH"
        if kind == "episode_completion":
            return "STAGE COMPLETION"
        if kind == "episode_termination":
            return f"TERMINATION {event.reason or ''}".strip()
        return str(kind).upper()

    @staticmethod
    def _event_metadata_text(event) -> str:
        data = event_to_dict(event)
        excluded = {"kind", "step", "x", "y"}
        parts = []
        for key, value in data.items():
            if key in excluded or value is None:
                continue
            if isinstance(value, float):
                rendered = f"{value:.3f}"
            else:
                rendered = str(value)
            parts.append(f"{key}={rendered}")
        return ", ".join(parts)

    def _completion_rate(self) -> float | None:
        analytics = self._latest_analytics()
        if analytics is not None and analytics.episodes.completion_rate is not None:
            return analytics.episodes.completion_rate
        if self.generation_stats is not None and self.generation_stats.evaluated:
            return self.generation_stats.completed / self.generation_stats.evaluated
        return None

    def _latest_analytics(self):
        if self.analytics_history:
            return self.analytics_history[-1]
        if self.generation_stats is not None:
            return getattr(self.generation_stats, "analytics", None)
        return None

    @staticmethod
    def _metric(stats, name: str):
        analytic_name = {
            "avg_node_count": "average_node_count",
            "avg_connection_count": "average_connection_count",
        }.get(name, name)
        value = getattr(stats, name, None)
        if value is not None:
            return float(value)
        analytics = getattr(stats, "analytics", None)
        if analytics is None:
            return None
        return getattr(analytics.complexity, analytic_name, None)

    @staticmethod
    def _empty_dash(value) -> str:
        return "-" if value is None else str(value)

    @staticmethod
    def _wrap_text(text: str, width: int) -> list[str]:
        words = str(text).split()
        lines = []
        current = ""
        for word in words:
            candidate = word if not current else f"{current} {word}"
            if len(candidate) <= width:
                current = candidate
            else:
                if current:
                    lines.append(current)
                current = word[:width]
        if current:
            lines.append(current)
        return lines or [""]

    def _draw_series_graph(self, series, rect, *, max_value=None) -> None:
        renderer = self.window.renderer
        pygame.draw.rect(renderer.screen, (14, 11, 26), rect)
        pygame.draw.rect(renderer.screen, (84, 62, 48), rect, 1)
        if not self.history:
            renderer._text(
                "NO HISTORY YET",
                rect.centerx,
                rect.centery - 3,
                (150, 140, 180),
                scale=1,
                center=True,
                shadow=None,
            )
            return
        clean_series = []
        for values, color, label in series:
            cleaned = [0.0 if value is None else float(value) for value in values]
            clean_series.append((cleaned, color, label))
        if max_value is None:
            all_values = [value for values, _, _ in clean_series for value in values]
            max_value = max([1.0, *all_values])
        min_value = min(
            [0.0, *(value for values, _, _ in clean_series for value in values)]
        )
        span = max_value - min_value if max_value != min_value else 1.0
        left = rect.x + 8
        right = rect.right - 8
        top = rect.y + 8
        bottom = rect.bottom - 8
        for fraction in (0.25, 0.5, 0.75):
            y = round(bottom - (bottom - top) * fraction)
            pygame.draw.line(
                renderer.screen,
                (38, 30, 56),
                (left, y),
                (right, y),
            )
        count = max(len(values) for values, _, _ in clean_series)
        for values, color, _ in clean_series:
            points = []
            for index, value in enumerate(values):
                if len(values) == 1:
                    x = round((left + right) / 2)
                else:
                    x = round(left + (right - left) * index / (len(values) - 1))
                fraction = (value - min_value) / span
                y = round(bottom - min(1.0, max(0.0, fraction)) * (bottom - top))
                points.append((x, y))
            if len(points) > 1:
                pygame.draw.lines(renderer.screen, color, False, points, 2)
            for point in points:
                pygame.draw.circle(renderer.screen, color, point, 2)
        legend_y = rect.bottom + 4
        if legend_y + 10 <= 516:
            for index, (_, color, label) in enumerate(clean_series):
                x = rect.x + index * 88
                pygame.draw.rect(renderer.screen, color, (x, legend_y + 1, 6, 6))
                renderer._text(
                    label, x + 10, legend_y, color, scale=1, shadow=None
                )

    def _draw_history_graph(self) -> None:
        self._draw_series_graph(
            (
                ([item.best_fitness for item in self.history], GOLD, "BEST"),
                ([item.mean_fitness for item in self.history], CYAN, "MEAN"),
                ([item.best_progress * 100.0 for item in self.history], GREEN, "PROG"),
            ),
            pygame.Rect(976, 322, 288, 174),
        )

    @staticmethod
    def _format_float(value: float | None) -> str:
        return "-" if value is None else f"{value:.4f}"

    @staticmethod
    def _format_progress(value: float | None) -> str:
        return "-" if value is None else f"{value * 100.0:.2f}%"

    def _text(self, text: str, x: int, y: int, color, scale: int = 1) -> None:
        self.window.renderer._text(text, x, y, color, scale=scale)

    def run_replay_loop(self, *, max_frames: int | None = None) -> int | None:
        if not self.replay_active or self.replay is None:
            raise ValueError("no active replay to run")
        if max_frames is not None and (
            isinstance(max_frames, bool)
            or not isinstance(max_frames, int)
            or max_frames < 0
        ):
            raise ValueError("max_frames must be a non-negative int or None")
        frames = 0
        self.replay.play()
        self._last_replay_tick = None
        try:
            while not self.window.closed and self.replay_active:
                if max_frames is not None and frames >= max_frames:
                    break
                self.window.process_events()
                if not self.replay_active or self.replay is None:
                    break
                self._advance_replay_presentation()
                self._draw_side_panel()
                self.window.present()
                self.window.clock.tick(self.window.fps)
                frames += 1
        finally:
            if self.replay is not None:
                self.replay.pause()
        return None if self.replay is None else self.replay.current_step

    def close(self) -> None:
        self.window.close()

    def __enter__(self) -> "TrainingViewer":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
