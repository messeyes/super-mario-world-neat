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
from ai.visualizer.typography import (
    DASHBOARD_PANEL_WIDTH,
    DEFAULT_TYPOGRAPHY as TYPE,
)
from ai.visualizer.window import VisualWindow
from game.config import GameConfig
from visualization.renderer import GOLD, CREAM, CYAN, GREEN, RED


PANEL_RECT = pygame.Rect(964, 8, DASHBOARD_PANEL_WIDTH - 8, 524)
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
            else VisualWindow(
                config,
                fps=fps,
                title="Super Mario World NEAT - Training",
                panel_width=DASHBOARD_PANEL_WIDTH,
            )
        )
        panel_width = getattr(self.window, "panel_width", 320)
        panel_x = getattr(self.window, "panel_x", config.window.width)
        window_height = getattr(self.window, "height", config.window.height)
        self.panel_rect = pygame.Rect(
            panel_x + 4,
            8,
            panel_width - 8,
            window_height - 16,
        )
        self.content_x = self.panel_rect.x + 12
        self.content_right = self.panel_rect.right - 12
        self.content_width = self.content_right - self.content_x
        self.footer_y = self.panel_rect.bottom - 24
        self.content_bottom = self.footer_y - 8
        self._metric_value_color = None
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
            scale=2,
            center=True,
        )

    def _draw_paused_panel(self) -> None:
        self._draw_side_panel()

    def _draw_side_panel(self) -> None:
        renderer = self.window.renderer
        renderer._panel(self.panel_rect)
        if self.replay_active:
            self._draw_replay_panel()
            return
        self._text(
            "VISUAL TRAINING",
            self.content_x,
            self.panel_rect.y + 4,
            GOLD,
            scale=TYPE.title_scale,
        )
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
            footer = (
                f"VIEW {self.view_index + 1}/{len(VIEWS)}: "
                f"{self.view.upper()} | TAB/ARROWS"
            )
        else:
            footer = (
                f"VIEW {self.view_index + 1}/{len(DASHBOARD_VIEWS)}: "
                f"{self.view.upper()} | PGUP/PGDN | 1-9,0,C"
            )
        self._text(
            self._fit_text(footer, self.content_width),
            self.content_x,
            self.footer_y,
            CREAM,
            scale=TYPE.footer_scale,
        )

    def _metric_row(
        self,
        label: str,
        value,
        x: int,
        y: int,
        *,
        value_color=GOLD,
        label_color=CREAM,
        digits: int = 4,
        value_text: str | None = None,
    ) -> None:
        rendered = value_text if value_text is not None else self._value(value, digits)
        self._metric_text(
            f"{label}: {rendered}",
            x,
            y,
            label_color=label_color,
            value_color=value_color,
        )

    def _draw_overview_view(self) -> None:
        left_x = self.content_x
        right_x = self.content_x + self.content_width // 2 + 8
        column_width = (self.content_width - 16) // 2
        top = TYPE.content_y
        generation = "-" if self.generation is None else str(self.generation)
        total = "-" if not self.total_genomes else str(self.total_genomes)
        left_rows = (
            ("GENERATION", generation, CREAM),
            ("POPULATION", total, CREAM),
            ("EVALUATED", self.evaluated, CREAM),
            ("BEST FITNESS", self._format_float(self.best_fitness), GOLD),
            ("MEAN FITNESS", self._format_float(self.mean_fitness), CYAN),
            ("BEST PROGRESS", self._format_progress(self.best_progress), GREEN),
            ("COMPLETION", self._format_progress(self._completion_rate()), GREEN),
            ("SPECIES", self.species_count, CREAM),
        )
        y = top
        for label, value, color in left_rows:
            self._metric_text(
                self._fit_text(f"{label}: {value}", column_width),
                left_x,
                y,
                label_color=CREAM,
                value_color=color,
            )
            y += TYPE.row_height

        self._text("EPISODE", right_x, top, GOLD, scale=TYPE.heading_scale)
        genome = (
            "-" if self.current_genome_key is None else str(self.current_genome_key)
        )
        fitness = (
            "CALCULATING"
            if self.current_calculating
            else self._format_float(self.current_fitness)
        )
        steps_total = str(self.current_max_steps) if self.current_max_steps else "-"
        right_rows = (
            ("GENOME", genome, CREAM),
            ("FITNESS", fitness, GOLD),
            ("PROGRESS", self._format_progress(self.current_progress), GREEN),
            ("STEPS", f"{self.current_timesteps}/{steps_total}", CREAM),
            ("MARIO", self.current_player_state, GREEN),
            ("STATE", self.current_final_state, CYAN),
            ("DISTANCE", f"{self.current_distance:.2f}", CREAM),
            ("DIED", "YES" if self.current_died else "NO", RED if self.current_died else CREAM),
            (
                "COMPLETED",
                "YES" if self.current_completed else "NO",
                GREEN if self.current_completed else CREAM,
            ),
        )
        y = top + TYPE.row_height
        for label, value, color in right_rows:
            self._metric_text(
                self._fit_text(f"{label}: {value}", column_width),
                right_x,
                y,
                label_color=CREAM,
                value_color=color,
            )
            y += TYPE.row_height

        history_y = max(top + 8 * TYPE.row_height, top + TYPE.row_height + 9 * TYPE.row_height) + 12
        self._text("HISTORY", left_x, history_y, GOLD, scale=TYPE.heading_scale)
        graph_y = history_y + TYPE.row_height + 2
        graph_height = max(80, self.content_bottom - 20 - graph_y)
        self._draw_history_graph(
            pygame.Rect(
                left_x,
                graph_y,
                self.content_width,
                graph_height,
            )
        )

    def _draw_fitness_view(self) -> None:
        last = self.generation_stats
        previous = self.history[-2] if len(self.history) > 1 else None
        improvement = (
            last.best_fitness - previous.best_fitness
            if last is not None and previous is not None
            else None
        )
        rows = (
            (
                "GENERATION",
                "-" if self.generation is None else self.generation,
                CREAM,
            ),
            (
                "BEST",
                self._format_float(None if last is None else last.best_fitness),
                GOLD,
            ),
            (
                "MEAN",
                self._format_float(None if last is None else last.mean_fitness),
                CYAN,
            ),
            (
                "MIN",
                self._format_float(None if last is None else last.min_fitness),
                CREAM,
            ),
            (
                "STD DEV",
                self._format_float(getattr(last, "fitness_stddev", None)),
                CREAM,
            ),
            (
                "IMPROVEMENT",
                self._format_float(improvement),
                GREEN if improvement is not None and improvement > 0 else CREAM,
            ),
            (
                "COMPLETION RATE",
                self._format_progress(self._completion_rate()),
                GREEN,
            ),
        )
        y = TYPE.content_y
        for label, value, color in rows:
            self._metric_text(
                self._fit_text(f"{label}: {value}", self.content_width),
                self.content_x,
                y,
                label_color=CREAM,
                value_color=color,
            )
            y += TYPE.row_height
        heading_y = y + 2
        self._text(
            "FITNESS BY GENERATION",
            self.content_x,
            heading_y,
            GOLD,
            scale=TYPE.heading_scale,
        )
        graph_y = heading_y + TYPE.row_height + 2
        self._draw_series_graph(
            (
                ([item.best_fitness for item in self.history], GOLD, "BEST"),
                ([item.mean_fitness for item in self.history], CYAN, "MEAN"),
                ([item.min_fitness for item in self.history], RED, "MIN"),
            ),
            pygame.Rect(
                self.content_x,
                graph_y,
                self.content_width,
                max(80, self.content_bottom - 20 - graph_y),
            ),
        )

    def _draw_species_view(self) -> None:
        analytics = self._latest_analytics()
        species = analytics.species if analytics is not None else None
        rows = (
            ("SPECIES COUNT", self.species_count, GOLD),
            (
                "LARGEST",
                "-" if species is None or species.largest_size is None else species.largest_size,
                CREAM,
            ),
            (
                "SMALLEST",
                "-" if species is None or species.smallest_size is None else species.smallest_size,
                CREAM,
            ),
            (
                "AVERAGE SIZE",
                self._format_float(None if species is None else species.average_size),
                CYAN,
            ),
            (
                "APPEARING/DISAPPEARED",
                (
                    "-"
                    if species is None
                    else f"{species.new_species_count}/{species.disappeared_species_count}"
                ),
                GREEN,
            ),
        )
        y = TYPE.content_y
        for label, value, color in rows:
            self._metric_text(
                self._fit_text(f"{label}: {value}", self.content_width),
                self.content_x,
                y,
                label_color=CREAM,
                value_color=color,
            )
            y += TYPE.row_height
        heading_y = y + 2
        self._text(
            "SPECIES COUNT HISTORY",
            self.content_x,
            heading_y,
            GOLD,
            scale=TYPE.heading_scale,
        )
        graph_y = heading_y + TYPE.row_height + 2
        graph_height = max(64, min(154, self.content_bottom - 200 - graph_y))
        self._draw_series_graph(
            (
                (
                    [item.species_count for item in self.history],
                    GOLD,
                    "SPECIES",
                ),
            ),
            pygame.Rect(self.content_x, graph_y, self.content_width, graph_height),
        )
        latest_y = graph_y + graph_height + 26
        self._text(
            "LATEST SPECIES",
            self.content_x,
            latest_y,
            GOLD,
            scale=TYPE.heading_scale,
        )
        if species is None or not species.species:
            self._text(
                "NO SPECIES ANALYTICS YET",
                self.content_x,
                latest_y + TYPE.row_height,
                CYAN,
                scale=TYPE.label_scale,
            )
            return
        row_y = latest_y + TYPE.row_height
        max_rows = max(0, (self.content_bottom - row_y) // TYPE.row_height)
        for item in species.species[: min(8, max_rows)]:
            text = (
                f"ID {item.id}: SIZE {item.population_size} "
                f"BEST {self._format_float(item.best_fitness)} "
                f"AGE {self._empty_dash(item.age_generations)} "
                f"STAG {self._empty_dash(item.stagnation_generations)}"
            )
            self._metric_text(
                self._fit_text(text, self.content_width),
                self.content_x,
                row_y,
                label_color=CREAM,
                value_color=GOLD,
            )
            row_y += TYPE.row_height

    def _draw_diversity_view(self) -> None:
        analytics = self._latest_analytics()
        complexity = analytics.complexity if analytics is not None else None
        diversity = analytics.diversity if analytics is not None else None
        rows = (
            (
                "AVG NODES",
                self._format_float(
                    None if complexity is None else complexity.average_node_count
                ),
                GOLD,
            ),
            (
                "AVG CONNECTIONS",
                self._format_float(
                    None if complexity is None else complexity.average_connection_count
                ),
                CYAN,
            ),
            (
                "NODE RANGE",
                (
                    f"{self._empty_dash(None if complexity is None else complexity.minimum_node_count)}-"
                    f"{self._empty_dash(None if complexity is None else complexity.maximum_node_count)}"
                ),
                CREAM,
            ),
            (
                "CONNECTION RANGE",
                (
                    f"{self._empty_dash(None if complexity is None else complexity.minimum_connection_count)}-"
                    f"{self._empty_dash(None if complexity is None else complexity.maximum_connection_count)}"
                ),
                CREAM,
            ),
            (
                "DISTINCT STRUCTURES",
                self._empty_dash(
                    None if diversity is None else diversity.distinct_structure_count
                ),
                GREEN,
            ),
            (
                "STRUCTURE RATIO",
                self._format_float(
                    None if diversity is None else diversity.structure_diversity_ratio
                ),
                CYAN,
            ),
            (
                "SPECIES SIZE ENTROPY",
                self._format_float(
                    None if diversity is None else diversity.species_size_entropy
                ),
                CREAM,
            ),
        )
        y = TYPE.content_y
        for label, value, color in rows:
            self._metric_text(
                self._fit_text(f"{label}: {value}", self.content_width),
                self.content_x,
                y,
                label_color=CREAM,
                value_color=color,
            )
            y += TYPE.row_height
        heading_y = y + 2
        self._text(
            "COMPLEXITY HISTORY",
            self.content_x,
            heading_y,
            GOLD,
            scale=TYPE.heading_scale,
        )
        graph_y = heading_y + TYPE.row_height + 2
        graph_bottom = max(graph_y + 64, self.content_bottom - 158)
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
            pygame.Rect(
                self.content_x, graph_y, self.content_width, graph_bottom - graph_y
            ),
        )
        stagnation_y = graph_bottom + 28
        self._text(
            "STAGNATION OBSERVATIONS",
            self.content_x,
            stagnation_y,
            GOLD,
            scale=TYPE.heading_scale,
        )
        warnings = analytics.stagnation.warnings if analytics is not None else ()
        if not warnings:
            self._text(
                "NO ANALYTICS WARNINGS",
                self.content_x,
                stagnation_y + TYPE.row_height,
                GREEN,
                scale=TYPE.annotation_scale,
            )
            return
        warning_y = stagnation_y + TYPE.row_height
        for chunk in self._wrap_pixels(
            " ".join(warnings), self.content_width, TYPE.annotation_scale
        )[: max(1, (self.content_bottom - warning_y) // TYPE.text_step)]:
            self._text(
                chunk,
                self.content_x,
                warning_y,
                GOLD,
                scale=TYPE.annotation_scale,
            )
            warning_y += TYPE.text_step

    def _draw_experiments_view(self) -> None:
        record = self.experiment_record
        if not record:
            self._text(
                "NO EXPERIMENT METADATA",
                self.content_x,
                TYPE.content_y,
                CYAN,
                scale=TYPE.heading_scale,
            )
            self._text(
                "LEGACY TRAINING SESSION",
                self.content_x,
                TYPE.content_y + TYPE.row_height,
                CREAM,
                scale=TYPE.annotation_scale,
            )
            return
        fingerprint = record.get("neat_config_fingerprint") or "-"
        training_config = record.get("training_config") or {}
        rows = (
            ("ID", record.get("id"), GOLD),
            ("NAME", record.get("name"), CREAM),
            ("STATUS", record.get("status"), GREEN),
            ("GENERATIONS", record.get("generations_executed"), CREAM),
            ("BEST FITNESS", self._format_float(record.get("best_fitness")), GOLD),
            ("BEST PROGRESS", self._format_progress(record.get("best_progress")), GREEN),
            ("TRAINING SEED", record.get("seed"), CREAM),
            ("ENV SEED", record.get("env_seed"), CREAM),
            ("MAX STEPS", record.get("max_steps"), CREAM),
            ("POPULATION", training_config.get("population_size"), CREAM),
            ("CONFIG", str(fingerprint), CYAN),
            ("CHECKPOINT", record.get("latest_checkpoint"), CYAN),
            ("DIRECTORY", record.get("checkpoint_dir"), CREAM),
        )
        y = TYPE.content_y
        for label, value, color in rows:
            rendered = "-" if value is None else str(value)
            text = f"{label}: {rendered}"
            lines = self._wrap_pixels(
                text, self.content_width, TYPE.label_scale
            )
            for index, line in enumerate(lines):
                if y > self.content_bottom - TYPE.text_step:
                    return
                if index == 0 and ": " in line:
                    self._metric_text(
                        line,
                        self.content_x,
                        y,
                        label_color=GOLD if label in ("ID", "STATUS") else CREAM,
                        value_color=color,
                    )
                else:
                    self._text(
                        line,
                        self.content_x,
                        y,
                        color,
                        scale=TYPE.label_scale,
                    )
                y += TYPE.row_height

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

    def _clip_text(self, text: str, max_width: int, scale: int) -> str:
        text = str(text)
        if self._text_width(text, scale) <= max_width:
            return text
        suffix = ".."
        if self._text_width(suffix, scale) > max_width:
            return ""
        candidate = text
        while candidate and self._text_width(candidate + suffix, scale) > max_width:
            candidate = candidate[:-1]
        while candidate.endswith(" "):
            candidate = candidate[:-1]
        return candidate + suffix

    def _fit_text(self, text: str, max_width: int, scale: int | None = None) -> str:
        return self._clip_text(
            text,
            max_width,
            TYPE.label_scale if scale is None else scale,
        )

    def _text_width(self, text: str, scale: int) -> int:
        return self.window.renderer.fonts[scale].width(str(text))

    def _wrap_pixels(
        self,
        text: str,
        max_width: int | None = None,
        scale: int | None = None,
    ) -> list[str]:
        scale = TYPE.annotation_scale if scale is None else scale
        max_width = self.content_width if max_width is None else max_width
        words = str(text).split()
        if not words:
            return [""]
        lines = []
        current = ""
        for word in words:
            candidate = word if not current else f"{current} {word}"
            if self._text_width(candidate, scale) <= max_width:
                current = candidate
                continue
            if current:
                lines.append(current)
                current = ""
            while self._text_width(word, scale) > max_width:
                cut = len(word)
                while cut > 1 and self._text_width(word[:cut], scale) > max_width:
                    cut -= 1
                lines.append(word[:cut])
                word = word[cut:]
            current = word
        if current:
            lines.append(current)
        return lines or [""]

    def _right_text(self, text: str, y: int, color, scale: int) -> None:
        rendered = self._fit_text(text, self.content_width, scale)
        x = self.content_right - self._text_width(rendered, scale)
        self._text(rendered, x, y, color, scale=scale)

    def _draw_series_graph(
        self, series, rect: pygame.Rect, *, max_value=None
    ) -> None:
        renderer = self.window.renderer
        pygame.draw.rect(renderer.screen, (14, 11, 26), rect)
        pygame.draw.rect(renderer.screen, (84, 62, 48), rect, 1)
        legend_height = 20
        plot_bottom = rect.bottom - legend_height
        if plot_bottom <= rect.y + 8:
            plot_bottom = rect.bottom
        if not self.history:
            renderer._text(
                "NO HISTORY YET",
                rect.centerx,
                rect.centery - 7,
                (150, 140, 180),
                scale=TYPE.annotation_scale,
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
        left = rect.x + 12
        right = rect.right - 12
        top = rect.y + 12
        bottom = plot_bottom - 8
        for fraction in (0.25, 0.5, 0.75):
            y = round(bottom - (bottom - top) * fraction)
            pygame.draw.line(
                renderer.screen,
                (38, 30, 56),
                (left, y),
                (right, y),
            )
        for values, color, _ in clean_series:
            points = []
            for index, value in enumerate(values):
                if len(values) == 1:
                    x = round((left + right) / 2)
                else:
                    x = round(left + (right - left) * index / (len(values) - 1))
                fraction = (value - min_value) / span
                y = round(
                    bottom - min(1.0, max(0.0, fraction)) * (bottom - top)
                )
                points.append((x, y))
            if len(points) > 1:
                pygame.draw.lines(renderer.screen, color, False, points, 3)
            for point in points:
                pygame.draw.circle(renderer.screen, color, point, 3)
        legend_y = plot_bottom + 2
        slot = max(1, rect.width // max(1, len(clean_series)))
        for index, (_, color, label) in enumerate(clean_series):
            x = rect.x + index * slot
            pygame.draw.rect(renderer.screen, color, (x, legend_y + 4, 8, 8))
            renderer._text(
                label,
                x + 12,
                legend_y,
                color,
                scale=TYPE.legend_scale,
                shadow=None,
            )

    def _draw_history_graph(self, rect: pygame.Rect | None = None) -> None:
        if rect is None:
            graph_y = self.content_bottom - 220
            rect = pygame.Rect(
                self.content_x,
                graph_y,
                self.content_width,
                max(80, self.content_bottom - 20 - graph_y),
            )
        self._draw_series_graph(
            (
                ([item.best_fitness for item in self.history], GOLD, "BEST"),
                ([item.mean_fitness for item in self.history], CYAN, "MEAN"),
                ([item.best_progress * 100.0 for item in self.history], GREEN, "PROG"),
            ),
            rect,
        )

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
                rect.centery - 7,
                (150, 140, 180),
                scale=TYPE.annotation_scale,
                center=True,
                shadow=None,
            )
            return
        total = max(1, int(self.loaded_behavior.timesteps))
        left = rect.x + 12
        right = rect.right - 12
        top = rect.y + 6
        bottom = rect.bottom - 6
        for event in events:
            fraction = min(1.0, max(0.0, float(event.step) / float(total)))
            x = round(left + (right - left) * fraction)
            row_fraction = 0.5 if row_for is None else float(row_for(event))
            y = round(top + (bottom - top) * min(1.0, max(0.0, row_fraction)))
            color = color_for(event)
            pygame.draw.line(renderer.screen, color, (x, top), (x, bottom), 2)
            pygame.draw.circle(renderer.screen, color, (x, y), 3)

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
                rect.centery - 7,
                (150, 140, 180),
                scale=TYPE.annotation_scale,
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
        left, right = rect.x + 12, rect.right - 12
        top, bottom = rect.y + 10, rect.bottom - 10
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
            pygame.draw.lines(renderer.screen, color, False, screen_points, 3)
        else:
            pygame.draw.circle(renderer.screen, color, screen_points[0], 4)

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
                rect.centery - 7,
                (150, 140, 180),
                scale=TYPE.annotation_scale,
                center=True,
                shadow=None,
            )
            return
        low = min(0.0, min(values))
        high = max(0.0, max(values))
        if high == low:
            high = low + 1.0
        left, right = rect.x + 12, rect.right - 12
        top, bottom = rect.y + 8, rect.bottom - 8
        baseline_y = round(bottom - (bottom - top) * (0.0 - low) / (high - low))
        pygame.draw.line(
            renderer.screen,
            (84, 62, 48),
            (left, baseline_y),
            (right, baseline_y),
            2,
        )
        width = max(2, int((right - left) / max(1, len(values))))
        for index, value in enumerate(values):
            x = round(left + (right - left) * index / max(1, len(values)))
            y = round(bottom - (bottom - top) * (value - low) / (high - low))
            pygame.draw.rect(
                renderer.screen,
                color,
                (x, min(y, baseline_y), max(1, width - 1), abs(baseline_y - y) + 1),
            )

    def _behavior_cache_or_placeholder(self) -> dict | None:
        if self.loaded_behavior is None:
            self._ensure_loaded_episode()
        if self.behavior_cache is None:
            return None
        return self.behavior_cache

    def _draw_behavior_header(self, cache: dict | None) -> int:
        if cache is None:
            self._text(
                "NO BEHAVIOR EPISODE AVAILABLE",
                self.content_x,
                TYPE.content_y,
                CYAN,
                scale=TYPE.heading_scale,
            )
            if self.behavior_error:
                for line in self._wrap_pixels(
                    self.behavior_error, self.content_width, TYPE.annotation_scale
                )[:2]:
                    self._text(
                        line,
                        self.content_x,
                        TYPE.content_y + TYPE.row_height,
                        RED,
                        scale=TYPE.annotation_scale,
                    )
            return TYPE.content_y + TYPE.row_height * 2
        label = self._fit_text(
            f"EPISODE: {cache['label']}", self.content_width
        )
        self._text(label, self.content_x, TYPE.content_y, CREAM, scale=TYPE.label_scale)
        behavior = self.loaded_behavior
        steps_text = (
            f"STEPS: {behavior.timesteps} | SEED: {self._empty_dash(behavior.seed)} | "
            f"DONE: {self._value(behavior.completed)}"
        )
        self._text(
            steps_text,
            self.content_x,
            TYPE.content_y + TYPE.row_height,
            CYAN,
            scale=TYPE.annotation_scale,
        )
        return TYPE.content_y + TYPE.row_height * 2 + 4

    def _draw_movement_view(self) -> None:
        cache = self._behavior_cache_or_placeholder()
        y = self._draw_behavior_header(cache)
        if cache is None:
            return
        movement = self.loaded_behavior.movement
        rows = (
            ("TOTAL H DISPLACEMENT", movement.total_horizontal_displacement, GOLD),
            ("TOTAL HORIZONTAL DISTANCE", movement.total_distance_traveled, CYAN),
            ("AVG H VELOCITY", movement.average_horizontal_velocity, GOLD),
            ("MAX H VELOCITY", movement.maximum_horizontal_velocity, GOLD),
            ("MOVING STEPS", movement.time_moving, GREEN),
            ("IDLE STEPS", movement.time_idle, CYAN),
            ("BACKWARD STEPS", movement.time_moving_backward, RED),
            ("MOVEMENT EFFICIENCY", movement.movement_efficiency, GREEN),
        )
        for label, value, color in rows:
            self._metric_text(
                self._fit_text(f"{label}: {self._value(value)}", self.content_width),
                self.content_x,
                y,
                label_color=CREAM,
                value_color=color,
            )
            y += TYPE.row_height
        self._text(
            "HORIZONTAL POSITION BY STEP",
            self.content_x,
            y + 2,
            GOLD,
            scale=TYPE.heading_scale,
        )
        y += TYPE.row_height + 4
        self._draw_plot_points(
            cache["position_series"],
            pygame.Rect(self.content_x, y, self.content_width, 60),
            color=GOLD,
        )
        y += 68
        self._text(
            "HORIZONTAL VELOCITY BY STEP",
            self.content_x,
            y,
            GOLD,
            scale=TYPE.heading_scale,
        )
        y += TYPE.row_height + 2
        self._draw_plot_points(
            cache["velocity_series"],
            pygame.Rect(self.content_x, y, self.content_width, 60),
            color=CYAN,
        )
        y += 68
        self._text(
            "DIRECTION TIMELINE",
            self.content_x,
            y,
            GOLD,
            scale=TYPE.heading_scale,
        )
        direction_colors = {"right": GREEN, "left": RED, "idle": CYAN}
        self._draw_timeline_events(
            cache["movement_timeline"],
            pygame.Rect(self.content_x, y + TYPE.row_height, self.content_width, 26),
            color_for=lambda event: direction_colors.get(event.direction, CREAM),
        )
        y += TYPE.row_height + 32
        self._text(
            f"MOVING {movement.time_moving} | IDLE {movement.time_idle} | "
            f"BACKWARD {movement.time_moving_backward}",
            self.content_x,
            y,
            CREAM,
            scale=TYPE.annotation_scale,
        )
        self._draw_bar_values(
            [movement.time_moving, movement.time_idle, movement.time_moving_backward],
            pygame.Rect(self.content_x, y + 17, self.content_width, 22),
            empty_label="NO MOVEMENT SAMPLES",
        )

    def _draw_jumps_view(self) -> None:
        cache = self._behavior_cache_or_placeholder()
        y = self._draw_behavior_header(cache)
        if cache is None:
            return
        jumps = self.loaded_behavior.jumps
        rows = (
            ("TOTAL JUMPS", jumps.jumps, GREEN),
            ("LANDED JUMPS", jumps.landed_jumps, GREEN),
            ("UNLANDED JUMPS", jumps.unlanded_jumps, RED),
            ("AVG LANDED DURATION", jumps.average_jump_duration, GOLD),
            ("MAX DURATION", jumps.maximum_jump_duration, GOLD),
            (
                "AVG LANDED X DISPLACEMENT",
                jumps.average_horizontal_displacement_per_jump,
                CYAN,
            ),
            ("JUMP FREQUENCY", jumps.jump_frequency, CYAN),
            ("JUMP RELEASES", jumps.jump_releases, CREAM),
        )
        for label, value, color in rows:
            self._metric_text(
                self._fit_text(f"{label}: {self._value(value)}", self.content_width),
                self.content_x,
                y,
                label_color=CREAM,
                value_color=color,
            )
            y += TYPE.row_height
        self._text(
            "JUMP EVENT TIMELINE",
            self.content_x,
            y + 2,
            GOLD,
            scale=TYPE.heading_scale,
        )
        y += TYPE.row_height + 4
        self._draw_timeline_events(
            cache["jump_timeline"],
            pygame.Rect(self.content_x, y, self.content_width, 28),
            color_for=lambda event: GOLD if event.kind == "jump_landing" else CYAN,
        )
        y += 38
        half = (self.content_width - 20) // 2
        self._text(
            "JUMP DURATIONS",
            self.content_x,
            y,
            GOLD,
            scale=TYPE.heading_scale,
        )
        self._text(
            "JUMP DISPLACEMENTS",
            self.content_x + half + 20,
            y,
            GOLD,
            scale=TYPE.heading_scale,
        )
        y += TYPE.row_height + 2
        outcomes_y = self.content_bottom - 18
        graph_height = max(48, outcomes_y - 8 - y)
        self._draw_bar_values(
            [point[1] for point in cache["jump_durations"]],
            pygame.Rect(self.content_x, y, half, graph_height),
            color=GREEN,
            empty_label="NO LANDED JUMP DURATIONS",
        )
        self._draw_bar_values(
            [point[1] for point in cache["jump_displacements"]],
            pygame.Rect(self.content_x + half + 20, y, half, graph_height),
            color=CYAN,
            empty_label="NO LANDED JUMP DATA",
        )
        self._text(
            f"OUTCOMES: LANDED {jumps.landed_jumps} | UNLANDED {jumps.unlanded_jumps} "
            f"| DEATH {jumps.jumps_ending_in_death}",
            self.content_x,
            outcomes_y,
            CREAM,
            scale=TYPE.annotation_scale,
        )

    def _draw_obstacles_view(self) -> None:
        cache = self._behavior_cache_or_placeholder()
        y = self._draw_behavior_header(cache)
        if cache is None:
            return
        metrics = self.loaded_behavior.obstacles
        rows = (
            ("ENCOUNTERS", metrics.encounters, GOLD),
            ("PASSED", metrics.passed, GREEN),
            ("COLLISIONS", metrics.collisions, RED),
            ("UNRESOLVED", metrics.unresolved, CYAN),
            ("PASS RATE", metrics.pass_rate, GREEN),
            ("COLLISION RATE", metrics.collision_rate, RED),
            ("MIN DISTANCE", metrics.minimum_encounter_distance, GOLD),
            ("AVG DISTANCE", metrics.average_encounter_distance, CYAN),
            ("MAX DISTANCE", metrics.maximum_encounter_distance, GOLD),
        )
        for label, value, color in rows:
            self._metric_text(
                self._fit_text(f"{label}: {self._value(value)}", self.content_width),
                self.content_x,
                y,
                label_color=CREAM,
                value_color=color,
            )
            y += TYPE.row_height
        self._text(
            "OBSTACLE ENCOUNTER TIMELINE",
            self.content_x,
            y + 2,
            GOLD,
            scale=TYPE.heading_scale,
        )
        y += TYPE.row_height + 4
        outcome_colors = {"passed": GREEN, "collided": RED, "unresolved": CYAN}
        self._draw_timeline_events(
            cache["obstacle_timeline"],
            pygame.Rect(self.content_x, y, self.content_width, 28),
            color_for=lambda event: outcome_colors.get(event.outcome, CREAM),
        )
        y += 36
        self._text(
            f"PASSED {metrics.passed} | COLLIDED {metrics.collisions} | "
            f"UNRESOLVED {metrics.unresolved}",
            self.content_x,
            y,
            CREAM,
            scale=TYPE.annotation_scale,
        )
        y += TYPE.row_height
        self._text(
            "ENCOUNTER DISTANCE DISTRIBUTION",
            self.content_x,
            y,
            GOLD,
            scale=TYPE.heading_scale,
        )
        y += TYPE.row_height + 2
        note_y = self.content_bottom - 16
        graph_height = max(48, note_y - 6 - y)
        self._draw_bar_values(
            [point[1] for point in cache["obstacle_distances"]],
            pygame.Rect(self.content_x, y, self.content_width, graph_height),
            color=GOLD,
            empty_label="NO OBSTACLE ENCOUNTERS",
        )
        self._text(
            "UNAVAILABLE RATES SHOW AS '-', NOT ZERO",
            self.content_x,
            note_y,
            CYAN,
            scale=TYPE.annotation_scale,
        )

    def _draw_enemies_view(self) -> None:
        cache = self._behavior_cache_or_placeholder()
        y = self._draw_behavior_header(cache)
        if cache is None:
            return
        metrics = self.loaded_behavior.enemies
        rows = (
            ("ENCOUNTERS", metrics.encounters, GOLD),
            ("CONFIRMED COLLISIONS", metrics.confirmed_collisions, RED),
            ("STOMPS", metrics.stomps, GREEN),
            ("DAMAGE COLLISIONS", metrics.damage_collisions, RED),
            ("NO-COLLISION ENCOUNTERS", metrics.no_collision_encounters, CYAN),
            ("OTHER INTERACTIONS", metrics.other_interactions, CREAM),
            ("UNRESOLVED", metrics.unresolved, CYAN),
            ("MIN DISTANCE", metrics.minimum_encounter_distance, GOLD),
            ("AVG DISTANCE", metrics.average_encounter_distance, CYAN),
            ("CONFIRMED AVOIDANCES", metrics.confirmed_avoidances, GREEN),
        )
        for label, value, color in rows:
            display = "UNAVAILABLE" if value is None else self._value(value)
            self._metric_text(
                self._fit_text(f"{label}: {display}", self.content_width),
                self.content_x,
                y,
                label_color=CREAM,
                value_color=color,
            )
            y += TYPE.row_height
        self._text(
            "NO-COLLISION IS NOT INTENTIONAL AVOIDANCE",
            self.content_x,
            y + 2,
            CYAN,
            scale=TYPE.annotation_scale,
        )
        y += TYPE.row_height + 4
        self._text(
            "ENEMY ENCOUNTER TIMELINE",
            self.content_x,
            y,
            GOLD,
            scale=TYPE.heading_scale,
        )
        y += TYPE.row_height + 2
        outcome_colors = {
            "stomp": GREEN,
            "damage": RED,
            "no_collision": CYAN,
            "other_interaction": CREAM,
            "unresolved": (150, 140, 180),
        }
        self._draw_timeline_events(
            cache["enemy_timeline"],
            pygame.Rect(self.content_x, y, self.content_width, 28),
            color_for=lambda event: outcome_colors.get(event.outcome, CREAM),
        )
        y += 36
        self._text(
            "ENEMY ENCOUNTER DISTANCE DISTRIBUTION",
            self.content_x,
            y,
            GOLD,
            scale=TYPE.heading_scale,
        )
        y += TYPE.row_height + 2
        self._draw_bar_values(
            [point[1] for point in cache["enemy_distances"]],
            pygame.Rect(
                self.content_x,
                y,
                self.content_width,
                max(48, self.content_bottom - 6 - y),
            ),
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
        summary = (
            f"DETECTED PATTERNS: {len(patterns)} | OBSERVED KINDS: {len(counts)}"
        )
        self._text(
            self._fit_text(summary, self.content_width),
            self.content_x,
            y,
            GOLD,
            scale=TYPE.heading_scale,
        )
        y += TYPE.row_height + 2
        for identifier in PATTERN_IDS:
            if y > self.content_bottom - TYPE.text_step:
                break
            count = counts.get(identifier, 0)
            if count == 0:
                self._text(
                    f"{identifier}: NOT DETECTED",
                    self.content_x,
                    y,
                    CREAM,
                    scale=TYPE.label_scale,
                )
                y += TYPE.row_height
                continue
            occurrences = [
                pattern
                for pattern in patterns
                if pattern.identifier == identifier
            ]
            first = occurrences[0]
            detected = (
                f"{identifier}: DETECTED x{count} | STEPS "
                f"{self._empty_dash(first.start_step)}-{self._empty_dash(first.end_step)}"
            )
            self._text(
                self._fit_text(detected, self.content_width),
                self.content_x,
                y,
                GREEN,
                scale=TYPE.label_scale,
            )
            y += TYPE.row_height
            explanation_lines = self._wrap_pixels(
                first.explanation,
                self.content_width,
                TYPE.annotation_scale,
            )[:2]
            for line in explanation_lines:
                if y > self.content_bottom - TYPE.text_step:
                    break
                self._text(
                    line,
                    self.content_x,
                    y,
                    CREAM,
                    scale=TYPE.annotation_scale,
                )
                y += TYPE.text_step
            metrics_text = "METRICS: " + ", ".join(
                f"{key}={self._value(value, 2)}"
                for key, value in sorted(first.metrics.items())
            )
            if y <= self.content_bottom - TYPE.text_step:
                self._text(
                    self._clip_text(
                        metrics_text, self.content_width, TYPE.annotation_scale
                    ),
                    self.content_x,
                    y,
                    CYAN,
                    scale=TYPE.annotation_scale,
                )
                y += TYPE.text_step + 2
            if count > 1 and y <= self.content_bottom - TYPE.text_step:
                self._text(
                    f"+{count - 1} MORE OCCURRENCE(S); SEE ARTIFACT TIMELINE",
                    self.content_x,
                    y,
                    CYAN,
                    scale=TYPE.annotation_scale,
                )
                y += TYPE.text_step + 2

    _COMPARISON_VIEW_FIELDS = (
        ("Fitness", "fitness"),
        ("Progress", "progress"),
        ("Completion", "completed"),
        ("Total distance", "total_distance"),
        ("Movement efficiency", "movement_efficiency"),
        ("Idle fraction", "idle_fraction"),
        ("Backward movement", "backward_steps"),
        ("Jump count", "jump_count"),
        ("Landed jump fraction", "landed_jump_fraction"),
        ("Obstacle encounters", "obstacle_encounters"),
        ("Obstacle pass rate", "obstacle_pass_rate"),
        ("Obstacle collision rate", "obstacle_collision_rate"),
        ("Enemy encounters", "enemy_encounters"),
        ("Confirmed collisions", "enemy_confirmed_collisions"),
        ("Detected patterns", "patterns"),
        ("Pattern counts", "pattern_counts"),
        ("Seed", "seed"),
        ("Max steps", "max_steps"),
        ("Config fingerprint", "config_fingerprint"),
    )

    def _draw_comparison_view(self) -> None:
        self._text(
            "EPISODE COMPARISON",
            self.content_x,
            TYPE.content_y,
            GOLD,
            scale=TYPE.heading_scale,
        )
        comparison = self.comparison
        if comparison is None and self.comparison_entries:
            comparison = compare_episode_behaviors(self.comparison_entries)
        if comparison is None:
            self._text(
                "NO EPISODES SELECTED FOR COMPARISON",
                self.content_x,
                TYPE.content_y + TYPE.row_height + 2,
                CYAN,
                scale=TYPE.annotation_scale,
            )
            self._text(
                "SELECT EPISODE, THEN PRESS A TO ADD",
                self.content_x,
                TYPE.content_y + TYPE.row_height * 2 + 4,
                CREAM,
                scale=TYPE.annotation_scale,
            )
            self._text(
                "COMPARE MULTIPLE EPISODES/GENOMES",
                self.content_x,
                TYPE.content_y + TYPE.row_height * 3 + 6,
                CREAM,
                scale=TYPE.annotation_scale,
            )
            return
        all_episodes = comparison["episodes"]
        episodes = all_episodes[:2]
        if len(all_episodes) > len(episodes):
            self._right_text(
                f"SHOWING 2 OF {len(all_episodes)}",
                TYPE.content_y,
                CYAN,
                TYPE.annotation_scale,
            )
        label_width = 270
        value_x = self.content_x + label_width
        col_width = (self.content_width - label_width) // max(1, len(episodes))
        header_y = TYPE.content_y + TYPE.row_height
        for index, episode in enumerate(episodes):
            x = value_x + index * col_width
            name = str(episode.get("label") or "episode")[:10]
            header = self._fit_text(
                f"EP{index + 1}:{name}",
                col_width,
                TYPE.annotation_scale,
            )
            self._text(
                header,
                x,
                header_y,
                CYAN,
                scale=TYPE.annotation_scale,
            )
        y = header_y + TYPE.row_height - 1
        row_step = TYPE.row_height - 1
        for label, key in self._COMPARISON_VIEW_FIELDS:
            self._text(
                self._fit_text(label, label_width, TYPE.annotation_scale),
                self.content_x,
                y,
                GOLD,
                scale=TYPE.annotation_scale,
            )
            for index, episode in enumerate(episodes):
                value = self._comparison_cell(episode.get(key))
                cell = self._fit_text(value, col_width - 6, TYPE.annotation_scale)
                x = value_x + index * col_width
                self._text(
                    cell,
                    x,
                    y,
                    CREAM if value != "-" else (150, 140, 180),
                    scale=TYPE.annotation_scale,
                )
            y += row_step
        warnings = comparison.get("warnings") or []
        warnings_y = y + 10
        if warnings:
            self._text(
                f"WARNINGS: {len(warnings)} ISSUE(S)",
                self.content_x,
                warnings_y,
                GOLD,
                scale=TYPE.heading_scale,
            )
            warning_y = warnings_y + TYPE.row_height
            max_lines = max(1, (self.content_bottom - warning_y) // 15)
            for warning in warnings[:max_lines]:
                line = self._clip_text(
                    str(warning), self.content_width, TYPE.annotation_scale
                )
                self._text(
                    line,
                    self.content_x,
                    warning_y,
                    RED,
                    scale=TYPE.annotation_scale,
                )
                warning_y += 15
            if len(warnings) > max_lines and warning_y <= self.content_bottom - 15:
                self._text(
                    f"+{len(warnings) - max_lines} MORE WARNINGS",
                    self.content_x,
                    warning_y,
                    RED,
                    scale=TYPE.annotation_scale,
                )
        else:
            self._text(
                "NO COMPATIBILITY WARNINGS",
                self.content_x,
                warnings_y,
                GREEN,
                scale=TYPE.annotation_scale,
            )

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
        self._text(
            "EPISODE REPLAY",
            self.content_x,
            self.panel_rect.y + 4,
            GOLD,
            scale=TYPE.title_scale,
        )
        replay = self.replay
        if replay is None:
            self._text(
                "NO REPLAY LOADED",
                self.content_x,
                TYPE.content_y,
                CYAN,
                scale=TYPE.heading_scale,
            )
            if self.replay_error:
                y = TYPE.content_y + TYPE.row_height
                for line in self._wrap_pixels(
                    self.replay_error, self.content_width, TYPE.annotation_scale
                )[:3]:
                    self._text(
                        line,
                        self.content_x,
                        y,
                        RED,
                        scale=TYPE.annotation_scale,
                    )
                    y += TYPE.text_step
            self._text(
                "PRESS R TO RETURN",
                self.content_x,
                self.footer_y,
                CREAM,
                scale=TYPE.annotation_scale,
            )
            return
        if self.loaded_episode is not None:
            label = (
                f"{self.loaded_episode.experiment_dir.name}:"
                f"g{self.loaded_episode.generation}:k{self.loaded_episode.genome_key}"
            )
        else:
            label = "selected episode"
        self._text(
            self._fit_text(f"EPISODE: {label}", self.content_width),
            self.content_x,
            TYPE.content_y,
            CREAM,
            scale=TYPE.label_scale,
        )
        snap = replay.snapshot()
        status = "PLAYING" if replay.playing else "PAUSED"
        status_line = (
            f"STEP: {snap['step']}/{snap['total_steps']} | "
            f"PROGRESS: {self._format_progress(snap['progress'])}"
        )
        self._text(
            status_line,
            self.content_x,
            TYPE.content_y + TYPE.row_height,
            CYAN,
            scale=TYPE.annotation_scale,
        )
        self._text(
            f"{status} | SPEED: {replay.speed:g}X",
            self.content_x,
            TYPE.content_y + TYPE.row_height * 2,
            GREEN if replay.playing else GOLD,
            scale=TYPE.annotation_scale,
        )
        position = snap["position"]
        position_y = TYPE.content_y + TYPE.row_height * 3
        if position is None:
            self._text(
                f"POSITION: UNAVAILABLE AT STEP {snap['step']}",
                self.content_x,
                position_y,
                RED,
                scale=TYPE.annotation_scale,
            )
        else:
            self._text(
                f"X: {position['x']:.2f} Y: {position['y']:.2f} | "
                f"DIR: {self._empty_dash(position['direction'])} | "
                f"GROUND: {self._empty_dash(position['grounded'])}",
                self.content_x,
                position_y,
                CREAM,
                scale=TYPE.annotation_scale,
            )
        timeline_label_y = position_y + TYPE.row_height
        self._text(
            "EVENT TIMELINE",
            self.content_x,
            timeline_label_y,
            GOLD,
            scale=TYPE.heading_scale,
        )
        timeline_y = timeline_label_y + TYPE.row_height
        self._draw_replay_timeline(
            pygame.Rect(self.content_x, timeline_y, self.content_width, 30)
        )
        event_y = timeline_y + 42
        next_y = event_y + TYPE.row_height
        event = self._selected_replay_event(replay)
        if event is None:
            self._text(
                "EVENT: SELECT WITH UP/DOWN",
                self.content_x,
                event_y,
                GOLD,
                scale=TYPE.annotation_scale,
            )
        else:
            event_line = (
                f"EVENT: {self._event_label(event)} | STEP {event.step}"
            )
            self._text(
                self._fit_text(event_line, self.content_width, TYPE.annotation_scale),
                self.content_x,
                event_y,
                GOLD,
                scale=TYPE.annotation_scale,
            )
            self._text(
                f"POS: X {event.x:.2f} Y {event.y:.2f}",
                self.content_x,
                next_y,
                CREAM,
                scale=TYPE.annotation_scale,
            )
            next_y += 15
            metadata = self._event_metadata_text(event)
            if metadata:
                for line in self._wrap_pixels(
                    f"META: {metadata}",
                    self.content_width,
                    TYPE.annotation_scale,
                )[:3]:
                    self._text(
                        line,
                        self.content_x,
                        next_y,
                        CREAM,
                        scale=TYPE.annotation_scale,
                    )
                    next_y += 15
        schematic_label_y = next_y + 4
        self._text(
            "RECORDED POSITION SCHEMATIC",
            self.content_x,
            schematic_label_y,
            GOLD,
            scale=TYPE.heading_scale,
        )
        graph_y = schematic_label_y + TYPE.row_height
        note_y = self.content_bottom - 104
        graph_bottom = note_y - 6
        self._draw_replay_trajectory(
            pygame.Rect(
                self.content_x,
                graph_y,
                self.content_width,
                max(72, graph_bottom - graph_y),
            )
        )
        self._text(
            self._fit_text(
                "SCHEMATIC ONLY: NO WORLD GEOMETRY OR ACTIONS",
                self.content_width,
                TYPE.annotation_scale,
            ),
            self.content_x,
            note_y,
            CYAN,
            scale=TYPE.annotation_scale,
        )
        self._text(
            f"RECORDED SAMPLES: {len(replay.samples)} | "
            f"EVENT MARKERS: {len(replay.markers)}",
            self.content_x,
            note_y + TYPE.text_step - 1,
            CREAM,
            scale=TYPE.annotation_scale,
        )
        controls_y = note_y + TYPE.text_step * 2 + 1
        for line in (
            "SPACE PLAY/PAUSE | LEFT/RIGHT STEP",
            "UP/DOWN/TAB EVENT | HOME RESTART",
            "+/- SPEED | R BACK TO ANALYTICS",
        ):
            self._text(
                line,
                self.content_x,
                controls_y,
                CREAM,
                scale=TYPE.annotation_scale,
            )
            controls_y += TYPE.text_step
        self._text(
            self._fit_text(
                "POSITION SHOWN ONLY WHEN RECORDED FOR STEP",
                self.content_width,
                TYPE.annotation_scale,
            ),
            self.content_x,
            controls_y + 1,
            GREEN,
            scale=TYPE.annotation_scale,
        )
        self._text(
            "REPLAY | R: BACK | SPACE: PLAY/PAUSE",
            self.content_x,
            self.footer_y,
            CREAM,
            scale=TYPE.footer_scale,
        )

    def _draw_replay_timeline(self, rect: pygame.Rect) -> None:
        renderer = self.window.renderer
        pygame.draw.rect(renderer.screen, (14, 11, 26), rect)
        pygame.draw.rect(renderer.screen, (84, 62, 48), rect, 1)
        replay = self.replay
        if replay is None:
            return
        total = max(1, replay.total_steps)
        left, right = rect.x + 10, rect.right - 10
        center_y = rect.centery
        pygame.draw.line(
            renderer.screen,
            (84, 62, 48),
            (left, center_y),
            (right, center_y),
            2,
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
                renderer.screen, color, (x, center_y), 6 if selected else 4
            )
        fraction = min(1.0, max(0.0, replay.current_step / float(total)))
        x = round(left + (right - left) * fraction)
        pygame.draw.line(
            renderer.screen, RED, (x, rect.y + 3), (x, rect.bottom - 3), 3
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
                rect.centery - 7,
                (150, 140, 180),
                scale=TYPE.annotation_scale,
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
        left, right = rect.x + 14, rect.right - 14
        top, bottom = rect.y + 14, rect.bottom - 14

        def map_point(x_value, y_value):
            x = round(left + (right - left) * (x_value - min_x) / (max_x - min_x))
            y = round(bottom - (bottom - top) * (y_value - min_y) / (max_y - min_y))
            return (x, y)

        mapped = [map_point(x, y) for x, y in points]
        if len(mapped) > 1:
            pygame.draw.lines(renderer.screen, GOLD, False, mapped, 3)
        pygame.draw.circle(renderer.screen, GREEN, mapped[0], 5)
        if len(mapped) > 1:
            pygame.draw.circle(renderer.screen, CYAN, mapped[-1], 5)
        for marker in replay.markers[:64]:
            if not hasattr(marker.event, "x") or not hasattr(marker.event, "y"):
                continue
            point = map_point(float(marker.event.x), float(marker.event.y))
            color = RED if marker.kind.startswith("episode_") else CYAN
            pygame.draw.circle(renderer.screen, color, point, 4)
        current = replay.current_position()
        if current is not None:
            point = map_point(current["x"], current["y"])
            pygame.draw.circle(renderer.screen, RED, point, 6)
        if not replay.samples:
            renderer._text(
                "START ONLY; NO STEP SAMPLES",
                rect.centerx,
                rect.bottom - 24,
                (150, 140, 180),
                scale=TYPE.annotation_scale,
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

    @staticmethod
    def _format_float(value: float | None) -> str:
        return "-" if value is None else f"{value:.4f}"

    @staticmethod
    def _format_progress(value: float | None) -> str:
        return "-" if value is None else f"{value * 100.0:.2f}%"

    def _text(self, text: str, x: int, y: int, color, scale: int = 2) -> None:
        value_color = getattr(self, "_metric_value_color", None)
        if value_color is not None and ": " in str(text):
            label, value = str(text).split(": ", 1)
            label_text = f"{label}:"
            self.window.renderer._text(
                label_text, x, y, color, scale=scale
            )
            offset = self._text_width(label_text, scale) + self._text_width(
                " ", scale
            )
            available = max(0, self.content_right - (x + offset))
            self.window.renderer._text(
                self._clip_text(value, available, scale),
                x + offset,
                y,
                value_color,
                scale=scale,
            )
            return
        self.window.renderer._text(text, x, y, color, scale=scale)

    def _metric_text(
        self,
        text: str,
        x: int,
        y: int,
        *,
        label_color=CREAM,
        value_color=GOLD,
    ) -> None:
        self._metric_value_color = value_color
        try:
            self._text(text, x, y, label_color, scale=TYPE.label_scale)
        finally:
            self._metric_value_color = None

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
