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
from ai.visualizer.translations import DEFAULT_LOCALE, get_translations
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
        locale: str | None = DEFAULT_LOCALE,
    ):
        if isinstance(render_every, bool) or not isinstance(render_every, int):
            raise TypeError("render_every must be an int")
        if render_every <= 0:
            raise ValueError("render_every must be positive")
        self._translations = get_translations(locale)
        self.locale = self._translations.LOCALE
        self._t = self._translations.CATALOG
        self.config = config
        self.render_every = render_every
        self.window = (
            window
            if window is not None
            else VisualWindow(
                config,
                fps=fps,
                title=self._t["common"]["window_title"],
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
        self.content_y = TYPE.content_y
        self.content_x = self.panel_rect.x + 12
        self.content_right = self.panel_rect.right - 12
        self.content_width = self.content_right - self.content_x
        self.footer_y = self.panel_rect.bottom - 40
        self.content_bottom = self.footer_y - 6
        self._metric_value_color = None
        self.total_generations: int | None = None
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

    def _tr(self, section: str, key: str, **values) -> str:
        text = self._t[section][key]
        return text.format(**values) if values else text

    def _view_label(self) -> str:
        return str(self._t["views"][self.view]).upper()

    def _axis(self, key: str) -> str:
        return self._tr("axes", key)

    def _state_text(self, value) -> str:
        return self._translations.state_label(value)

    def _status_text(self, value) -> str:
        return self._translations.status_label(value)

    def _direction_text(self, value) -> str:
        if value is None:
            return "-"
        text = str(value).lower()
        return self._t["directions"].get(text, str(value).upper())

    def _bool_text(self, value: bool) -> str:
        return self._tr("common", "yes") if value else self._tr("common", "no")

    def _unavailable_or(self, value, *, digits: int = 4) -> str:
        if value is None:
            return self._tr("common", "unavailable")
        return self._value(value, digits)

    def _pattern_explanation(self, pattern) -> str:
        return self._translations.pattern_explanation(
            pattern.identifier, pattern, self.loaded_behavior
        )

    def _stagnation_warnings(self, analytics) -> list[str]:
        return self._translations.stagnation_warnings(analytics)

    def _localized_comparison_warnings(self, warnings) -> list[str]:
        return self._translations.comparison_warnings(warnings)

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
                else self._tr("common", "selected_episode")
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

    def set_total_generations(self, total: int | None) -> None:
        if total is not None and (
            isinstance(total, bool) or not isinstance(total, int) or total < 0
        ):
            raise ValueError("total generations must be a non-negative int or None")
        self.total_generations = total

    def _display_total_generations(self) -> str:
        if self.total_generations is not None:
            return str(self.total_generations)
        if self.experiment_record is not None:
            recorded = self.experiment_record.get("generations_executed")
            if isinstance(recorded, int) and not isinstance(recorded, bool):
                return str(recorded)
        return "-"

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
            self._tr("common", "paused"),
            renderer.width // 2,
            220,
            GOLD,
            scale=4,
            center=True,
        )
        renderer._text(
            self._tr("common", "space_resume"),
            renderer.width // 2,
            280,
            CREAM,
            scale=2,
            center=True,
        )
        renderer._text(
            self._tr("common", "esc_stop_speed"),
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
            self._tr("common", "title"),
            self.content_x,
            self.panel_rect.y + 4,
            GOLD,
            scale=TYPE.title_scale,
        )
        if self.view in VIEWS:
            badge = self._tr(
                "navigation",
                "legacy_badge",
                index=self.view_index + 1,
                total=len(VIEWS),
                view=self._view_label(),
            )
        else:
            badge = self._tr(
                "navigation",
                "all_badge",
                index=self.view_index + 1,
                total=len(DASHBOARD_VIEWS),
                view=self._view_label(),
            )
        self._right_text(badge, self.panel_rect.y + 10, CYAN, TYPE.annotation_scale)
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
        footer_lines = (
            self._tr("navigation", "footer_page"),
            self._tr("navigation", "footer_actions"),
        )
        for index, footer in enumerate(footer_lines):
            self._text(
                self._fit_text(footer, self.content_width),
                self.content_x,
                self.footer_y + index * 16,
                CREAM if index == 0 else CYAN,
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

    CARD_GAP = 6
    CARD_BG = (22, 17, 36)
    CARD_BORDER = (84, 62, 48)
    CARD_ACCENT = (58, 45, 66)
    CARD_ROW_STEP = 16

    def _draw_card(
        self,
        rect: pygame.Rect,
        title: str | None = None,
        *,
        title_color=GOLD,
    ) -> tuple[int, int, int]:
        renderer = self.window.renderer
        pygame.draw.rect(renderer.screen, self.CARD_BG, rect)
        pygame.draw.rect(renderer.screen, self.CARD_BORDER, rect, 1)
        pygame.draw.line(
            renderer.screen,
            self.CARD_ACCENT,
            (rect.x + 2, rect.y + 2),
            (rect.right - 3, rect.y + 2),
            1,
        )
        inner_left = rect.x + 6
        inner_right = rect.right - 6
        if title is not None:
            self._text(
                self._fit_text(title, inner_right - inner_left),
                inner_left,
                rect.y + 5,
                title_color,
                scale=TYPE.heading_scale,
            )
            content_y = rect.y + 24
        else:
            content_y = rect.y + 8
        return inner_left, inner_right, content_y

    def _draw_metric_card(
        self,
        rect: pygame.Rect,
        title: str | None,
        rows,
        *,
        row_step: int = CARD_ROW_STEP,
    ) -> None:
        left, right, y = self._draw_card(rect, title)
        inner_width = right - left
        for row in rows:
            cells = (row,) if isinstance(row[0], str) else tuple(row)
            count = len(cells)
            gap = 4 if count > 1 else 0
            cell_width = (inner_width - gap * (count - 1)) // count
            for index, (label, value, color) in enumerate(cells):
                x = left + index * (cell_width + gap)
                self._metric_text(
                    self._fit_text(f"{label}: {value}", cell_width),
                    x,
                    y,
                    label_color=CREAM,
                    value_color=color,
                )
            y += row_step

    def _chart_header(
        self,
        rect: pygame.Rect,
        title: str,
        *,
        x_label: str | None = None,
        y_label: str | None = None,
        legend=(),
    ) -> tuple[int, int, int, int]:
        left, right, _ = self._draw_card(rect, None)
        inner_width = right - left
        line_step = 17
        title_lines = self._wrap_pixels(
            title, inner_width, TYPE.heading_scale
        ) or [title]
        hint = (
            f"(X:{x_label} Y:{y_label})"
            if x_label is not None and y_label is not None
            else None
        )
        hint_second_line = False
        if (
            hint is not None
            and len(title_lines) == 1
            and self._text_width(title_lines[0] + " " + hint, TYPE.heading_scale)
            <= inner_width
        ):
            title_lines[0] = title_lines[0] + " " + hint
        elif hint is not None:
            hint_second_line = True
        for index, line in enumerate(title_lines):
            self._text(
                self._fit_text(line, inner_width, TYPE.heading_scale),
                left,
                rect.y + 5 + index * line_step,
                GOLD,
                scale=TYPE.heading_scale,
            )
        next_line_index = len(title_lines)
        if hint_second_line and hint is not None:
            self._text(
                self._fit_text(hint, inner_width, TYPE.annotation_scale),
                left,
                rect.y + 5 + next_line_index * line_step,
                CREAM,
                scale=TYPE.annotation_scale,
            )
            next_line_index += 1
        legend_width = 0
        for _, _, label in legend:
            legend_width += 10 + self._text_width(label, TYPE.annotation_scale) + 12
        if legend:
            if (
                len(title_lines) == 1
                and self._text_width(title_lines[0], TYPE.heading_scale)
                + legend_width
                + 8
                <= inner_width
            ):
                x = right - legend_width + 12
                legend_y = rect.y + 5
            else:
                legend_y = rect.y + 5 + next_line_index * line_step
                x = left
                next_line_index += 1
            for _, color, label in legend:
                pygame.draw.rect(
                    self.window.renderer.screen,
                    color,
                    (x, legend_y + 5, 8, 8),
                )
                self._text(
                    label,
                    x + 10,
                    legend_y,
                    color,
                    scale=TYPE.annotation_scale,
                )
                x += 10 + self._text_width(label, TYPE.annotation_scale) + 12
        plot_y = rect.y + 5 + next_line_index * line_step + 4
        plot = pygame.Rect(
            rect.x + 64,
            plot_y,
            rect.width - 76,
            max(18, rect.bottom - plot_y - 22),
        )
        renderer = self.window.renderer
        pygame.draw.rect(renderer.screen, (14, 11, 26), plot)
        pygame.draw.rect(renderer.screen, self.CARD_BORDER, plot, 1)
        return plot.x, plot.y, plot.width, plot.height

    @staticmethod
    def _tick_text(value, absolute_max: float) -> str:
        if value == 0:
            return "0"
        if absolute_max >= 1000:
            return f"{value:.0f}"
        if float(value).is_integer():
            return str(int(value))
        if absolute_max >= 100:
            return f"{value:.1f}"
        return f"{value:.2f}".rstrip("0").rstrip(".")

    def _tick_label_for(self, raw_label, max_abs: float) -> str:
        if isinstance(raw_label, str):
            return raw_label
        return self._tick_label(float(raw_label), max_abs)

    def _tick_label(self, value: float, max_abs: float, max_width: int = 56) -> str:
        base = self._tick_text(value, max_abs)
        if self._text_width(base, TYPE.annotation_scale) <= max_width:
            return base
        for digits in (2, 1):
            candidate = f"{value:.{digits}f}".rstrip("0").rstrip(".")
            if self._text_width(candidate, TYPE.annotation_scale) <= max_width:
                return candidate
        return str(round(value))

    def _draw_axes(
        self,
        plot: pygame.Rect,
        *,
        y_min: float,
        y_max: float,
        x_ticks,
        y_labels=None,
    ) -> None:
        renderer = self.window.renderer
        max_abs = max(abs(y_min), abs(y_max), 1.0)
        if y_max == y_min:
            y_max = y_min + 1.0
        axis_color = (92, 118, 142)
        pygame.draw.line(
            renderer.screen,
            axis_color,
            (plot.x + 1, plot.y + 1),
            (plot.x + 1, plot.bottom - 1),
            2,
        )
        pygame.draw.line(
            renderer.screen,
            axis_color,
            (plot.x + 1, plot.bottom - 1),
            (plot.right - 1, plot.bottom - 1),
            2,
        )
        for index, fraction in enumerate((0.0, 0.5, 1.0)):
            y = round(plot.bottom - (plot.bottom - plot.y) * fraction)
            pygame.draw.line(
                renderer.screen,
                axis_color,
                (plot.x - 2, y),
                (plot.x + 3, y),
                2,
            )
            if 0.0 < fraction < 1.0:
                pygame.draw.line(
                    renderer.screen,
                    (38, 30, 56),
                    (plot.x + 1, y),
                    (plot.right - 2, y),
                    1,
                )
            value = y_min + (y_max - y_min) * fraction
            raw_label = (
                y_labels[index]
                if y_labels is not None and index < len(y_labels)
                else value
            )
            label = self._fit_text(
                self._tick_label_for(raw_label, max_abs), 56, TYPE.annotation_scale
            )
            label_x = plot.x - 6 - self._text_width(label, TYPE.annotation_scale)
            label_y = y - 7
            label_y = max(self.content_y, min(self.content_bottom - 14, label_y))
            self._text(
                label,
                label_x,
                label_y,
                CYAN,
                scale=TYPE.annotation_scale,
            )
        for fraction, label in x_ticks:
            x_anchor = round(plot.x + (plot.right - plot.x - 1) * fraction)
            pygame.draw.line(
                renderer.screen,
                axis_color,
                (x_anchor, plot.bottom - 3),
                (x_anchor, plot.bottom + 2),
                2,
            )
            tick = self._fit_text(
                self._tick_label_for(label, max_abs), 52, TYPE.annotation_scale
            )
            width = self._text_width(tick, TYPE.annotation_scale)
            x = max(plot.x, min(plot.right - width, x_anchor - width // 2))
            self._text(
                tick,
                x,
                plot.bottom + 4,
                CYAN,
                scale=TYPE.annotation_scale,
            )

    def _draw_line_chart_card(
        self,
        rect: pygame.Rect,
        title: str,
        series,
        *,
        x_values=None,
        x_label: str | None = None,
        y_label: str | None = None,
        empty_label: str | None = None,
        max_value=None,
    ) -> None:
        x_label = self._axis("step") if x_label is None else x_label
        y_label = self._axis("value") if y_label is None else y_label
        empty_label = (
            self._tr("common", "no_history") if empty_label is None else empty_label
        )
        series = tuple(series)
        legend = tuple(
            (values, color, label) for values, color, label in series if label
        )
        px, py, pw, ph = self._chart_header(
            rect,
            title,
            x_label=x_label,
            y_label=y_label,
            legend=legend,
        )
        plot = pygame.Rect(px, py, pw, ph)
        renderer = self.window.renderer
        clean = []
        for values, color, label in series:
            clean.append(
                ([0.0 if value is None else float(value) for value in values], color, label)
            )
        all_values = [value for values, _, _ in clean for value in values]
        if not all_values:
            text_width = self._text_width(empty_label, TYPE.annotation_scale)
            self._text(
                self._fit_text(empty_label, rect.width - 16),
                plot.centerx - text_width // 2,
                plot.centery - 7,
                (150, 140, 180),
                scale=TYPE.annotation_scale,
            )
            return
        low = min([0.0, *all_values])
        high = max([1.0, *all_values]) if max_value is None else max_value
        if high == low:
            high = low + 1.0
        count = max(len(values) for values, _, _ in clean)
        if x_values is not None and len(x_values) > 0:
            x_min = float(x_values[0])
            x_max = float(x_values[-1])
            if x_max <= x_min:
                x_max = x_min + 1.0
        else:
            x_min = 0.0
            x_max = float(max(1, count - 1))
        x_ticks = (
            (0.0, x_min),
            (0.5, (x_min + x_max) / 2.0),
            (1.0, x_max),
        )
        self._draw_axes(plot, y_min=low, y_max=high, x_ticks=x_ticks)
        inner_left = plot.x + 4
        inner_right = plot.right - 4
        inner_top = plot.y + 4
        inner_bottom = plot.bottom - 4
        for values, color, _ in clean:
            points = []
            for index, value in enumerate(values):
                if x_values is not None and len(values) == len(x_values):
                    x_fraction = (
                        0.5
                        if x_max == x_min
                        else (float(x_values[index]) - x_min) / (x_max - x_min)
                    )
                else:
                    x_fraction = (
                        0.5
                        if len(values) <= 1
                        else index / float(len(values) - 1)
                    )
                y_fraction = (value - low) / (high - low)
                x = round(inner_left + (inner_right - inner_left) * x_fraction)
                y = round(
                    inner_bottom - (inner_bottom - inner_top) * y_fraction
                )
                points.append((x, y))
            if len(points) > 1:
                pygame.draw.lines(renderer.screen, color, False, points, 3)
            for point in points[:120]:
                pygame.draw.circle(renderer.screen, color, point, 2)

    def _draw_bar_chart_card(
        self,
        rect: pygame.Rect,
        title: str,
        values,
        *,
        color=GOLD,
        x_label: str | None = None,
        y_label: str | None = None,
        empty_label: str | None = None,
    ) -> None:
        x_label = self._axis("index") if x_label is None else x_label
        y_label = self._axis("value") if y_label is None else y_label
        empty_label = (
            self._tr("common", "no_recorded_data")
            if empty_label is None
            else empty_label
        )
        values = [float(value) for value in values]
        px, py, pw, ph = self._chart_header(
            rect, title, x_label=x_label, y_label=y_label
        )
        plot = pygame.Rect(px, py, pw, ph)
        renderer = self.window.renderer
        if not values:
            text_width = self._text_width(empty_label, TYPE.annotation_scale)
            self._text(
                self._fit_text(empty_label, rect.width - 16),
                plot.centerx - text_width // 2,
                plot.centery - 7,
                (150, 140, 180),
                scale=TYPE.annotation_scale,
            )
            return
        low = min(0.0, min(values))
        high = max(0.0, max(values))
        if high == low:
            high = low + 1.0
        x_ticks = ((0.0, 1), (1.0, len(values))) if len(values) > 1 else ((0.5, 1),)
        self._draw_axes(plot, y_min=low, y_max=high, x_ticks=x_ticks)
        inner_left = plot.x + 6
        inner_right = plot.right - 6
        inner_top = plot.y + 6
        inner_bottom = plot.bottom - 6
        baseline = round(
            inner_bottom - (inner_bottom - inner_top) * (0.0 - low) / (high - low)
        )
        pygame.draw.line(
            renderer.screen,
            self.CARD_BORDER,
            (inner_left, baseline),
            (inner_right, baseline),
            2,
        )
        count = len(values)
        slot = (inner_right - inner_left) / float(count)
        bar_width = max(2, int(max(2, slot - 3)))
        for index, value in enumerate(values):
            x = round(inner_left + slot * index + max(0, (slot - bar_width) / 2))
            y = round(
                inner_bottom - (inner_bottom - inner_top) * (value - low) / (high - low)
            )
            pygame.draw.rect(
                renderer.screen,
                color,
                (x, min(y, baseline), bar_width, max(1, abs(baseline - y))),
            )

    def _draw_timeline_chart_card(
        self,
        rect: pygame.Rect,
        title: str,
        events,
        *,
        color_for,
        total_steps: int,
        x_label: str | None = None,
        empty_label: str | None = None,
    ) -> None:
        x_label = self._axis("step") if x_label is None else x_label
        empty_label = (
            self._tr("common", "no_events") if empty_label is None else empty_label
        )
        px, py, pw, ph = self._chart_header(
            rect, title, x_label=x_label, y_label=self._axis("event")
        )
        plot = pygame.Rect(px, py, pw, ph)
        renderer = self.window.renderer
        events = tuple(events)
        total = max(1, int(total_steps))
        if not events:
            text_width = self._text_width(empty_label, TYPE.annotation_scale)
            self._text(
                self._fit_text(empty_label, rect.width - 16),
                plot.centerx - text_width // 2,
                plot.centery - 7,
                (150, 140, 180),
                scale=TYPE.annotation_scale,
            )
            return
        self._draw_axes(
            plot,
            y_min=0.0,
            y_max=1.0,
            x_ticks=((0.0, 0), (0.5, total / 2.0), (1.0, total)),
        )
        row_count = 4
        left = plot.x + 8
        right = plot.right - 8
        top = plot.y + 5
        bottom = plot.bottom - 5
        for event in events:
            fraction = min(1.0, max(0.0, float(event.step) / float(total)))
            x = round(left + (right - left) * fraction)
            row = int(event.step) % row_count
            y = round(top + (bottom - top) * row / float(row_count - 1))
            color = color_for(event)
            pygame.draw.line(
                renderer.screen,
                color,
                (x, max(plot.y + 2, y - 5)),
                (x, min(plot.bottom - 2, y + 5)),
                3,
            )
            pygame.draw.circle(renderer.screen, color, (x, y), 3)

    def _draw_overview_view(self) -> None:
        left_x = self.content_x
        top = TYPE.content_y
        card_gap = 2
        agent_width = 310
        training_x = left_x + agent_width + card_gap
        training_width = self.content_width - agent_width - card_gap
        status_width = 280
        generation_x = left_x + status_width + card_gap
        generation_width = self.content_width - status_width - card_gap
        agent_card = pygame.Rect(left_x, top, agent_width, 122)
        training_card = pygame.Rect(training_x, top, training_width, 122)
        status_card = pygame.Rect(left_x, top + 128, status_width, 112)
        generation_card = pygame.Rect(
            generation_x, top + 128, generation_width, 112
        )

        genome = (
            "-" if self.current_genome_key is None else str(self.current_genome_key)
        )
        fitness = (
            self._tr("common", "calculating")
            if self.current_calculating
            else self._format_float(self.current_fitness)
        )
        steps_total = str(self.current_max_steps) if self.current_max_steps else "-"
        self._draw_metric_card(
            agent_card,
            self._tr("overview", "current_agent"),
            (
                (self._tr("overview", "genome"), genome, GOLD),
                (self._tr("overview", "fitness"), fitness, GOLD),
                (
                    self._tr("overview", "progress"),
                    self._format_progress(self.current_progress),
                    GREEN,
                ),
                (self._tr("overview", "steps"), f"{self.current_timesteps}/{steps_total}", CREAM),
                (self._tr("overview", "distance"), f"{self.current_distance:.2f}", CYAN),
                (
                    self._tr("overview", "player_state"),
                    self._state_text(self.current_player_state),
                    GREEN,
                ),
            ),
        )
        generation = "-" if self.generation is None else str(self.generation)
        total = "-" if not self.total_genomes else str(self.total_genomes)
        self._draw_metric_card(
            training_card,
            self._tr("overview", "training"),
            (
                (self._tr("overview", "generation"), generation, GOLD),
                (
                    self._tr("overview", "total_generations"),
                    self._display_total_generations(),
                    CREAM,
                ),
                (self._tr("overview", "population"), total, CREAM),
                (self._tr("overview", "evaluated"), self.evaluated, CREAM),
            ),
        )
        duration = (
            self._tr("overview", "duration_steps", steps=self.current_timesteps)
            if self.current_timesteps
            else "-"
        )
        self._draw_metric_card(
            status_card,
            self._tr("overview", "episode_status"),
            (
                (
                    self._tr("overview", "status"),
                    self._tr("common", "dead") if self.current_died else self._tr("common", "alive"),
                    RED if self.current_died else GREEN,
                ),
                (
                    self._tr("overview", "completed"),
                    self._bool_text(self.current_completed),
                    GREEN if self.current_completed else CREAM,
                ),
                (self._tr("overview", "duration"), duration, CREAM),
            ),
        )
        completion = (
            f"{self.completed} ({self._format_progress(self._completion_rate())})"
        )
        self._draw_metric_card(
            generation_card,
            self._tr("overview", "generation_statistics"),
            (
                (
                    self._tr("overview", "best_fitness"),
                    self._format_float(self.best_fitness),
                    GOLD,
                ),
                (
                    self._tr("overview", "mean_fitness"),
                    self._format_float(self.mean_fitness),
                    CYAN,
                ),
                (
                    self._tr("overview", "best_progress"),
                    self._format_progress(self.best_progress),
                    GREEN,
                ),
                (self._tr("overview", "completion"), completion, GREEN),
                (self._tr("overview", "species_count"), self.species_count, CREAM),
            ),
        )
        chart_y = top + 128 + 112 + 6
        chart_height = max(72, self.content_bottom - chart_y)
        generations = [item.generation for item in self.history]
        self._draw_line_chart_card(
            pygame.Rect(left_x, chart_y, self.content_width, chart_height),
            self._tr("overview", "history_chart"),
            (
                (
                    [item.best_fitness for item in self.history],
                    GOLD,
                    self._tr("overview", "legend_best"),
                ),
                (
                    [item.mean_fitness for item in self.history],
                    CYAN,
                    self._tr("overview", "legend_mean"),
                ),
                (
                    [item.best_progress * 100.0 for item in self.history],
                    GREEN,
                    self._tr("overview", "legend_progress"),
                ),
            ),
            x_values=generations if generations else None,
            x_label=self._axis("gen"),
            y_label=self._axis("value"),
        )

    def _draw_fitness_view(self) -> None:
        last = self.generation_stats
        previous = self.history[-2] if len(self.history) > 1 else None
        improvement = (
            last.best_fitness - previous.best_fitness
            if last is not None and previous is not None
            else None
        )
        summary = pygame.Rect(self.content_x, TYPE.content_y, self.content_width, 96)
        self._draw_metric_card(
            summary,
            self._tr("fitness", "summary"),
            (
                (
                    self._tr("fitness", "generation"),
                    "-" if self.generation is None else self.generation,
                    CREAM,
                ),
                (
                    self._tr("fitness", "best"),
                    self._format_float(None if last is None else last.best_fitness),
                    GOLD,
                ),
                (
                    self._tr("fitness", "mean"),
                    self._format_float(None if last is None else last.mean_fitness),
                    CYAN,
                ),
                (
                    self._tr("fitness", "minimum"),
                    self._format_float(None if last is None else last.min_fitness),
                    CREAM,
                ),
            ),
        )
        trends = pygame.Rect(self.content_x, TYPE.content_y + 102, self.content_width, 78)
        self._draw_metric_card(
            trends,
            self._tr("fitness", "trends"),
            (
                (
                    self._tr("fitness", "std_dev"),
                    self._format_float(getattr(last, "fitness_stddev", None)),
                    CREAM,
                ),
                (
                    self._tr("fitness", "improvement"),
                    self._format_float(improvement),
                    GREEN if improvement is not None and improvement > 0 else CREAM,
                ),
                (
                    self._tr("fitness", "completion_rate"),
                    self._format_progress(self._completion_rate()),
                    GREEN,
                ),
            ),
        )
        chart_y = TYPE.content_y + 186
        generations = [item.generation for item in self.history]
        self._draw_line_chart_card(
            pygame.Rect(
                self.content_x,
                chart_y,
                self.content_width,
                max(72, self.content_bottom - chart_y),
            ),
            self._tr("fitness", "chart_title"),
            (
                (
                    [item.best_fitness for item in self.history],
                    GOLD,
                    self._tr("fitness", "legend_best"),
                ),
                (
                    [item.mean_fitness for item in self.history],
                    CYAN,
                    self._tr("fitness", "legend_mean"),
                ),
                (
                    [item.min_fitness for item in self.history],
                    RED,
                    self._tr("fitness", "legend_min"),
                ),
            ),
            x_values=generations if generations else None,
            x_label=self._axis("gen"),
            y_label=self._axis("fitness"),
        )

    def _draw_species_view(self) -> None:
        analytics = self._latest_analytics()
        species = analytics.species if analytics is not None else None
        summary = pygame.Rect(self.content_x, TYPE.content_y, self.content_width, 112)
        self._draw_metric_card(
            summary,
            self._tr("species", "summary"),
            (
                (self._tr("species", "species_count"), self.species_count, GOLD),
                (
                    self._tr("species", "largest"),
                    "-" if species is None or species.largest_size is None else species.largest_size,
                    CREAM,
                ),
                (
                    self._tr("species", "smallest"),
                    "-" if species is None or species.smallest_size is None else species.smallest_size,
                    CREAM,
                ),
                (
                    self._tr("species", "average_size"),
                    self._format_float(None if species is None else species.average_size),
                    CYAN,
                ),
                (
                    self._tr("species", "appearing_disappeared"),
                    "-" if species is None else f"{species.new_species_count}/{species.disappeared_species_count}",
                    GREEN,
                ),
            ),
        )
        latest_height = 158
        latest_y = self.content_bottom - latest_height
        chart_y = TYPE.content_y + 118
        chart_height = max(72, latest_y - chart_y - 6)
        generations = [item.generation for item in self.history]
        self._draw_line_chart_card(
            pygame.Rect(self.content_x, chart_y, self.content_width, chart_height),
            self._tr("species", "chart_title"),
            (
                (
                    [item.species_count for item in self.history],
                    GOLD,
                    self._tr("species", "legend_species"),
                ),
            ),
            x_values=generations if generations else None,
            x_label=self._axis("gen"),
            y_label=self._axis("species"),
        )
        latest = pygame.Rect(self.content_x, latest_y, self.content_width, latest_height)
        if species is None or not species.species:
            left, right, content_y = self._draw_card(
                latest, self._tr("species", "latest")
            )
            self._text(
                self._tr("common", "no_species_analytics"),
                left,
                content_y + 2,
                CYAN,
                scale=TYPE.annotation_scale,
            )
            return
        left, right, content_y = self._draw_card(
            latest, self._tr("species", "latest")
        )
        row_y = content_y + 2
        for item in species.species[:8]:
            text = " ".join(
                (
                    self._tr("species", "row_id", id=item.id),
                    self._tr("species", "row_size", value=item.population_size),
                    self._tr(
                        "species",
                        "row_best",
                        value=self._format_float(item.best_fitness),
                    ),
                    self._tr(
                        "species",
                        "row_age",
                        value=self._empty_dash(item.age_generations),
                    ),
                    self._tr(
                        "species",
                        "row_stagnation",
                        value=self._empty_dash(item.stagnation_generations),
                    ),
                )
            )
            self._metric_text(
                self._fit_text(text, right - left),
                left,
                row_y,
                label_color=CREAM,
                value_color=GOLD,
            )
            row_y += 16

    def _draw_diversity_view(self) -> None:
        analytics = self._latest_analytics()
        complexity = analytics.complexity if analytics is not None else None
        diversity = analytics.diversity if analytics is not None else None
        col_gap = 6
        card_width = (self.content_width - col_gap) // 2
        left_rect = pygame.Rect(self.content_x, TYPE.content_y, card_width, 96)
        right_rect = pygame.Rect(
            self.content_x + card_width + col_gap,
            TYPE.content_y,
            card_width,
            96,
        )
        self._draw_metric_card(
            left_rect,
            self._tr("diversity", "complexity_summary"),
            (
                (
                    self._tr("diversity", "avg_nodes"),
                    self._format_float(None if complexity is None else complexity.average_node_count),
                    GOLD,
                ),
                (
                    self._tr("diversity", "avg_connections"),
                    self._format_float(None if complexity is None else complexity.average_connection_count),
                    CYAN,
                ),
                (
                    self._tr("diversity", "node_range"),
                    f"{self._empty_dash(None if complexity is None else complexity.minimum_node_count)}-"
                    f"{self._empty_dash(None if complexity is None else complexity.maximum_node_count)}",
                    CREAM,
                ),
                (
                    self._tr("diversity", "connection_range"),
                    f"{self._empty_dash(None if complexity is None else complexity.minimum_connection_count)}-"
                    f"{self._empty_dash(None if complexity is None else complexity.maximum_connection_count)}",
                    CREAM,
                ),
            ),
        )
        self._draw_metric_card(
            right_rect,
            self._tr("diversity", "structural_diversity"),
            (
                (
                    self._tr("diversity", "distinct_structures"),
                    self._empty_dash(None if diversity is None else diversity.distinct_structure_count),
                    GREEN,
                ),
                (
                    self._tr("diversity", "structure_ratio"),
                    self._format_float(None if diversity is None else diversity.structure_diversity_ratio),
                    CYAN,
                ),
                (
                    self._tr("diversity", "species_entropy"),
                    self._format_float(None if diversity is None else diversity.species_size_entropy),
                    CREAM,
                ),
            ),
        )
        warning_height = 112
        warning_y = self.content_bottom - warning_height
        chart_y = TYPE.content_y + 102
        chart_height = max(72, warning_y - chart_y - 6)
        generations = [item.generation for item in self.history]
        self._draw_line_chart_card(
            pygame.Rect(self.content_x, chart_y, self.content_width, chart_height),
            self._tr("diversity", "chart_title"),
            (
                (
                    [self._metric(item, "avg_node_count") for item in self.history],
                    GOLD,
                    self._tr("diversity", "legend_nodes"),
                ),
                (
                    [self._metric(item, "avg_connection_count") for item in self.history],
                    CYAN,
                    self._tr("diversity", "legend_connections"),
                ),
            ),
            x_values=generations if generations else None,
            x_label=self._axis("gen"),
            y_label=self._axis("avg_complexity"),
        )
        warning_rect = pygame.Rect(
            self.content_x, warning_y, self.content_width, warning_height
        )
        left, right, content_y = self._draw_card(
            warning_rect, self._tr("diversity", "stagnation")
        )
        warnings = self._stagnation_warnings(analytics)
        if not warnings:
            self._text(
                self._tr("common", "no_analytics_warnings"),
                left,
                content_y + 2,
                GREEN,
                scale=TYPE.annotation_scale,
            )
            return
        lines = self._wrap_pixels(
            " ".join(warnings), right - left, TYPE.annotation_scale
        )
        y = content_y + 2
        for line in lines:
            if y > warning_rect.bottom - 16:
                break
            self._text(line, left, y, GOLD, scale=TYPE.annotation_scale)
            y += 15

    def _draw_experiments_view(self) -> None:
        record = self.experiment_record
        if not record:
            card = pygame.Rect(self.content_x, TYPE.content_y, self.content_width, 110)
            left, right, content_y = self._draw_card(
                card, self._tr("experiments", "metadata_card")
            )
            self._text(
                self._tr("common", "no_experiment_metadata"),
                left,
                content_y + 2,
                CYAN,
                scale=TYPE.annotation_scale,
            )
            self._text(
                self._tr("common", "legacy_training_session"),
                left,
                content_y + 20,
                CREAM,
                scale=TYPE.annotation_scale,
            )
            return
        top = TYPE.content_y
        identity = pygame.Rect(self.content_x, top, self.content_width, 92)
        self._draw_metric_card(
            identity,
            self._tr("experiments", "identity_card"),
            (
                (self._tr("experiments", "id"), record.get("id") or "-", GOLD),
                (self._tr("experiments", "name"), record.get("name") or "-", CREAM),
                (
                    self._tr("experiments", "status"),
                    self._status_text(record.get("status")),
                    GREEN,
                ),
                (
                    self._tr("experiments", "generations"),
                    self._value(record.get("generations_executed")),
                    CREAM,
                ),
            ),
        )
        results = pygame.Rect(self.content_x, top + 98, self.content_width, 124)
        self._draw_metric_card(
            results,
            self._tr("experiments", "results_card"),
            (
                (
                    self._tr("experiments", "best_fitness"),
                    self._format_float(record.get("best_fitness")),
                    GOLD,
                ),
                (
                    self._tr("experiments", "best_progress"),
                    self._format_progress(record.get("best_progress")),
                    GREEN,
                ),
                (
                    self._tr("experiments", "training_seed"),
                    self._value(record.get("seed")),
                    CREAM,
                ),
                (
                    self._tr("experiments", "env_seed"),
                    self._value(record.get("env_seed")),
                    CREAM,
                ),
                (
                    self._tr("experiments", "max_steps"),
                    self._value(record.get("max_steps")),
                    CREAM,
                ),
                (
                    self._tr("experiments", "population"),
                    self._value((record.get("training_config") or {}).get("population_size")),
                    CREAM,
                ),
            ),
        )
        storage_y = top + 98 + 130
        storage = pygame.Rect(
            self.content_x,
            storage_y,
            self.content_width,
            max(86, self.content_bottom - storage_y),
        )
        left, right, content_y = self._draw_card(
            storage, self._tr("experiments", "storage_card")
        )
        rows = (
            (
                self._tr("experiments", "config"),
                record.get("neat_config_fingerprint") or "-",
                CYAN,
            ),
            (
                self._tr("experiments", "checkpoint"),
                record.get("latest_checkpoint") or "-",
                CYAN,
            ),
            (
                self._tr("experiments", "directory"),
                record.get("checkpoint_dir") or "-",
                CREAM,
            ),
        )
        y = content_y + 2
        inner_width = right - left
        for label, rendered, color in rows:
            lines = self._wrap_pixels(
                f"{label}: {rendered}",
                inner_width,
                TYPE.annotation_scale,
            )
            for index, line in enumerate(lines):
                if y > storage.bottom - 20:
                    return
                if index == 0 and ": " in line:
                    self._metric_text(
                        line,
                        left,
                        y,
                        label_color=CREAM,
                        value_color=color,
                    )
                else:
                    self._text(line, left, y, color, scale=TYPE.annotation_scale)
                y += 16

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

    def _value(self, value, digits: int = 4) -> str:
        if value is None:
            return "-"
        if isinstance(value, bool):
            return self._bool_text(value)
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
                self._tr("common", "no_history"),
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
                (
                    [item.best_fitness for item in self.history],
                    GOLD,
                    self._tr("overview", "legend_best"),
                ),
                (
                    [item.mean_fitness for item in self.history],
                    CYAN,
                    self._tr("overview", "legend_mean"),
                ),
                (
                    [item.best_progress * 100.0 for item in self.history],
                    GREEN,
                    self._tr("overview", "legend_progress"),
                ),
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
                self._tr("common", "no_events"),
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
        empty_label: str | None = None,
    ) -> None:
        empty_label = (
            self._tr("common", "no_recorded_data")
            if empty_label is None
            else empty_label
        )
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
        empty_label: str | None = None,
    ) -> None:
        empty_label = (
            self._tr("common", "no_recorded_data")
            if empty_label is None
            else empty_label
        )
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
                self._tr("common", "no_behavior_episode"),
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
            self._tr("behavior_header", "episode", label=cache["label"]),
            self.content_width,
        )
        self._text(label, self.content_x, TYPE.content_y, CREAM, scale=TYPE.label_scale)
        behavior = self.loaded_behavior
        steps_text = self._tr(
            "behavior_header",
            "steps_seed_done",
            steps=behavior.timesteps,
            seed=self._empty_dash(behavior.seed),
            done=self._bool_text(behavior.completed),
        )
        self._text(
            self._fit_text(steps_text, self.content_width),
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
        metrics_rect = pygame.Rect(self.content_x, y, self.content_width, 142)
        self._draw_metric_card(
            metrics_rect,
            self._tr("movement", "metrics_card"),
            (
                (
                    self._tr("movement", "total_displacement"),
                    self._value(movement.total_horizontal_displacement),
                    GOLD,
                ),
                (
                    self._tr("movement", "total_distance"),
                    self._value(movement.total_distance_traveled),
                    CYAN,
                ),
                (
                    self._tr("movement", "avg_velocity"),
                    self._value(movement.average_horizontal_velocity),
                    GOLD,
                ),
                (
                    self._tr("movement", "max_velocity"),
                    self._value(movement.maximum_horizontal_velocity),
                    GOLD,
                ),
                (
                    (
                        self._tr("movement", "moving_steps"),
                        movement.time_moving,
                        GREEN,
                    ),
                    (
                        self._tr("movement", "idle_steps"),
                        movement.time_idle,
                        CYAN,
                    ),
                ),
                (
                    self._tr("movement", "backward_steps"),
                    movement.time_moving_backward,
                    RED,
                ),
                (
                    self._tr("movement", "efficiency"),
                    self._value(movement.movement_efficiency),
                    GREEN,
                ),
            ),
        )
        chart_y = y + 148
        chart_height = 126
        half = (self.content_width - 6) // 2
        position_points = cache["position_series"]
        velocity_points = cache["velocity_series"]
        self._draw_line_chart_card(
            pygame.Rect(self.content_x, chart_y, half, chart_height),
            self._tr("movement", "position_chart"),
            (([point[1] for point in position_points], GOLD, ""),),
            x_values=[point[0] for point in position_points] or None,
            x_label=self._axis("step"),
            y_label=self._axis("position"),
            empty_label=self._tr("common", "no_movement_samples"),
        )
        self._draw_line_chart_card(
            pygame.Rect(
                self.content_x + half + 6,
                chart_y,
                half,
                chart_height,
            ),
            self._tr("movement", "velocity_chart"),
            (([point[1] for point in velocity_points], CYAN, ""),),
            x_values=[point[0] for point in velocity_points] or None,
            x_label=self._axis("step"),
            y_label=self._axis("velocity"),
            empty_label=self._tr("common", "no_movement_samples"),
        )
        chart_y += chart_height + 6
        direction_height = max(72, self.content_bottom - chart_y)
        self._draw_direction_chart_card(
            pygame.Rect(
                self.content_x,
                chart_y,
                self.content_width,
                direction_height,
            ),
            movement,
            cache["movement_timeline"],
        )

    def _draw_direction_chart_card(
        self, rect: pygame.Rect, movement, events
    ) -> None:
        left, right, _ = self._draw_card(rect, None)
        inner_width = right - left
        title = self._tr("movement", "direction_chart")
        summary = self._tr(
            "movement",
            "summary",
            moving=movement.time_moving,
            idle=movement.time_idle,
            backward=movement.time_moving_backward,
        )
        title_width = self._text_width(title, TYPE.heading_scale)
        summary_width = self._text_width(summary, TYPE.annotation_scale)
        self._text(title, left, rect.y + 5, CYAN, scale=TYPE.heading_scale)
        same_line = title_width + summary_width + 12 <= inner_width
        if same_line:
            self._text(
                summary,
                right - summary_width,
                rect.y + 5,
                CREAM,
                scale=TYPE.annotation_scale,
            )
            plot_y = rect.y + 26
        else:
            self._text(
                self._fit_text(summary, inner_width, TYPE.annotation_scale),
                left,
                rect.y + 22,
                CREAM,
                scale=TYPE.annotation_scale,
            )
            plot_y = rect.y + 43
        plot = pygame.Rect(
            rect.x + 64,
            plot_y,
            rect.width - 76,
            max(18, rect.bottom - plot_y - 22),
        )
        renderer = self.window.renderer
        pygame.draw.rect(renderer.screen, (14, 11, 26), plot)
        pygame.draw.rect(renderer.screen, self.CARD_BORDER, plot, 1)
        events = tuple(events)
        total = max(1, int(self.loaded_behavior.timesteps))
        if not events:
            empty = self._tr("common", "no_movement_samples")
            text_width = self._text_width(empty, TYPE.annotation_scale)
            self._text(
                self._fit_text(empty, rect.width - 16),
                plot.centerx - text_width // 2,
                plot.centery - 7,
                (150, 140, 180),
                scale=TYPE.annotation_scale,
            )
            return
        row_labels = tuple(self._tr("movement", "direction_rows").split(","))
        self._draw_axes(
            plot,
            y_min=0.0,
            y_max=2.0,
            x_ticks=((0.0, 0), (0.5, total / 2.0), (1.0, total)),
            y_labels=row_labels,
        )
        direction_colors = {"right": GREEN, "idle": CYAN, "left": RED}
        rows = {"right": 0, "idle": 1, "left": 2}
        left_plot = plot.x + 8
        right_plot = plot.right - 8
        for event in events:
            fraction = min(1.0, max(0.0, float(event.step) / float(total)))
            x = round(left_plot + (right_plot - left_plot) * fraction)
            row = rows.get(event.direction, 1)
            y_pos = round(plot.bottom - 4 - (plot.height - 8) * row / 2.0)
            color = direction_colors.get(event.direction, CREAM)
            pygame.draw.line(
                renderer.screen,
                color,
                (x, max(plot.y + 2, y_pos - 4)),
                (x, min(plot.bottom - 2, y_pos + 4)),
                3,
            )

    def _draw_jumps_view(self) -> None:
        cache = self._behavior_cache_or_placeholder()
        y = self._draw_behavior_header(cache)
        if cache is None:
            return
        jumps = self.loaded_behavior.jumps
        metrics_rect = pygame.Rect(self.content_x, y, self.content_width, 174)
        self._draw_metric_card(
            metrics_rect,
            self._tr("jumps", "metrics_card"),
            (
                (
                    (
                        self._tr("jumps", "total"),
                        jumps.jumps,
                        GREEN,
                    ),
                    (
                        self._tr("jumps", "releases"),
                        jumps.jump_releases,
                        CREAM,
                    ),
                ),
                (
                    self._tr("jumps", "landed"),
                    jumps.landed_jumps,
                    GREEN,
                ),
                (
                    self._tr("jumps", "unlanded"),
                    jumps.unlanded_jumps,
                    RED,
                ),
                (
                    self._tr("jumps", "avg_duration"),
                    self._value(jumps.average_jump_duration),
                    GOLD,
                ),
                (
                    self._tr("jumps", "max_duration"),
                    self._value(jumps.maximum_jump_duration),
                    GOLD,
                ),
                (
                    self._tr("jumps", "avg_displacement"),
                    self._value(jumps.average_horizontal_displacement_per_jump),
                    CYAN,
                ),
                (
                    self._tr("jumps", "frequency"),
                    self._value(jumps.jump_frequency),
                    CYAN,
                ),
                (
                    self._tr("jumps", "outcomes"),
                    self._tr(
                        "jumps",
                        "outcomes_value",
                        landed=jumps.landed_jumps,
                        unlanded=jumps.unlanded_jumps,
                        death=jumps.jumps_ending_in_death,
                    ),
                    CREAM,
                ),
            ),
        )
        chart_y = y + 180
        self._draw_timeline_chart_card(
            pygame.Rect(self.content_x, chart_y, self.content_width, 80),
            self._tr("jumps", "timeline"),
            cache["jump_timeline"],
            color_for=lambda event: GOLD if event.kind == "jump_landing" else CYAN,
            total_steps=self.loaded_behavior.timesteps,
            x_label=self._axis("step"),
        )
        dist_y = chart_y + 86
        half = (self.content_width - 6) // 2
        dist_height = max(72, self.content_bottom - dist_y)
        self._draw_bar_chart_card(
            pygame.Rect(self.content_x, dist_y, half, dist_height),
            self._tr("jumps", "duration_distribution"),
            [point[1] for point in cache["jump_durations"]],
            color=GREEN,
            x_label=self._axis("jump"),
            y_label=self._axis("steps"),
            empty_label=self._tr("common", "no_landed_jump_durations"),
        )
        self._draw_bar_chart_card(
            pygame.Rect(
                self.content_x + half + 6,
                dist_y,
                half,
                dist_height,
            ),
            self._tr("jumps", "displacement_distribution"),
            [point[1] for point in cache["jump_displacements"]],
            color=CYAN,
            x_label=self._axis("jump"),
            y_label=self._axis("distance"),
            empty_label=self._tr("common", "no_landed_jump_displacements"),
        )

    def _draw_obstacles_view(self) -> None:
        cache = self._behavior_cache_or_placeholder()
        y = self._draw_behavior_header(cache)
        if cache is None:
            return
        metrics = self.loaded_behavior.obstacles
        metrics_rect = pygame.Rect(self.content_x, y, self.content_width, 142)
        self._draw_metric_card(
            metrics_rect,
            self._tr("obstacles", "outcomes_card"),
            (
                (
                    self._tr("obstacles", "encounters"),
                    metrics.encounters,
                    GOLD,
                ),
                (
                    (
                        self._tr("obstacles", "passed"),
                        metrics.passed,
                        GREEN,
                    ),
                    (
                        self._tr("obstacles", "collisions"),
                        metrics.collisions,
                        RED,
                    ),
                ),
                (
                    (
                        self._tr("obstacles", "unresolved"),
                        metrics.unresolved,
                        CYAN,
                    ),
                    (
                        self._tr("obstacles", "pass_rate"),
                        self._value(metrics.pass_rate),
                        GREEN,
                    ),
                ),
                (
                    self._tr("obstacles", "collision_rate"),
                    self._value(metrics.collision_rate),
                    RED,
                ),
                (
                    self._tr("obstacles", "min_distance"),
                    self._value(metrics.minimum_encounter_distance),
                    GOLD,
                ),
                (
                    self._tr("obstacles", "avg_distance"),
                    self._value(metrics.average_encounter_distance),
                    CYAN,
                ),
                (
                    self._tr("obstacles", "max_distance"),
                    self._value(metrics.maximum_encounter_distance),
                    GOLD,
                ),
            ),
        )
        chart_y = y + 148
        self._draw_timeline_chart_card(
            pygame.Rect(self.content_x, chart_y, self.content_width, 80),
            self._tr("obstacles", "timeline"),
            cache["obstacle_timeline"],
            color_for=lambda event: {
                "passed": GREEN,
                "collided": RED,
                "unresolved": CYAN,
            }.get(event.outcome, CREAM),
            total_steps=self.loaded_behavior.timesteps,
            x_label=self._axis("step"),
        )
        dist_y = chart_y + 86
        note_y = self.content_bottom - 17
        self._draw_bar_chart_card(
            pygame.Rect(
                self.content_x,
                dist_y,
                self.content_width,
                max(60, note_y - 6 - dist_y),
            ),
            self._tr("obstacles", "distance_distribution"),
            [point[1] for point in cache["obstacle_distances"]],
            color=GOLD,
            x_label=self._axis("encounter"),
            y_label=self._axis("distance"),
            empty_label=self._tr("common", "no_obstacle_encounters"),
        )
        self._text(
            self._fit_text(
                self._tr("common", "unavailable_rates_note"),
                self.content_width,
            ),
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
        metrics_rect = pygame.Rect(self.content_x, y, self.content_width, 142)
        self._draw_metric_card(
            metrics_rect,
            self._tr("enemies", "metrics_card"),
            (
                (
                    (
                        self._tr("enemies", "encounters"),
                        metrics.encounters,
                        GOLD,
                    ),
                    (
                        self._tr("enemies", "confirmed_collisions"),
                        metrics.confirmed_collisions,
                        RED,
                    ),
                ),
                (
                    self._tr("enemies", "stomps"),
                    metrics.stomps,
                    GREEN,
                ),
                (
                    (
                        self._tr("enemies", "damage"),
                        metrics.damage_collisions,
                        RED,
                    ),
                    (
                        self._tr("enemies", "no_collision"),
                        metrics.no_collision_encounters,
                        CYAN,
                    ),
                ),
                (
                    (
                        self._tr("enemies", "other"),
                        metrics.other_interactions,
                        CREAM,
                    ),
                    (
                        self._tr("enemies", "unresolved"),
                        metrics.unresolved,
                        CYAN,
                    ),
                ),
                (
                    self._tr("enemies", "min_distance"),
                    self._unavailable_or(metrics.minimum_encounter_distance),
                    GOLD,
                ),
                (
                    self._tr("enemies", "avg_distance"),
                    self._unavailable_or(metrics.average_encounter_distance),
                    CYAN,
                ),
                (
                    self._tr("enemies", "confirmed_avoidances"),
                    self._unavailable_or(metrics.confirmed_avoidances),
                    GREEN,
                ),
            ),
        )
        note_y = y + 148
        self._text(
            self._fit_text(
                self._tr("common", "no_collision_not_avoidance"),
                self.content_width,
            ),
            self.content_x,
            note_y,
            CYAN,
            scale=TYPE.annotation_scale,
        )
        chart_y = note_y + 20
        self._draw_timeline_chart_card(
            pygame.Rect(self.content_x, chart_y, self.content_width, 80),
            self._tr("enemies", "timeline"),
            cache["enemy_timeline"],
            color_for=lambda event: {
                "stomp": GREEN,
                "damage": RED,
                "no_collision": CYAN,
                "other_interaction": CREAM,
                "unresolved": (150, 140, 180),
            }.get(event.outcome, CREAM),
            total_steps=self.loaded_behavior.timesteps,
            x_label=self._axis("step"),
        )
        dist_y = chart_y + 86
        self._draw_bar_chart_card(
            pygame.Rect(
                self.content_x,
                dist_y,
                self.content_width,
                max(60, self.content_bottom - dist_y),
            ),
            self._tr("enemies", "distance_distribution"),
            [point[1] for point in cache["enemy_distances"]],
            color=CYAN,
            x_label=self._axis("encounter"),
            y_label=self._axis("distance"),
            empty_label=self._tr("common", "no_enemy_encounters"),
        )

    def _draw_behavior_view(self) -> None:
        cache = self._behavior_cache_or_placeholder()
        y = self._draw_behavior_header(cache)
        if cache is None:
            return
        patterns = cache["patterns"]
        counts = Counter(pattern.identifier for pattern in patterns)
        card = pygame.Rect(
            self.content_x,
            y,
            self.content_width,
            max(72, self.content_bottom - y),
        )
        left, right, content_y = self._draw_card(
            card, self._tr("behavior", "card")
        )
        inner_width = right - left
        summary = self._tr(
            "behavior",
            "summary",
            detected=len(patterns),
            observed=len(counts),
        )
        self._text(
            self._fit_text(summary, inner_width),
            left,
            content_y + 2,
            GOLD,
            scale=TYPE.annotation_scale,
        )
        row_y = content_y + 20
        for identifier in PATTERN_IDS:
            if row_y > card.bottom - 20:
                break
            count = counts.get(identifier, 0)
            if count == 0:
                self._text(
                    self._fit_text(
                        self._tr("behavior", "not_detected", identifier=identifier),
                        inner_width,
                    ),
                    left,
                    row_y,
                    CREAM,
                    scale=TYPE.label_scale,
                )
                row_y += TYPE.row_height
                continue
            occurrences = [
                pattern
                for pattern in patterns
                if pattern.identifier == identifier
            ]
            first = occurrences[0]
            detected = self._tr(
                "behavior",
                "detected",
                identifier=identifier,
                count=count,
                start=self._empty_dash(first.start_step),
                end=self._empty_dash(first.end_step),
            )
            self._text(
                self._fit_text(detected, inner_width),
                left,
                row_y,
                GREEN,
                scale=TYPE.label_scale,
            )
            row_y += TYPE.row_height
            for line in self._wrap_pixels(
                self._pattern_explanation(first),
                inner_width,
                TYPE.annotation_scale,
            )[:2]:
                if row_y > card.bottom - 36:
                    break
                self._text(line, left, row_y, CREAM, scale=TYPE.annotation_scale)
                row_y += TYPE.text_step
            metrics_text = self._tr(
                "behavior",
                "supporting_metrics",
                metrics=", ".join(
                    f"{key}={self._value(value, 2)}"
                    for key, value in sorted(first.metrics.items())
                ),
            )
            if row_y <= card.bottom - 20:
                self._text(
                    self._clip_text(
                        metrics_text, inner_width, TYPE.annotation_scale
                    ),
                    left,
                    row_y,
                    CYAN,
                    scale=TYPE.annotation_scale,
                )
                row_y += TYPE.text_step + 2
            if count > 1 and row_y <= card.bottom - 20:
                self._text(
                    self._clip_text(
                        self._tr(
                            "behavior",
                            "more_occurrences",
                            remaining=count - 1,
                        ),
                        inner_width,
                        TYPE.annotation_scale,
                    ),
                    left,
                    row_y,
                    CYAN,
                    scale=TYPE.annotation_scale,
                )
                row_y += TYPE.text_step + 2

    _COMPARISON_VIEW_FIELDS = (
        "fitness",
        "progress",
        "completed",
        "total_distance",
        "movement_efficiency",
        "idle_fraction",
        "backward_steps",
        "jump_count",
        "landed_jump_fraction",
        "obstacle_encounters",
        "obstacle_pass_rate",
        "obstacle_collision_rate",
        "enemy_encounters",
        "enemy_confirmed_collisions",
        "patterns",
        "pattern_counts",
    )

    def _draw_comparison_view(self) -> None:
        comparison = self.comparison
        if comparison is None and self.comparison_entries:
            comparison = compare_episode_behaviors(self.comparison_entries)
        table_rect = pygame.Rect(self.content_x, TYPE.content_y, self.content_width, 306)
        left, right, content_y = self._draw_card(
            table_rect, self._tr("comparison", "card")
        )
        left = table_rect.x + 4
        right = table_rect.right - 4
        if comparison is None:
            self._text(
                self._fit_text(
                    self._tr("comparison", "no_episodes"),
                    right - left,
                ),
                left,
                content_y + 4,
                CYAN,
                scale=TYPE.annotation_scale,
            )
            self._text(
                self._fit_text(
                    self._tr("comparison", "select_hint"),
                    right - left,
                ),
                left,
                content_y + 22,
                CREAM,
                scale=TYPE.annotation_scale,
            )
            self._text(
                self._fit_text(
                    self._tr("comparison", "compare_hint"),
                    right - left,
                ),
                left,
                content_y + 38,
                CREAM,
                scale=TYPE.annotation_scale,
            )
            return
        episodes_all = comparison["episodes"]
        episodes = episodes_all[:2]
        if len(episodes_all) > len(episodes):
            self._right_text(
                self._tr(
                    "comparison",
                    "showing",
                    total=len(episodes_all),
                ),
                content_y + 2,
                CYAN,
                TYPE.annotation_scale,
            )
        label_width = 266
        value_x = left + label_width
        col_width = (right - value_x) // max(1, len(episodes))
        header_y = content_y + 20
        self._text(
            self._tr("comparison", "metric_column"),
            left,
            header_y,
            GOLD,
            scale=TYPE.annotation_scale,
        )
        for index, episode in enumerate(episodes):
            x = value_x + index * col_width
            name = str(episode.get("label") or "episode")[:10]
            header = self._fit_text(
                self._tr(
                    "comparison",
                    "episode_header",
                    index=index + 1,
                    name=name,
                ),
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
        y = header_y + 17
        for key in self._COMPARISON_VIEW_FIELDS:
            label = self._tr("comparison_fields", key)
            self._text(
                self._fit_text(label, label_width, TYPE.annotation_scale),
                left,
                y,
                GOLD,
                scale=TYPE.annotation_scale,
            )
            for index, episode in enumerate(episodes):
                value = self._comparison_cell(episode.get(key))
                cell = self._fit_text(
                    value, col_width - 4, TYPE.annotation_scale
                )
                x = value_x + index * col_width
                self._text(
                    cell,
                    x,
                    y,
                    CREAM if value != "-" else (150, 140, 180),
                    scale=TYPE.annotation_scale,
                )
            y += 15
        warnings = self._localized_comparison_warnings(
            comparison.get("warnings") or []
        )
        warning_rect = pygame.Rect(
            self.content_x,
            table_rect.bottom + 6,
            self.content_width,
            max(56, self.content_bottom - table_rect.bottom - 6),
        )
        wleft, wright, wy = self._draw_card(
            warning_rect, self._tr("common", "compatibility_warnings")
        )
        if warnings:
            y = wy + 2
            for warning in warnings[:5]:
                if y + 14 > warning_rect.bottom:
                    break
                line = self._clip_text(
                    str(warning), wright - wleft, TYPE.annotation_scale
                )
                self._text(line, wleft, y, RED, scale=TYPE.annotation_scale)
                y += 14
        else:
            self._text(
                self._tr("common", "no_compatibility_warnings"),
                wleft,
                wy + 2,
                GREEN,
                scale=TYPE.annotation_scale,
            )

    def _comparison_cell(self, value) -> str:
        if value is None:
            return "-"
        if isinstance(value, bool):
            return self._bool_text(value)
        if isinstance(value, float):
            return f"{value:.3f}"
        if isinstance(value, dict):
            return ",".join(f"{key}:{item}" for key, item in value.items()) or "-"
        if isinstance(value, (tuple, list)):
            return ",".join(str(item) for item in value) or "-"
        return str(value)

    def _draw_replay_panel(self) -> None:
        self._text(
            self._tr("replay", "title"),
            self.content_x,
            self.panel_rect.y + 4,
            GOLD,
            scale=TYPE.title_scale,
        )
        replay = self.replay
        if replay is None:
            self._text(
                self._tr("common", "no_replay_loaded"),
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
                self._tr("common", "press_r_return"),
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
            label = self._tr("common", "selected_episode")
        self._text(
            self._fit_text(
                self._tr("replay", "episode", label=label),
                self.content_width,
            ),
            self.content_x,
            TYPE.content_y,
            CREAM,
            scale=TYPE.label_scale,
        )
        snap = replay.snapshot()
        status = (
            self._tr("replay", "status_playing")
            if replay.playing
            else self._tr("replay", "status_paused")
        )
        status_line = self._tr(
            "replay",
            "step_progress",
            step=snap["step"],
            total=snap["total_steps"],
            progress=self._format_progress(snap["progress"]),
        )
        self._text(
            self._fit_text(status_line, self.content_width),
            self.content_x,
            TYPE.content_y + TYPE.row_height,
            CYAN,
            scale=TYPE.annotation_scale,
        )
        self._text(
            self._tr(
                "replay",
                "status_speed",
                status=status,
                speed=f"{replay.speed:g}",
            ),
            self.content_x,
            TYPE.content_y + TYPE.row_height * 2,
            GREEN if replay.playing else GOLD,
            scale=TYPE.annotation_scale,
        )
        position = snap["position"]
        position_y = TYPE.content_y + TYPE.row_height * 3
        if position is None:
            self._text(
                self._fit_text(
                    self._tr(
                        "replay",
                        "position_unavailable",
                        step=snap["step"],
                    ),
                    self.content_width,
                ),
                self.content_x,
                position_y,
                RED,
                scale=TYPE.annotation_scale,
            )
        else:
            self._text(
                self._fit_text(
                    self._tr(
                        "replay",
                        "position_line",
                        x=f"{position['x']:.2f}",
                        y=f"{position['y']:.2f}",
                        direction=self._direction_text(position["direction"]),
                        grounded=self._bool_text(position["grounded"])
                        if position["grounded"] is not None
                        else "-",
                    ),
                    self.content_width,
                ),
                self.content_x,
                position_y,
                CREAM,
                scale=TYPE.annotation_scale,
            )
        timeline_label_y = position_y + TYPE.row_height
        self._text(
            self._tr("replay", "event_timeline"),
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
                self._fit_text(
                    self._tr("replay", "event_select"),
                    self.content_width,
                ),
                self.content_x,
                event_y,
                GOLD,
                scale=TYPE.annotation_scale,
            )
        else:
            event_line = self._tr(
                "replay",
                "event_line",
                label=self._event_label(event),
                step=event.step,
            )
            self._text(
                self._fit_text(event_line, self.content_width, TYPE.annotation_scale),
                self.content_x,
                event_y,
                GOLD,
                scale=TYPE.annotation_scale,
            )
            self._text(
                self._tr(
                    "replay",
                    "position_event",
                    x=f"{event.x:.2f}",
                    y=f"{event.y:.2f}",
                ),
                self.content_x,
                next_y,
                CREAM,
                scale=TYPE.annotation_scale,
            )
            next_y += TYPE.text_step
            metadata = self._event_metadata_text(event)
            if metadata:
                for line in self._wrap_pixels(
                    self._tr("replay", "metadata", metadata=metadata),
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
                    next_y += TYPE.text_step
        schematic_label_y = next_y + 4
        self._text(
            self._fit_text(
                self._tr("replay", "position_schematic"),
                self.content_width,
                TYPE.heading_scale,
            ),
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
                self._tr("replay", "schematic_note"),
                self.content_width,
                TYPE.annotation_scale,
            ),
            self.content_x,
            note_y,
            CYAN,
            scale=TYPE.annotation_scale,
        )
        self._text(
            self._fit_text(
                self._tr(
                    "replay",
                    "samples_markers",
                    samples=len(replay.samples),
                    markers=len(replay.markers),
                ),
                self.content_width,
                TYPE.annotation_scale,
            ),
            self.content_x,
            note_y + TYPE.text_step - 1,
            CREAM,
            scale=TYPE.annotation_scale,
        )
        controls_y = note_y + TYPE.text_step * 2 + 1
        for line in (
            self._tr("replay", "controls_play"),
            self._tr("replay", "controls_events"),
            self._tr("replay", "controls_speed"),
        ):
            self._text(
                self._fit_text(line, self.content_width, TYPE.annotation_scale),
                self.content_x,
                controls_y,
                CREAM,
                scale=TYPE.annotation_scale,
            )
            controls_y += TYPE.text_step
        self._text(
            self._fit_text(
                self._tr("replay", "position_note"),
                self.content_width,
                TYPE.annotation_scale,
            ),
            self.content_x,
            controls_y + 1,
            GREEN,
            scale=TYPE.annotation_scale,
        )
        self._text(
            self._fit_text(
                self._tr("replay", "footer"),
                self.content_width,
                TYPE.footer_scale,
            ),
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
                self._tr("replay", "no_movement_samples"),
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
                self._tr("replay", "start_only"),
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

    def _event_label(self, event) -> str:
        return self._translations.event_label(event)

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
