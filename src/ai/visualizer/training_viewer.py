from __future__ import annotations

import pygame

from ai.analytics import apply_analytics_to_stats
from ai.evolution import GenerationStats
from ai.visualizer.window import VisualWindow
from game.config import GameConfig
from visualization.renderer import GOLD, CREAM, CYAN, GREEN, RED


PANEL_RECT = pygame.Rect(964, 8, 312, 524)
VIEWS = ("overview", "fitness", "species", "diversity", "experiments")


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
        if hasattr(self.window, "key_callback"):
            self.window.key_callback = self.handle_dashboard_key

    @property
    def views(self) -> tuple[str, ...]:
        return VIEWS

    def handle_dashboard_key(self, key: int) -> bool:
        if key == pygame.K_TAB or key == pygame.K_RIGHT:
            self.next_view()
            return True
        if key == pygame.K_LEFT:
            self.previous_view()
            return True
        number_keys = {
            pygame.K_1: 0,
            pygame.K_2: 1,
            pygame.K_3: 2,
            pygame.K_4: 3,
            pygame.K_5: 4,
        }
        if key in number_keys:
            self.set_view(VIEWS[number_keys[key]])
            return True
        return False

    def set_view(self, view: str) -> None:
        normalized = str(view).lower()
        if normalized not in VIEWS:
            raise ValueError(f"unknown dashboard view: {view!r}")
        self.view_index = VIEWS.index(normalized)
        self.view = normalized
        if not self.window.closed:
            self._draw_side_panel()
            self.window.present()

    def next_view(self) -> str:
        self.set_view(VIEWS[(self.view_index + 1) % len(VIEWS)])
        return self.view

    def previous_view(self) -> str:
        self.set_view(VIEWS[(self.view_index - 1) % len(VIEWS)])
        return self.view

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
        self._text("VISUAL TRAINING", 976, 16, GOLD, scale=2)
        if self.view == "overview":
            self._draw_overview_view()
        elif self.view == "fitness":
            self._draw_fitness_view()
        elif self.view == "species":
            self._draw_species_view()
        elif self.view == "diversity":
            self._draw_diversity_view()
        else:
            self._draw_experiments_view()
        self._text(
            f"VIEW {self.view_index + 1}/{len(VIEWS)}: {self.view.upper()} | TAB/ARROWS",
            976,
            518,
            CREAM,
            scale=1,
        )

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

    def close(self) -> None:
        self.window.close()

    def __enter__(self) -> "TrainingViewer":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
