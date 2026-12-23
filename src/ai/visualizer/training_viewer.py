from __future__ import annotations

import pygame

from ai.evolution import GenerationStats
from ai.visualizer.window import VisualWindow
from game.config import GameConfig
from visualization.renderer import GOLD, CREAM, CYAN, GREEN, RED


PANEL_RECT = pygame.Rect(964, 8, 312, 524)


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
        self.history.append(stats)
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

        generation = "-" if self.generation is None else str(self.generation)
        total = "-" if not self.total_genomes else str(self.total_genomes)
        self._text(f"GENERATION: {generation}", 976, 40, CREAM)
        self._text(f"TOTAL GENOMES: {total}", 976, 55, CREAM)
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
        self._text(f"COMPLETED: {self.completed}", 976, 130, CREAM)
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
        self._text(
            f"MARIO: {self.current_player_state}",
            976,
            234,
            GREEN,
        )
        self._text(
            f"STATE: {self.current_final_state}",
            976,
            249,
            CYAN,
        )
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
        legend_y = 504
        for offset, (label, color) in enumerate(
            (("BEST", GOLD), ("MEAN", CYAN), ("PROG", GREEN))
        ):
            x = 976 + offset * 96
            pygame.draw.rect(renderer.screen, color, (x, legend_y + 1, 6, 6))
            renderer._text(label, x + 10, legend_y, color, scale=1, shadow=None)

    def _draw_history_graph(self) -> None:
        renderer = self.window.renderer
        rect = pygame.Rect(976, 322, 288, 174)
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

        series = (
            ([item.best_fitness for item in self.history], GOLD),
            ([item.mean_fitness for item in self.history], CYAN),
            ([item.best_progress * 100.0 for item in self.history], GREEN),
        )
        max_value = max(
            1.0,
            max(value for values, _ in series for value in values),
        )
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

        count = len(self.history)
        for values, color in series:
            points = []
            for index, value in enumerate(values):
                if count == 1:
                    x = round((left + right) / 2)
                else:
                    x = round(left + (right - left) * index / (count - 1))
                y = round(bottom - min(1.0, max(0.0, value / max_value)) * (bottom - top))
                points.append((x, y))
            if len(points) > 1:
                pygame.draw.lines(renderer.screen, color, False, points, 2)
            for point in points:
                pygame.draw.circle(renderer.screen, color, point, 2)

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
