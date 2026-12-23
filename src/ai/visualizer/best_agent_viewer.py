from __future__ import annotations

from pathlib import Path

import neat
import pygame

from ai.agent_runner import AgentRunner
from ai.config_loader import load_neat_config, validate_neat_config
from ai.visualizer.window import VisualWindow
from game.config import GameConfig, load_config
from visualization.renderer import GOLD, CREAM, CYAN, GREEN, RED

PANEL_RECT = pygame.Rect(964, 8, 312, 524)


class BestAgentViewer:
    def __init__(
        self,
        config: neat.Config | str | Path,
        *,
        game_config: GameConfig | None = None,
        fps: int = 60,
        window: VisualWindow | None = None,
    ):
        if isinstance(config, (str, Path)):
            config = load_neat_config(config)
        self.config = validate_neat_config(config)
        self.game_config = game_config if game_config is not None else load_config()
        self.window = (
            window
            if window is not None
            else VisualWindow(
                self.game_config,
                fps=fps,
                title="Super Mario World NEAT - Best Agent",
            )
        )
        self.result = None
        self.current_genome_key: int | None = None
        self.current_seed: int | None = None
        self.current_max_steps = 0
        self.current_timesteps = 0
        self.current_progress = 0.0
        self.current_distance = 0.0
        self.current_player_state = "-"
        self.current_final_state = "-"
        self.current_died = False
        self.current_completed = False
        self.current_fitness: float | None = None

    def play(
        self,
        genome: neat.DefaultGenome,
        *,
        seed: int | None = 0,
        max_steps: int = 1000,
    ):
        if seed is not None and (
            isinstance(seed, bool) or not isinstance(seed, int)
        ):
            raise TypeError("seed must be an int or None")
        if isinstance(max_steps, bool) or not isinstance(max_steps, int):
            raise TypeError("max_steps must be an int")
        if max_steps <= 0:
            raise ValueError("max_steps must be positive")

        self.result = None
        self.current_genome_key = genome.key
        self.current_seed = seed
        self.current_max_steps = max_steps
        self.current_timesteps = 0
        self.current_progress = 0.0
        self.current_distance = 0.0
        self.current_player_state = "-"
        self.current_final_state = "PLAYING"
        self.current_died = False
        self.current_completed = False
        self.current_fitness = (
            float(genome.fitness) if genome.fitness is not None else None
        )

        def step_callback(env, timesteps, max_progress, distance):
            self.current_timesteps = int(timesteps)
            self.current_progress = min(1.0, max(0.0, float(max_progress)))
            self.current_distance = float(distance)
            player_state = env.get_player_state()
            self.current_player_state = str(player_state.get("form", "-")).upper()
            self.current_final_state = env.state.value.upper()
            self.current_died = bool(env.is_dead)
            self.current_completed = bool(env.is_completed)
            self.window.process_events()
            if self.window.paused:
                self.window.wait_if_paused(
                    lambda: self._draw_episode(env, paused=True)
                )
            terminal = (
                env.done
                or env.is_dead
                or timesteps >= self.current_max_steps
            )
            stride = max(1, int(round(self.window.speed)))
            should_draw = (
                timesteps == 0
                or terminal
                or timesteps % stride == 0
            )
            if should_draw:
                self._draw_episode(env)
            self.window.pace_step()

        runner = AgentRunner(self.config, max_steps=max_steps, seed=seed)
        result = runner.run_genome(genome, seed=seed, step_callback=step_callback)
        self.result = result
        self.current_timesteps = result.timesteps
        self.current_progress = result.max_progress
        self.current_distance = result.distance_traveled
        self.current_died = result.died
        self.current_completed = result.completed
        self.current_final_state = result.final_state.upper()
        self._draw_side_panel()
        self.window.present()
        return result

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

    def _draw_side_panel(self) -> None:
        renderer = self.window.renderer
        renderer._panel(PANEL_RECT)
        self._text("BEST AGENT", 976, 16, GOLD, scale=2)
        self._text("PLAYBACK", 976, 34, CYAN, scale=1)

        genome = (
            "-" if self.current_genome_key is None else str(self.current_genome_key)
        )
        seed = "-" if self.current_seed is None else str(self.current_seed)
        fitness = (
            "-" if self.current_fitness is None else f"{self.current_fitness:.4f}"
        )
        self._text(f"GENOME: {genome}", 976, 56, CREAM)
        self._text(f"SEED: {seed}", 976, 71, CREAM)
        self._text(f"FITNESS: {fitness}", 976, 86, GOLD)
        self._text(
            f"PROGRESS: {self.current_progress * 100.0:.2f}%",
            976,
            101,
            GREEN,
        )
        self._text(
            f"STEPS: {self.current_timesteps}/{self.current_max_steps}",
            976,
            116,
            CREAM,
        )
        self._text(f"DISTANCE: {self.current_distance:.2f}", 976, 131, CREAM)
        self._text(f"MARIO: {self.current_player_state}", 976, 146, GREEN)
        self._text(f"STATE: {self.current_final_state}", 976, 161, CYAN)
        self._text(
            f"DIED: {'YES' if self.current_died else 'NO'}",
            976,
            176,
            RED if self.current_died else CREAM,
        )
        self._text(
            f"COMPLETED: {'YES' if self.current_completed else 'NO'}",
            976,
            191,
            GREEN if self.current_completed else CREAM,
        )
        result_state = (
            "RUNNING" if self.result is None else self.result.final_state.upper()
        )
        self._text(f"RESULT: {result_state}", 976, 206, GOLD)

        self._text("CONTROLS", 976, 240, GOLD)
        self._text("SPACE: PAUSE RESUME", 976, 255, CREAM)
        self._text("+/-: VISUAL SPEED", 976, 270, CREAM)
        self._text("ESC: CLOSE VIEWER", 976, 285, CREAM)

    def _text(self, text: str, x: int, y: int, color, scale: int = 1) -> None:
        self.window.renderer._text(text, x, y, color, scale=scale)

    def close(self) -> None:
        self.window.close()

    def __enter__(self) -> "BestAgentViewer":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
