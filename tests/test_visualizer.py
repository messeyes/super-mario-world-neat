from __future__ import annotations

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame
import pytest

from ai.agent_runner import AgentRunner, EpisodeResult
from ai.evaluator import GenomeEvaluation
from ai.evolution import GenerationStats
from ai.population_manager import PopulationManager
from ai.visualizer.best_agent_viewer import BestAgentViewer
from ai.visualizer.training_viewer import TrainingViewer
from ai.visualizer.window import VisualWindow
from game.config import GameConfig, load_config
from game.environment import Environment
from game.level import Level
from game.platform import Platform
from visualization.renderer import Renderer


def flat_level(**overrides) -> Level:
    defaults = dict(
        width=1000.0,
        height=540.0,
        ground_top=460.0,
        death_y=640.0,
        finish_x=900.0,
        spawn_x=60.0,
        platforms=[Platform(0.0, 460.0, 1000.0, 80.0, kind="ground")],
        obstacles=[],
        holes=[],
        enemy_spawns=[],
    )
    defaults.update(overrides)
    return Level(**defaults)


def stats(generation=0, best=10.0, mean=5.0, progress=0.5, completed=0):
    return GenerationStats(
        generation=generation,
        best_fitness=best,
        mean_fitness=mean,
        min_fitness=0.0,
        species_count=1,
        evaluated=4,
        best_progress=progress,
        completed=completed,
    )


def test_renderer_reuses_external_surface_without_flipping(monkeypatch):
    config = load_config()
    pygame.init()
    pygame.display.set_mode((1280, 540))
    surface = pygame.Surface((1280, 540))

    def fail_set_mode(*args, **kwargs):
        raise AssertionError("set_mode must not be called for external surface")

    monkeypatch.setattr(pygame.display, "set_mode", fail_set_mode)
    flips = []
    monkeypatch.setattr(pygame.display, "flip", lambda: flips.append(True))
    renderer = Renderer(config, screen=surface, auto_flip=False)
    env = Environment(config)

    renderer.draw(env)

    assert renderer.screen is surface
    assert flips == []
    assert surface.get_at((480, 270))[:3] != (0, 0, 0)
    pygame.display.quit()


def test_visual_window_initializes_controls_and_closes_cleanly():
    window = VisualWindow(load_config(), fps=60)

    assert (window.width, window.height) == (1280, 540)
    assert window.panel_x == 960
    assert window.fps == 60
    assert window.speed == 1.0
    assert window.paused is False
    assert window.closed is False

    window.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_SPACE))
    assert window.paused is True
    window.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_SPACE))
    assert window.paused is False

    initial = window.speed
    window.handle_event(
        pygame.event.Event(pygame.KEYDOWN, key=pygame.K_EQUALS)
    )
    assert window.speed > initial
    window.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_MINUS))
    assert window.speed == initial

    for _ in range(20):
        window.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_PLUS))
    assert window.speed == window.speeds[-1]
    for _ in range(20):
        window.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_MINUS))
    assert window.speed == window.speeds[0]

    with pytest.raises(KeyboardInterrupt):
        window.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE))
    window.close()
    assert window.closed is True
    window.close()


def test_visual_window_quit_event_and_pause_wait():
    window = VisualWindow(load_config())
    with pytest.raises(KeyboardInterrupt):
        window.handle_event(pygame.event.Event(pygame.QUIT))
    window.close()

    window = VisualWindow(load_config())
    window.paused = True
    draws = []

    def resume_once():
        window.paused = False

    window.process_events = resume_once
    window.wait_if_paused(lambda: draws.append("paused"))
    assert draws == ["paused"]
    window.close()


def test_training_viewer_updates_episode_and_generation_panels():
    config = load_config()
    viewer = TrainingViewer(config, fps=120, render_every=1)
    env = Environment(config, level=flat_level(), seed=3)
    env.reset(seed=3)

    viewer.generation_started(0, total_genomes=4)
    assert viewer.generation == 0
    assert viewer.total_genomes == 4
    assert viewer.evaluated == 0
    assert viewer.current_fitness is None

    viewer.genome_started(genome_key=9, index=0, total=4, max_steps=5)
    assert viewer.current_genome_key == 9
    assert viewer.current_fitness is None
    assert viewer.current_calculating is True

    viewer.episode_step(env, 9, 0, 0.0, 0.0)
    viewer.episode_step(env, 9, 3, 0.25, 12.5)
    assert viewer.current_timesteps == 3
    assert viewer.current_progress == pytest.approx(0.25)
    assert viewer.current_distance == pytest.approx(12.5)
    assert viewer.current_player_state == env.player.form.upper()
    assert viewer.current_final_state == env.state.value.upper()
    assert viewer.current_died is False
    assert viewer.current_completed is False

    evaluation = GenomeEvaluation(
        genome_key=9,
        fitness=42.5,
        episode=EpisodeResult(
            timesteps=5,
            distance_traveled=55.0,
            final_state="completed",
            stage=1,
            died=False,
            completed=True,
            max_progress=1.0,
        ),
    )
    viewer.genome_finished(evaluation, 0, 4)
    assert viewer.current_fitness == pytest.approx(42.5)
    assert viewer.current_calculating is False
    assert viewer.evaluated == 1
    assert viewer.current_completed is True
    assert viewer.current_died is False
    assert viewer.current_timesteps == 5
    assert viewer.current_distance == pytest.approx(55.0)

    generation_stats = stats(generation=0, best=42.5, mean=20.0, progress=1.0)
    viewer.generation_finished(generation_stats)
    assert viewer.history == [generation_stats]
    assert viewer.generation_stats == generation_stats
    assert viewer.generation == 0
    assert viewer.evaluated == 4
    assert viewer.best_fitness == pytest.approx(42.5)
    assert viewer.mean_fitness == pytest.approx(20.0)
    assert viewer.best_progress == pytest.approx(1.0)
    assert viewer.completed == 0
    assert viewer.species_count == 1
    assert all(value is not env for value in vars(viewer).values())
    viewer.close()
    assert viewer.window.closed is True


def test_training_viewer_render_every_and_steps_are_not_skipped(monkeypatch):
    config = load_config()
    viewer = TrainingViewer(config, fps=120, render_every=2)
    env = Environment(config, level=flat_level(), seed=1)
    draw_count = 0
    present_count = 0
    original_draw = viewer.window.renderer.draw
    original_present = viewer.window.present

    def counting_draw(current_env):
        nonlocal draw_count
        draw_count += 1
        return original_draw(current_env)

    def counting_present():
        nonlocal present_count
        present_count += 1
        return original_present()

    monkeypatch.setattr(viewer.window.renderer, "draw", counting_draw)
    monkeypatch.setattr(viewer.window, "present", counting_present)
    viewer.generation_started(0, total_genomes=4)

    for index in range(3):
        env.reset(seed=1)
        viewer.genome_started(index, index, 4, 3)
        viewer.episode_step(env, index, 0, 0.0, 0.0)
        viewer.episode_step(env, index, 1, 0.1, 1.0)
        evaluation = GenomeEvaluation(
            index,
            float(index),
            EpisodeResult(1, 1.0, "playing", 1, False, False, 0.1),
        )
        viewer.genome_finished(evaluation, index, 4)

    assert draw_count == 4
    assert viewer.evaluated == 3
    viewer.generation_finished(stats(generation=0))
    assert present_count >= 3
    assert len(viewer.history) == 1
    viewer.close()


def test_training_viewer_escape_interrupts_and_close_releases_resources():
    config = load_config()
    viewer = TrainingViewer(config)
    env = Environment(config, level=flat_level(), seed=0)
    env.reset(seed=0)
    viewer.genome_started(1, 0, 1, 1)
    pygame.event.clear()
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE))

    with pytest.raises(KeyboardInterrupt):
        viewer.episode_step(env, 1, 0, 0.0, 0.0)

    viewer.close()
    assert viewer.window.closed is True
    assert viewer.window.screen is None


def test_training_viewer_history_graph_handles_multiple_generations():
    viewer = TrainingViewer(load_config(), fps=120)
    viewer.generation_started(0, total_genomes=4)
    viewer.generation_finished(stats(generation=0, best=10.0, mean=5.0, progress=0.4))
    viewer.generation_started(1, total_genomes=4)
    viewer.generation_finished(stats(generation=1, best=20.0, mean=9.0, progress=0.8))
    viewer.generation_started(2, total_genomes=4)
    viewer.generation_finished(stats(generation=2, best=30.0, mean=12.0, progress=1.0))

    assert [item.generation for item in viewer.history] == [0, 1, 2]
    assert viewer.generation == 2
    assert viewer.best_fitness == pytest.approx(30.0)
    assert viewer.mean_fitness == pytest.approx(12.0)
    assert viewer.best_progress == pytest.approx(1.0)
    viewer.close()


def test_best_agent_viewer_plays_genome_with_configurable_seed(small_neat_config):
    manager = PopulationManager(small_neat_config, seed=1)
    genome = manager.get_genome(manager.genome_ids[0])
    viewer = BestAgentViewer(
        small_neat_config,
        game_config=load_config(),
        fps=120,
    )
    draw_count = 0
    original_draw = viewer.window.renderer.draw

    def counting_draw(env):
        nonlocal draw_count
        draw_count += 1
        return original_draw(env)

    viewer.window.renderer.draw = counting_draw
    try:
        result = viewer.play(genome, seed=7, max_steps=3)
    finally:
        viewer.close()

    expected = AgentRunner(small_neat_config, max_steps=3, seed=7).run_genome(
        genome, seed=7
    )
    assert result == expected
    assert viewer.result == result
    assert viewer.current_timesteps == 3
    assert viewer.current_distance == pytest.approx(result.distance_traveled)
    assert viewer.current_progress == pytest.approx(result.max_progress)
    assert viewer.current_final_state == result.final_state.upper()
    assert viewer.current_genome_key == genome.key
    assert viewer.current_seed == 7
    assert draw_count >= 1
    assert viewer.window.closed is True
    assert not hasattr(viewer, "env")
    assert not any(isinstance(value, Environment) for value in vars(viewer).values())


def test_best_agent_viewer_interrupt_closes_cleanly(small_neat_config):
    manager = PopulationManager(small_neat_config, seed=1)
    genome = manager.get_genome(manager.genome_ids[0])
    viewer = BestAgentViewer(
        small_neat_config,
        game_config=load_config(),
        fps=120,
    )
    pygame.event.clear()
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE))
    try:
        with pytest.raises(KeyboardInterrupt):
            viewer.play(genome, seed=7, max_steps=3)
    finally:
        viewer.close()
    assert viewer.window.closed is True
    assert viewer.window.screen is None
