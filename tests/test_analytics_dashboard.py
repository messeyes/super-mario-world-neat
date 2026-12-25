from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame
import pytest

from ai.analytics import collect_generation_analytics
from ai.evolution import GenerationStats
from ai.population_manager import PopulationManager
from ai.visualizer.training_viewer import TrainingViewer, VIEWS
from game.config import load_config
from game.environment import Environment
from game.level import Level
from game.platform import Platform


def flat_level():
    return Level(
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


def _stats(generation, *, analytics=None):
    return GenerationStats(
        generation=generation,
        best_fitness=10.0 + generation,
        mean_fitness=5.0 + generation,
        min_fitness=1.0,
        species_count=2,
        evaluated=4,
        best_progress=0.25 + generation * 0.1,
        completed=generation,
        analytics=analytics,
    )


def _capture_text(viewer):
    captured = []
    original = viewer._text

    def capture(text, x, y, color, scale=1):
        captured.append(str(text))
        return original(text, x, y, color, scale=scale)

    viewer._text = capture
    return captured


def test_dashboard_switches_views_and_renders_collected_analytics(
    small_neat_config, monkeypatch
):
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    manager = PopulationManager(small_neat_config, seed=3)
    analytics0 = collect_generation_analytics(
        small_neat_config,
        manager.population.population,
        manager.population.species,
        {},
        generation=0,
    )
    analytics1 = collect_generation_analytics(
        small_neat_config,
        manager.population.population,
        manager.population.species,
        {},
        generation=1,
        history=[_stats(0, analytics=analytics0)],
        analytics_history=[analytics0],
    )
    viewer = TrainingViewer(load_config(), fps=120)
    try:
        viewer.load_history(
            [_stats(0, analytics=analytics0), _stats(1, analytics=analytics1)],
            analytics_history=[analytics0, analytics1],
        )
        viewer.set_experiment(
            {
                "id": "baseline-2",
                "name": "baseline",
                "status": "RUNNING",
                "generations_executed": 2,
                "seed": 42,
                "env_seed": 7,
                "max_steps": 100,
                "best_fitness": 11.0,
                "best_progress": 0.35,
                "neat_config_fingerprint": "abcdef1234567890",
                "latest_checkpoint": "neat-checkpoint-2",
                "checkpoint_dir": "/tmp/checkpoints/baseline-2",
                "training_config": {"population_size": 4},
            }
        )
        captured = _capture_text(viewer)

        viewer._draw_side_panel()
        overview = "\n".join(captured)
        assert "GERAÇÃO: 1" in overview
        assert "POPULAÇÃO: 4" in overview
        assert "CONCLUSÕES" in overview
        assert "TELA 1/5: VISÃO GERAL" in overview

        captured.clear()
        assert viewer.next_view() == "fitness"
        fitness = "\n".join(captured)
        assert "DESVIO PADRÃO:" in fitness
        assert "EVOLUÇÃO:" in fitness
        assert "TELA 2/5: DESEMPENHO" in fitness

        captured.clear()
        assert viewer.next_view() == "species"
        species = "\n".join(captured)
        assert "QUANTIDADE DE ESPÉCIES: 2" in species
        assert "MAIOR ESPÉCIE:" in species
        assert "SURGIRAM/DESAPARECERAM:" in species
        assert "ESPÉCIES ATUAIS" in species
        assert "TELA 3/5: ESPÉCIES" in species

        captured.clear()
        assert viewer.next_view() == "diversity"
        diversity = "\n".join(captured)
        assert "MÉDIA DE NÓS:" in diversity
        assert "MÉDIA DE CONEXÕES:" in diversity
        assert "ESTRUTURAS DISTINTAS:" in diversity
        assert "OBSERVAÇÕES DE ESTAGNAÇÃO" in diversity
        assert "TELA 4/5: DIVERSIDADE" in diversity

        captured.clear()
        assert viewer.next_view() == "experiments"
        experiments = "\n".join(captured)
        assert "ID: baseline-2" in experiments
        assert "STATUS: EM EXECUÇÃO" in experiments
        assert "NEAT" not in experiments
        assert "CONFIGURAÇÃO: abcdef1234567890" in experiments
        assert "CHECKPOINT: neat-checkpoint-2" in experiments
        assert "TELA 5/5: EXPERIMENTOS" in experiments

        assert viewer.next_view() == "overview"
        assert viewer.previous_view() == "experiments"
        viewer.set_view("fitness")
        assert viewer.view == "fitness"
        with pytest.raises(ValueError, match="unknown dashboard view"):
            viewer.set_view("unknown")
        assert tuple(viewer.views) == VIEWS
    finally:
        viewer.close()


def test_dashboard_handles_missing_history_analytics_and_experiment():
    viewer = TrainingViewer(load_config(), fps=120)
    try:
        captured = _capture_text(viewer)
        for view in VIEWS:
            captured.clear()
            viewer.set_view(view)
            rendered = "\n".join(captured)
            if view == "overview":
                assert "GERAÇÃO: -" in rendered
            elif view == "fitness":
                assert "MELHOR: -" in rendered
            elif view == "species":
                assert "AINDA SEM ANÁLISE DE ESPÉCIES" in rendered
            elif view == "diversity":
                assert "MÉDIA DE NÓS: -" in rendered
                assert "SEM OBSERVAÇÕES DE ESTAGNAÇÃO" in rendered
            else:
                assert "SEM METADADOS DE EXPERIMENTO" in rendered
        viewer.load_history([_stats(0)])
        viewer.set_experiment({"id": "legacy", "name": "legacy", "status": "COMPLETED"})
        captured.clear()
        viewer.set_view("experiments")
        assert "ID: legacy" in "\n".join(captured)
        assert "CONFIGURAÇÃO: -" in "\n".join(captured)
    finally:
        viewer.close()


def test_dashboard_key_switching_does_not_change_simulation_steps():
    viewer = TrainingViewer(load_config(), fps=120)
    env = Environment(load_config(), level=flat_level(), seed=3)
    env.reset(seed=3)
    try:
        assert viewer.handle_dashboard_key(pygame.K_TAB) is True
        assert viewer.view == "fitness"
        assert viewer.handle_dashboard_key(pygame.K_RIGHT) is True
        assert viewer.view == "species"
        assert viewer.handle_dashboard_key(pygame.K_LEFT) is True
        assert viewer.view == "fitness"
        assert viewer.handle_dashboard_key(pygame.K_5) is True
        assert viewer.view == "experiments"
        assert viewer.handle_dashboard_key(pygame.K_ESCAPE) is False

        pygame.event.clear()
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_TAB))
        viewer.genome_started(genome_key=1, index=0, total=4, max_steps=5)
        viewer.episode_step(env, 1, 2, 0.25, 12.5)
        assert viewer.view == "overview"
        assert viewer.current_timesteps == 2
    finally:
        viewer.close()


def test_generation_finished_deduplicates_analytics_and_dashboard_stays_headless_in_cli(
    small_neat_config_path, tmp_path, monkeypatch
):
    small = load_config()
    viewer = TrainingViewer(small, fps=120)
    try:
        manager = PopulationManager(load_config_neat(small_neat_config_path), seed=3)
        analytics = collect_generation_analytics(
            manager.config,
            manager.population.population,
            manager.population.species,
            {},
            generation=0,
        )
        viewer.generation_finished(_stats(0, analytics=analytics))
        viewer.generation_finished(_stats(0, analytics=analytics))
        assert len(viewer.history) == 1
        assert len(viewer.analytics_history) == 1
    finally:
        viewer.close()

    root = Path(__file__).resolve().parents[1]
    run_env = dict(os.environ)
    run_env["PYTHONPATH"] = str(root / "src")
    run_env.pop("DISPLAY", None)
    script = "\n".join(
        [
            "import sys",
            "from ai import train",
            f"assert train.main(['--config', {str(small_neat_config_path)!r}, '--generations', '1', '--seed', '1', '--env-seed', '0', '--max-steps', '2', '--experiment-name', 'headless-dashboard', '--experiments-dir', {str(tmp_path / 'experiments')!r}]) == 0",
            "forbidden = ['pygame', 'ai.visualizer', 'ai.visualizer.training_viewer']",
            "assert not any(name in sys.modules for name in forbidden), [name for name in forbidden if name in sys.modules]",
        ]
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=root,
        env=run_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "Generation 0" in result.stdout
    assert "Traceback" not in result.stderr


def load_config_neat(path):
    from ai.config_loader import load_neat_config

    return load_neat_config(path)


def test_resumed_training_restores_dashboard_history_and_experiment_identity(
    small_neat_config, tmp_path, monkeypatch
):
    from ai.evaluator import GenomeEvaluation
    from ai.evolution import EvolutionTrainer
    from ai.experiments import create_experiment
    from ai.agent_runner import EpisodeResult

    directory = tmp_path / "dashboard-resume"
    store = create_experiment(
        directory=directory,
        name="dashboard-run",
        config=small_neat_config,
        seed=11,
        env_seed=5,
        max_steps=4,
    )
    first = EvolutionTrainer(
        small_neat_config,
        generations=2,
        neat_seed=11,
        env_seed=5,
        max_steps=4,
        checkpoint_dir=directory,
        experiment=store,
    )
    first.run()

    class Observer:
        def __init__(self):
            self.loaded = []
            self.experiment = None

        def load_history(self, history, *, analytics_history=None):
            self.loaded.append((list(history), list(analytics_history or ())))

        def set_experiment(self, record):
            self.experiment = dict(record)

        def generation_started(self, generation, *, total_genomes):
            pass

        def genome_started(self, key, index, total, max_steps):
            pass

        def episode_step(self, env, key, timesteps, max_progress, distance):
            pass

        def genome_finished(self, evaluation, index, total):
            pass

        def generation_finished(self, stats):
            pass

    observer = Observer()
    resumed = EvolutionTrainer(
        small_neat_config,
        generations=1,
        resume=directory / "neat-checkpoint-1",
        observer=observer,
    )
    assert observer.loaded
    restored_history, restored_analytics = observer.loaded[0]
    assert [item.generation for item in restored_history] == [0]
    assert [item.generation for item in restored_analytics] == [0]
    assert restored_history[0].analytics == restored_analytics[0]
    assert observer.experiment["id"] == "dashboard-resume"
    assert observer.experiment["name"] == "dashboard-run"
    assert observer.experiment["status"] == "RUNNING"
    resumed.run()
    assert observer.experiment["status"] == "COMPLETED"
    assert observer.experiment["generations_executed"] == 2
