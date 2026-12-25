from __future__ import annotations

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame
import pytest

from ai.behavior import (
    BehaviorArtifactReader,
    EpisodeComparisonEntry,
    MovementEvent,
    analyze_events,
)
from ai.evolution import GenerationStats
from ai.persistence import (
    TrainingPersistence,
    behavior_artifact_path,
    load_metadata,
)
from ai.visualizer.training_viewer import (
    BEHAVIOR_VIEWS,
    DASHBOARD_VIEWS,
    VIEWS,
    TrainingViewer,
)
from game.config import load_config
from tests.test_behavior_reader import rich_behavior


def _stats(generation):
    return GenerationStats(
        generation=generation,
        best_fitness=2.0,
        mean_fitness=1.0,
        min_fitness=0.5,
        species_count=1,
        evaluated=4,
        best_progress=0.5,
        completed=1,
    )


def _write_artifacts(directory, small_neat_config):
    store = TrainingPersistence(
        directory,
        config=small_neat_config,
        seed=11,
        env_seed=7,
        max_steps=10,
    )
    store.record_generation(
        _stats(0),
        best_genome=None,
        best_generation=None,
        best_fitness=None,
        best_episode=None,
        behavior_episodes={
            1: rich_behavior(seed=7),
            2: rich_behavior(seed=7, direction_offset=5.0),
        },
    )
    store.record_generation(
        _stats(1),
        best_genome=None,
        best_generation=None,
        best_fitness=None,
        best_episode=None,
        behavior_episodes={3: rich_behavior(seed=8, timesteps=2)},
    )
    return BehaviorArtifactReader(directory)


def _capture(viewer):
    captured = []
    original = viewer._text

    def capture(text, x, y, color, scale=1):
        captured.append(str(text))
        return original(text, x, y, color, scale=scale)

    viewer._text = capture
    return captured


def _idle_behavior(steps=32):
    events = [
        MovementEvent(step, 0.0, 0.0, 0.0, 0.0, "idle", True, False)
        for step in range(1, steps + 1)
    ]
    return analyze_events(
        events,
        start_x=0.0,
        start_y=0.0,
        timesteps=steps,
        max_steps=steps,
        seed=4,
    )


def test_behavior_views_render_metrics_from_loaded_episode():
    viewer = TrainingViewer(load_config(), fps=120)
    try:
        viewer.set_loaded_episode(rich_behavior(seed=7))
        captured = _capture(viewer)

        for view, expected in (
            (
                "movement",
                (
                    "DESLOCAMENTO TOTAL:",
                    "DISTÂNCIA TOTAL:",
                    "VELOCIDADE MÉDIA:",
                    "VELOCIDADE MÁXIMA:",
                    "PASSOS EM MOVIMENTO:",
                    "PASSOS PARADOS:",
                    "PASSOS PARA TRÁS:",
                    "EFICIÊNCIA DO MOVIMENTO:",
                    "POSIÇÃO HORIZONTAL POR PASSO",
                    "VELOCIDADE HORIZONTAL POR PASSO",
                    "LINHA DO TEMPO DA DIREÇÃO",
                    "EM MOVIMENTO ",
                ),
            ),
            (
                "jumps",
                (
                    "TOTAL DE SALTOS: 1",
                    "SALTOS COM ATERRISSAGEM: 1",
                    "SALTOS SEM ATERRISSAGEM: 0",
                    "DURAÇÃO MÉDIA COM ATERRISSAGEM: 3.0000",
                    "DURAÇÃO MÁXIMA: 3",
                    "DESLOCAMENTO MÉDIO DO SALTO: 40.0000",
                    "FREQUÊNCIA DE SALTOS:",
                    "LINHA DO TEMPO DOS SALTOS",
                    "RESULTADOS DOS SALTOS: ATER. 1 | SEM ATER. 0",
                ),
            ),
            (
                "obstacles",
                (
                    "ENCONTROS COM OBSTÁCULOS: 1",
                    "SUPERADOS: 1",
                    "COLISÕES: 0",
                    "NÃO DETERMINADOS: 0",
                    "TAXA DE SUPERAÇÃO: 1.0000",
                    "TAXA DE COLISÃO: 0.0000",
                    "LINHA DO TEMPO DOS ENCONTROS",
                ),
            ),
            (
                "enemies",
                (
                    "ENCONTROS COM INIMIGOS: 1",
                    "COLISÕES CONFIRMADAS: 0",
                    "INIMIGOS DERROTADOS POR SALTO: 0",
                    "DANO RECEBIDO: 0",
                    "SEM COLISÃO: 1",
                    "OUTRAS INTERAÇÕES: 0",
                    "NÃO DETERMINADOS: 0",
                    "DESVIOS CONFIRMADOS: INDISPONÍVEL",
                    "SEM COLISÃO NÃO É DESVIO INTENCIONAL",
                ),
            ),
        ):
            captured.clear()
            viewer.set_view(view)
            rendered = " ".join(" ".join(captured).split())
            for text in expected:
                assert text in rendered, (view, text, rendered)
            from ai.visualizer.translations.pt_br import VIEW_LABELS

            assert VIEW_LABELS[view] in rendered
            assert f"TELA {DASHBOARD_VIEWS.index(view) + 1}/11:" in rendered
    finally:
        viewer.close()


def test_behavior_pattern_view_distinguishes_detected_not_detected_and_unavailable():
    viewer = TrainingViewer(load_config(), fps=120)
    try:
        captured = _capture(viewer)
        viewer.set_view("behavior")
        unavailable = "\n".join(captured)
        assert "NENHUM EPISÓDIO DE COMPORTAMENTO DISPONÍVEL" in unavailable

        viewer.set_loaded_episode(_idle_behavior())
        captured.clear()
        viewer.set_view("behavior")
        rendered = " ".join(" ".join(captured).split())
        assert "IDLE: DETECTADO x1 | PASSOS 1-32" in rendered
        assert "EXPLANATION" in rendered.upper() or "IDLE" in rendered
        assert "MÉTRICAS DE APOIO:" in rendered or "idle_steps=32" in rendered
        for identifier in (
            "BACKTRACKING",
            "REPETITIVE_JUMPING",
            "UNNECESSARY_JUMPING",
            "PROGRESSIVE_MOVEMENT",
        ):
            assert f"{identifier}: NÃO DETECTADO" in rendered
    finally:
        viewer.close()


def test_missing_and_corrupt_behavior_artifacts_display_clearly(
    small_neat_config, tmp_path
):
    viewer = TrainingViewer(load_config(), fps=120)
    try:
        captured = _capture(viewer)
        for view in BEHAVIOR_VIEWS:
            captured.clear()
            viewer.set_view(view)
            rendered = " ".join(" ".join(captured).split())
            if view == "comparison":
                assert "NENHUM EPISÓDIO SELECIONADO PARA COMPARAÇÃO" in rendered
            else:
                assert "NENHUM EPISÓDIO DE COMPORTAMENTO DISPONÍVEL" in rendered

        reader = _write_artifacts(tmp_path / "broken-reader", small_neat_config)
        path = behavior_artifact_path(reader.directory, 0, 1)
        path.write_text("{broken", encoding="utf-8")
        viewer.set_behavior_reader(reader)
        viewer.select_generation(0)
        viewer.select_episode(1)
        captured.clear()
        viewer.set_view("movement")
        rendered = " ".join(" ".join(captured).split())
        assert "NENHUM EPISÓDIO DE COMPORTAMENTO DISPONÍVEL" in rendered
        assert "invalid behavior" in rendered.lower()
    finally:
        viewer.close()


def test_comparison_view_renders_metrics_missing_values_and_warnings():
    viewer = TrainingViewer(load_config(), fps=120)
    try:
        first = rich_behavior(seed=7)
        second = rich_behavior(seed=8, timesteps=4)
        viewer.compare_behaviors(
            [
                EpisodeComparisonEntry(
                    behavior=first,
                    label="episode-one",
                    config_fingerprint="cfg-a",
                    fitness=12.5,
                    progress=0.25,
                    max_steps=10,
                ),
                EpisodeComparisonEntry(
                    behavior=second,
                    label="episode-two",
                    config_fingerprint="cfg-b",
                    max_steps=20,
                ),
            ]
        )
        captured = _capture(viewer)
        viewer.set_view("comparison")
        rendered = " ".join(" ".join(captured).split())
        assert "COMPARAÇÃO DE EPISÓDIOS" in rendered
        assert "EP1:episode-on" in rendered
        assert "EP2:episode-tw" in rendered
        assert "Desempenho" in rendered
        assert "12.500" in rendered
        assert "Total de saltos" in rendered
        assert "Fração parada" in rendered
        assert "Taxa de superação" in rendered
        assert "AVISOS DE COMPATIBILIDADE" in rendered
        assert "Configurações diferem" in rendered or "equivalentes" in rendered
        assert "indisponível" in rendered.lower()

        captured.clear()
        viewer.set_view("comparison")
        assert "COMPARAÇÃO DE EPISÓDIOS" in "\n".join(captured)
    finally:
        viewer.close()


def test_viewer_selects_reader_generation_episode_and_opens_replay(
    small_neat_config, tmp_path
):
    reader = _write_artifacts(tmp_path / "reader-ui", small_neat_config)
    before = {
        path.name: path.read_bytes()
        for path in (reader.directory / "behavior").glob("*.json")
    }
    viewer = TrainingViewer(load_config(), fps=120)
    try:
        viewer.set_behavior_reader(reader)
        assert viewer.available_generations() == (0, 1)
        assert viewer.selected_generation == 1
        assert viewer.selected_genome_key == 3
        assert viewer.cycle_generation(-1) == 0
        assert viewer.selected_genome_key == 1
        assert viewer.cycle_episode(1) == 2
        assert viewer.select_episode(1) == 1
        viewer.set_view("movement")
        assert viewer.loaded_behavior is not None
        assert viewer.loaded_behavior.seed == 7

        replay = viewer.open_replay()
        assert replay is viewer.replay
        assert viewer.replay_active is True
        assert replay.current_step == 0

        captured = _capture(viewer)
        viewer._draw_side_panel()
        rendered = " ".join(" ".join(captured).split())
        assert "REPLAY DO EPISÓDIO" in rendered
        assert "PASSO: 0/5" in rendered
        assert "PAUSADO" in rendered
        assert "POSIÇÃO REGISTRADA (ESQUEMA)" in rendered
        assert "ESQUEMA APENAS: SEM GEOMETRIA DO MUNDO OU AÇÕES" in rendered
        assert "ESPAÇO: REPRODUZIR/PAUSAR" in rendered
        assert "R: VOLTAR À ANÁLISE" in rendered

        assert viewer.handle_dashboard_key(pygame.K_SPACE) is True
        assert replay.playing is True
        assert viewer.handle_dashboard_key(pygame.K_RIGHT) is True
        assert replay.current_step == 1
        assert viewer.handle_dashboard_key(pygame.K_RIGHT) is True
        assert replay.current_step == 2
        assert viewer.handle_dashboard_key(pygame.K_LEFT) is True
        assert replay.current_step == 1
        assert viewer.handle_dashboard_key(pygame.K_DOWN) is True
        assert replay.current_step > 1
        assert viewer.replay_marker_index is not None
        selected = viewer.replay_marker_index
        assert viewer.handle_dashboard_key(pygame.K_UP) is True
        assert viewer.replay_marker_index != selected
        previous_speed = replay.speed
        assert viewer.handle_dashboard_key(pygame.K_EQUALS) is True
        assert replay.speed >= previous_speed
        assert viewer.handle_dashboard_key(pygame.K_MINUS) is True
        assert viewer.handle_dashboard_key(pygame.K_HOME) is True
        assert replay.current_step == 0
        assert viewer.handle_dashboard_key(pygame.K_r) is True
        assert viewer.replay_active is False
        assert viewer.view == "movement"
        assert viewer.handle_dashboard_key(pygame.K_ESCAPE) is False
        assert {
            path.name: path.read_bytes()
            for path in (reader.directory / "behavior").glob("*.json")
        } == before
    finally:
        viewer.close()


def test_dashboard_extended_keys_and_selection_comparison_actions(
    small_neat_config, tmp_path
):
    reader = _write_artifacts(tmp_path / "keys-ui", small_neat_config)
    viewer = TrainingViewer(load_config(), fps=120)
    try:
        viewer.set_behavior_reader(reader)
        viewer.set_view("experiments")
        assert viewer.handle_dashboard_key(pygame.K_PAGEDOWN) is True
        assert viewer.view == "movement"
        assert viewer.handle_dashboard_key(pygame.K_PAGEUP) is True
        assert viewer.view == "experiments"
        for key, view in (
            (pygame.K_6, "movement"),
            (pygame.K_7, "jumps"),
            (pygame.K_8, "obstacles"),
            (pygame.K_9, "enemies"),
            (pygame.K_0, "behavior"),
            (pygame.K_c, "comparison"),
            (pygame.K_1, "overview"),
        ):
            assert viewer.handle_dashboard_key(key) is True
            assert viewer.view == view

        assert viewer.select_generation(0) == 0
        assert viewer.select_episode(1) == 1
        assert viewer.handle_dashboard_key(pygame.K_a) is True
        assert viewer.view == "comparison"
        assert viewer.comparison is not None
        assert len(viewer.comparison["episodes"]) == 1
        assert viewer.select_episode(2) == 2
        assert viewer.add_selected_to_comparison() is not None
        assert len(viewer.comparison["episodes"]) == 2
        assert tuple(viewer.views) == VIEWS
        assert tuple(viewer.dashboard_views) == DASHBOARD_VIEWS
    finally:
        viewer.close()


def test_long_timeline_cache_is_bounded_and_not_recomputed_per_frame():
    steps = 5000
    events = [
        MovementEvent(
            step,
            float(step % 200),
            0.0,
            50.0 if step % 3 else 0.0,
            0.0,
            "right" if step % 3 else "idle",
            True,
            step % 5 == 0,
        )
        for step in range(1, steps + 1)
    ]
    behavior = analyze_events(
        events,
        start_x=0.0,
        start_y=0.0,
        timesteps=steps,
        max_steps=steps,
        seed=1,
    )
    viewer = TrainingViewer(load_config(), fps=120)
    try:
        viewer.set_loaded_episode(behavior)
        cache = viewer.behavior_cache
        assert len(cache["position_series"]) <= 288
        assert len(cache["velocity_series"]) <= 288
        assert len(cache["movement_timeline"]) <= 144
        viewer.set_view("movement")
        assert viewer.behavior_cache is cache
        replay = viewer.start_replay(behavior)
        assert replay.total_steps == steps
        assert len(viewer.replay_cache["path"]) <= 144
        assert len(viewer.replay_cache["markers"]) <= 64
        for key in (pygame.K_RIGHT, pygame.K_LEFT, pygame.K_HOME):
            viewer.handle_dashboard_key(key)
            viewer._draw_side_panel()
        assert viewer.behavior_cache is cache
        viewer.close_replay()
        viewer._draw_side_panel()
        assert viewer.behavior_cache is cache
    finally:
        viewer.close()


def test_behavior_views_show_unavailable_instead_of_zero_for_empty_episode():
    from ai.behavior import analyze_events

    empty = analyze_events(
        [], start_x=2.0, start_y=3.0, timesteps=0, max_steps=10, seed=1
    )
    viewer = TrainingViewer(load_config(), fps=120)
    try:
        viewer.set_loaded_episode(empty)
        captured = _capture(viewer)
        viewer.set_view("movement")
        movement = " ".join(" ".join(captured).split())
        assert "DESLOCAMENTO TOTAL: 0.0000" in movement
        assert "DISTÂNCIA TOTAL: 0.0000" in movement
        assert "VELOCIDADE MÉDIA: -" in movement
        assert "EFICIÊNCIA DO MOVIMENTO: -" in movement

        captured.clear()
        viewer.set_view("jumps")
        jumps = " ".join(" ".join(captured).split())
        assert "TOTAL DE SALTOS: 0" in jumps
        assert "DURAÇÃO MÉDIA COM ATERRISSAGEM: -" in jumps
        assert "FREQUÊNCIA DE SALTOS: -" in jumps

        captured.clear()
        viewer.set_view("obstacles")
        obstacles = " ".join(" ".join(captured).split())
        assert "ENCONTROS COM OBSTÁCULOS: 0" in obstacles
        assert "TAXA DE SUPERAÇÃO: -" in obstacles
        assert "TAXA DE COLISÃO: -" in obstacles
        assert "DISTÂNCIA MÍNIMA: -" in obstacles

        captured.clear()
        viewer.set_view("enemies")
        enemies = " ".join(" ".join(captured).split())
        assert "ENCONTROS COM INIMIGOS: 0" in enemies
        assert "COLISÕES CONFIRMADAS: 0" in enemies
        assert "DESVIOS CONFIRMADOS: INDISPONÍVEL" in enemies
        assert "DISTÂNCIA MÍNIMA: INDISPONÍVEL" in enemies
    finally:
        viewer.close()


def test_run_replay_loop_handles_bounded_presentation_frames():
    viewer = TrainingViewer(load_config(), fps=120)
    try:
        with pytest.raises(ValueError, match="no active replay"):
            viewer.run_replay_loop(max_frames=0)
        viewer.start_replay(rich_behavior())
        assert viewer.replay is not None
        step = viewer.run_replay_loop(max_frames=0)
        assert step == 0
        assert viewer.replay.playing is False
        assert viewer.replay_active is True
    finally:
        viewer.close()
