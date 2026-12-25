from __future__ import annotations

import os
from dataclasses import replace

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame
import pytest

from ai.analytics import collect_generation_analytics
from ai.behavior import EpisodeComparisonEntry, MovementEvent, analyze_events
from ai.evolution import GenerationStats
from ai.population_manager import PopulationManager
from ai.visualizer.training_viewer import (
    DASHBOARD_VIEWS,
    VIEWS,
    TrainingViewer,
)
from ai.visualizer.typography import DEFAULT_TYPOGRAPHY as TYPE
from game.config import load_config
from tests.test_behavior_reader import rich_behavior


def _stats(analytics=None):
    return GenerationStats(
        generation=0,
        best_fitness=12.5,
        mean_fitness=7.25,
        min_fitness=1.0,
        species_count=2,
        evaluated=4,
        best_progress=0.5,
        completed=1,
        analytics=analytics,
    )


def _seed_viewer(viewer, small_neat_config):
    manager = PopulationManager(small_neat_config, seed=3)
    analytics = collect_generation_analytics(
        small_neat_config,
        manager.population.population,
        manager.population.species,
        {},
        generation=0,
    )
    viewer.load_history(
        [_stats(analytics)], analytics_history=[analytics]
    )
    viewer.set_experiment(
        {
            "id": "typography-baseline",
            "name": "typography readability experiment",
            "status": "COMPLETED",
            "generations_executed": 12,
            "seed": 42,
            "env_seed": 7,
            "max_steps": 1000,
            "best_fitness": 123.4567,
            "best_progress": 0.875,
            "neat_config_fingerprint": "abcdef1234567890abcdef1234567890",
            "latest_checkpoint": "neat-checkpoint-12",
            "checkpoint_dir": "/home/user/experiments/typography-baseline",
            "training_config": {"population_size": 100},
        }
    )
    viewer.set_loaded_episode(rich_behavior(seed=7))
    viewer.compare_behaviors(
        [
            EpisodeComparisonEntry(
                behavior=rich_behavior(seed=7),
                label="episode-one",
                config_fingerprint="cfg-a",
                fitness=12.5,
                progress=0.25,
                max_steps=10,
            ),
            EpisodeComparisonEntry(
                behavior=rich_behavior(seed=8, timesteps=4),
                label="episode-two",
                config_fingerprint="cfg-b",
                max_steps=20,
            ),
        ]
    )
    return analytics


def _record_renderer_text(viewer):
    records = []
    renderer = viewer.window.renderer
    original = renderer._text

    def record(text, x, y, color, *args, **kwargs):
        rect = original(text, x, y, color, *args, **kwargs)
        scale = kwargs.get("scale", args[0] if args else 2)
        records.append((str(text), rect.copy(), int(scale)))
        return rect

    renderer._text = record
    return records, renderer, original


def _assert_records_fit(viewer, records):
    panel = viewer.panel_rect
    assert records
    for text, rect, scale in records:
        assert scale >= TYPE.annotation_scale, (text, scale)
        assert rect.width > 0 and rect.height > 0
        assert panel.contains(rect), (
            text,
            rect,
            panel,
        )
    for index, (text_a, rect_a, _) in enumerate(records):
        for text_b, rect_b, _ in records[index + 1 :]:
            intersection = rect_a.clip(rect_b)
            assert not (intersection.width > 0 and intersection.height > 0), (
                "overlapping text",
                text_a,
                rect_a,
                text_b,
                rect_b,
            )


def test_typography_constants_are_larger_and_centralized():
    assert TYPE.title_scale == 3
    assert TYPE.heading_scale == 2
    assert TYPE.label_scale == 2
    assert TYPE.value_scale == 2
    assert TYPE.annotation_scale == 2
    assert TYPE.footer_scale == 2
    assert TYPE.legend_scale == 2
    assert TYPE.panel_width == 640
    assert TYPE.row_height >= TYPE.label_scale * 7 + 2


def test_all_eleven_views_render_with_larger_unclipped_typography(
    small_neat_config,
):
    viewer = TrainingViewer(load_config(), fps=120)
    try:
        assert viewer.window.width == 1600
        assert viewer.window.height == 540
        assert (viewer.window.panel_x, viewer.window.panel_width) == (960, 640)
        assert viewer.panel_rect.width == 632
        _seed_viewer(viewer, small_neat_config)
        records, renderer, original = _record_renderer_text(viewer)
        try:
            for view in DASHBOARD_VIEWS:
                records.clear()
                viewer.set_view(view)
                texts = {text for text, _, _ in records}
                assert records
                scales = {scale for _, _, scale in records}
                assert min(scales) >= TYPE.annotation_scale
                assert 3 in scales
                if view == "overview":
                    assert any("VISÃO GERAL" in text for text in texts)
                _assert_records_fit(viewer, records)
        finally:
            renderer._text = original
    finally:
        viewer.close()


def test_detected_behavior_and_event_metadata_fit_without_overlap(
    small_neat_config,
):
    idle_events = [
        MovementEvent(step, 0.0, 0.0, 0.0, 0.0, "idle", True, False)
        for step in range(1, 33)
    ]
    idle = analyze_events(
        idle_events,
        start_x=0.0,
        start_y=0.0,
        timesteps=32,
        max_steps=32,
        seed=4,
    )
    viewer = TrainingViewer(load_config(), fps=120)
    try:
        viewer.set_loaded_episode(idle)
        viewer.start_replay(rich_behavior())
        viewer.replay.select_event(1)
        viewer.replay_marker_index = 1
        records, renderer, original = _record_renderer_text(viewer)
        try:
            for view in ("behavior", "comparison"):
                records.clear()
                viewer.set_view(view)
                _assert_records_fit(viewer, records)
            records.clear()
            viewer.replay_active = True
            viewer._draw_side_panel()
            _assert_records_fit(viewer, records)
            assert any("OBSTÁCULO SUPERADO" in text for text, _, _ in records)
        finally:
            renderer._text = original
    finally:
        viewer.close()


def test_missing_metrics_and_behavior_messages_use_readable_type(
    small_neat_config,
):
    viewer = TrainingViewer(load_config(), fps=120)
    try:
        records, renderer, original = _record_renderer_text(viewer)
        try:
            for view in DASHBOARD_VIEWS:
                records.clear()
                viewer.set_view(view)
                _assert_records_fit(viewer, records)
            viewer.set_behavior_reader(None)
            viewer.select_generation(None)
            records.clear()
            viewer.set_view("movement")
            assert any("NENHUM EPISÓDIO DE COMPORTAMENTO" in text for text, _, _ in records)
            _assert_records_fit(viewer, records)
        finally:
            renderer._text = original
    finally:
        viewer.close()


def test_all_views_render_without_clipping_at_larger_resolution(
    small_neat_config,
):
    base = load_config()
    larger = replace(
        base,
        window=replace(base.window, width=1280, height=720),
    )
    viewer = TrainingViewer(larger, fps=120)
    try:
        assert (viewer.window.width, viewer.window.height) == (1920, 720)
        assert viewer.panel_rect.height == 704
        _seed_viewer(viewer, small_neat_config)
        records, renderer, original = _record_renderer_text(viewer)
        try:
            for view in DASHBOARD_VIEWS:
                records.clear()
                viewer.set_view(view)
                _assert_records_fit(viewer, records)
            assert max(rect.bottom for _, rect, _ in records) <= 704
        finally:
            renderer._text = original
    finally:
        viewer.close()


def test_grouped_information_cards_chart_axes_and_navigation_hints(
    small_neat_config,
):
    from ai.visualizer.translations.pt_br import VIEW_LABELS

    viewer = TrainingViewer(load_config(), fps=120)
    try:
        _seed_viewer(viewer, small_neat_config)
        viewer.set_total_generations(10)
        assert viewer.window.renderer.width == 960
        assert viewer.panel_rect.x > viewer.window.renderer.width
        records, renderer, original = _record_renderer_text(viewer)
        try:
            expected = {
                "overview": (
                    "AGENTE ATUAL",
                    "TREINAMENTO",
                    "STATUS DO EPISÓDIO",
                    "ESTATÍSTICAS DA GERAÇÃO",
                    "HISTÓRICO DE DESEMPENHO E PROGRESSO",
                    "TOTAL DE GERAÇÕES",
                ),
                "fitness": (
                    "RESUMO DE DESEMPENHO",
                    "TENDÊNCIAS E CONCLUSÕES",
                    "DESEMPENHO POR GERAÇÃO",
                ),
                "species": (
                    "RESUMO DAS ESPÉCIES",
                    "HISTÓRICO DE ESPÉCIES",
                    "ESPÉCIES ATUAIS",
                ),
                "diversity": (
                    "RESUMO DA COMPLEXIDADE",
                    "DIVERSIDADE ESTRUTURAL",
                    "HISTÓRICO DE COMPLEXIDADE",
                    "OBSERVAÇÕES DE ESTAGNAÇÃO",
                ),
                "experiments": (
                    "IDENTIFICAÇÃO DO EXPERIMENTO",
                    "RESULTADOS E CONFIGURAÇÃO",
                    "CHECKPOINT E ARMAZENAMENTO",
                ),
                "movement": (
                    "MÉTRICAS DE MOVIMENTO",
                    "POSIÇÃO HORIZONTAL POR PASSO",
                    "VELOCIDADE HORIZONTAL POR PASSO",
                    "LINHA DO TEMPO DA DIREÇÃO",
                    "X:PASSO Y:POSIÇÃO",
                ),
                "jumps": (
                    "MÉTRICAS DE SALTO",
                    "LINHA DO TEMPO DOS SALTOS",
                    "DISTRIBUIÇÃO DE DURAÇÃO",
                    "DISTRIBUIÇÃO DE DESLOCAMENTO",
                ),
                "obstacles": (
                    "RESULTADOS DOS OBSTÁCULOS",
                    "LINHA DO TEMPO DOS ENCONTROS",
                    "DISTRIBUIÇÃO DE DISTÂNCIAS",
                ),
                "enemies": (
                    "MÉTRICAS DE INIMIGOS",
                    "LINHA DO TEMPO DOS ENCONTROS",
                    "DISTRIBUIÇÃO DE DISTÂNCIAS",
                ),
                "behavior": ("PADRÕES DE COMPORTAMENTO", "PADRÕES DETECTADOS:"),
                "comparison": ("COMPARAÇÃO DE EPISÓDIOS", "Desempenho"),
            }
            for view in DASHBOARD_VIEWS:
                records.clear()
                viewer.set_view(view)
                rendered = " ".join(
                    " ".join(text for text, _, _ in records).split()
                )
                for marker in expected[view]:
                    assert marker in rendered, (view, marker, rendered)
                assert "TAB/SETAS: PÁGINA" in rendered
                assert "PGUP/PGDN: TODAS" in rendered
                assert "ENTER: REPLAY" in rendered
                assert "A: COMPARAR" in rendered
                total_views = len(VIEWS) if view in VIEWS else len(DASHBOARD_VIEWS)
                assert (
                    f"TELA {DASHBOARD_VIEWS.index(view) + 1}/{total_views}: "
                    f"{VIEW_LABELS[view]}"
                ) in rendered
                _assert_records_fit(viewer, records)
        finally:
            renderer._text = original
    finally:
        viewer.close()


def test_replay_panel_navigation_and_controls_remain_visible():
    viewer = TrainingViewer(load_config(), fps=120)
    try:
        assert viewer.start_replay(rich_behavior()) is not None
        records, renderer, original = _record_renderer_text(viewer)
        try:
            viewer._draw_side_panel()
            rendered = " ".join(
                " ".join(text for text, _, _ in records).split()
            )
            for marker in (
                "REPLAY DO EPISÓDIO",
                "PASSO: 0/5",
                "PAUSADO | VELOCIDADE: 1X",
                "LINHA DO TEMPO DOS EVENTOS",
                "POSIÇÃO REGISTRADA (ESQUEMA)",
                "ESPAÇO: REPRODUZIR/PAUSAR | ESQ/DIR: PASSO",
                "CIMA/BAIXO/TAB: EVENTO | HOME: REINICIAR",
                "+/-: VELOCIDADE | R: VOLTAR À ANÁLISE",
                "REPLAY | R: VOLTAR | ESPAÇO: REPRODUZIR/PAUSAR",
            ):
                assert marker in rendered, marker
            _assert_records_fit(viewer, records)
        finally:
            renderer._text = original
    finally:
        viewer.close()

def test_training_reporter_observer_receives_total_generation_count(
    small_neat_config, tmp_path
):
    from ai.evolution import EvolutionTrainer

    class Observer:
        total = None

        def set_total_generations(self, value):
            self.total = value

    observer = Observer()
    EvolutionTrainer(
        small_neat_config,
        generations=4,
        checkpoint_dir=tmp_path / "total-generations",
        observer=observer,
    )
    assert observer.total == 4
