from __future__ import annotations

import ast
import os
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame
import pytest

from ai.behavior import (
    PATTERN_IDS,
    EpisodeComparisonEntry,
    MovementEvent,
    analyze_events,
)
from ai.visualizer.training_viewer import (
    DASHBOARD_VIEWS,
    VIEWS,
    TrainingViewer,
)
from ai.visualizer.translations import (
    DEFAULT_LOCALE,
    get_translations,
    normalize_locale,
)
from ai.visualizer.translations import pt_br
from game.config import load_config
from tests.test_behavior_reader import rich_behavior
from tests.test_dashboard_typography import _record_renderer_text, _seed_viewer
from visualization.pixel_font import GLYPHS, GLYPH_HEIGHT, PixelFont


def test_translation_catalog_is_centralized_and_complete():
    assert DEFAULT_LOCALE == "pt_BR"
    assert normalize_locale(None) == "pt_BR"
    assert normalize_locale("pt-BR") == "pt_BR"
    assert normalize_locale("pt_br") == "pt_BR"
    translations = get_translations("pt-BR")
    assert translations is pt_br
    assert translations.CATALOG["views"] is pt_br.VIEW_LABELS
    with pytest.raises(ValueError, match="unsupported dashboard locale"):
        get_translations("en_US")
    with pytest.raises(ValueError, match="non-empty"):
        normalize_locale("  ")

    expected = {
        "overview": "VISÃO GERAL",
        "fitness": "DESEMPENHO",
        "species": "ESPÉCIES",
        "diversity": "DIVERSIDADE",
        "experiments": "EXPERIMENTOS",
        "movement": "MOVIMENTO",
        "jumps": "SALTOS",
        "obstacles": "OBSTÁCULOS",
        "enemies": "INIMIGOS",
        "behavior": "COMPORTAMENTO",
        "comparison": "COMPARAÇÃO",
    }
    assert pt_br.VIEW_LABELS == expected
    assert VIEWS == ("overview", "fitness", "species", "diversity", "experiments")
    assert tuple(DASHBOARD_VIEWS) == tuple(expected)

    source = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "ai"
        / "visualizer"
        / "training_viewer.py"
    ).read_text(encoding="utf-8")
    tree = ast.parse(source)
    used = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not isinstance(func, ast.Attribute):
            continue
        if func.attr in ("_tr", "section") and len(node.args) >= 2:
            section = node.args[0]
            key = node.args[1]
            if isinstance(section, ast.Constant) and isinstance(
                section.value, str
            ) and isinstance(key, ast.Constant) and isinstance(key.value, str):
                used.add((section.value, key.value))
        elif func.attr == "_tr" and len(node.args) >= 2:
            section = node.args[0]
            key = node.args[1]
            if isinstance(section, ast.Constant) and isinstance(
                section.value, str
            ) and isinstance(key, ast.Constant) and isinstance(key.value, str):
                used.add((section.value, key.value))
    assert used
    for section, key in used:
        assert section in pt_br.CATALOG, (section, key)
        assert key in pt_br.CATALOG[section], (section, key)
        assert str(pt_br.CATALOG[section][key]).strip()
    for key in pt_br.AXIS_LABELS:
        assert key
    assert pt_br.CATALOG["views"] == pt_br.VIEW_LABELS


def test_internal_identifiers_and_patterns_remain_unchanged():
    assert VIEWS == ("overview", "fitness", "species", "diversity", "experiments")
    assert DASHBOARD_VIEWS[5:] == (
        "movement",
        "jumps",
        "obstacles",
        "enemies",
        "behavior",
        "comparison",
    )
    assert PATTERN_IDS == (
        "IDLE",
        "BACKTRACKING",
        "REPETITIVE_JUMPING",
        "UNNECESSARY_JUMPING",
        "PROGRESSIVE_MOVEMENT",
    )
    viewer = TrainingViewer(load_config(), fps=120)
    try:
        assert viewer.locale == "pt_BR"
        assert viewer.window.renderer is not None
        for internal in DASHBOARD_VIEWS:
            viewer.set_view(internal)
            assert viewer.view == internal
        with pytest.raises(ValueError, match="unknown dashboard view"):
            viewer.set_view("visao-geral")
    finally:
        viewer.close()


def test_portuguese_glyphs_render_without_fallback():
    accented = "ÁáÂâÃãÀàÉéÊêÍíÓóÔôÕõÚúÇç"
    for char in accented:
        assert char in GLYPHS, char
        glyph = GLYPHS[char]
        assert len(glyph) == GLYPH_HEIGHT
        assert all(len(row) == 5 for row in glyph)
        assert glyph != GLYPHS["?"]
    for sample in (
        "VISÃO GERAL",
        "ESPÉCIES",
        "OBSERVAÇÕES DE ESTAGNAÇÃO",
        "EFICIÊNCIA DO MOVIMENTO",
        "POSIÇÃO REGISTRADA (ESQUEMA)",
        "NÃO DETERMINADOS",
        "REPRODUZIR/PAUSAR",
        "AÇÃO, CORAÇÃO E SOLUÇÃO; NÃO!",
    ):
        for char in sample.upper():
            assert char in GLYPHS, (sample, char)
        font = PixelFont(2)
        surface = font.render(sample, (255, 255, 255))
        assert surface.get_width() > 0
        assert surface.get_height() == GLYPH_HEIGHT * 2
        assert any(
            surface.get_at((x, y)).a > 0
            for x in range(surface.get_width())
            for y in range(surface.get_height())
        )


def test_all_eleven_views_use_portuguese_labels_and_hints(small_neat_config):
    viewer = TrainingViewer(load_config(), fps=120)
    try:
        _seed_viewer(viewer, small_neat_config)
        records, renderer, original = _record_renderer_text(viewer)
        try:
            for view in DASHBOARD_VIEWS:
                records.clear()
                viewer.set_view(view)
                rendered = " ".join(
                    " ".join(text for text, _, _ in records).split()
                )
                assert viewer.view == view
                assert pt_br.VIEW_LABELS[view] in rendered
                assert "TREINAMENTO VISUAL" in rendered
                assert "TAB/SETAS: PÁGINA" in rendered
                assert "PGUP/PGDN: TODAS" in rendered
                assert "ENTER: REPLAY" in rendered
                assert "A: COMPARAR" in rendered
        finally:
            renderer._text = original
    finally:
        viewer.close()


def test_behavior_patterns_explanations_and_stagnation_are_localized():
    events = [
        MovementEvent(step, 0.0, 0.0, 0.0, 0.0, "idle", True, False)
        for step in range(1, 33)
    ]
    behavior = analyze_events(
        events,
        start_x=0.0,
        start_y=0.0,
        timesteps=32,
        max_steps=32,
        seed=4,
    )
    viewer = TrainingViewer(load_config(), fps=120)
    try:
        viewer.set_loaded_episode(behavior)
        pattern = next(
            item for item in behavior.patterns if item.identifier == "IDLE"
        )
        translated = viewer._pattern_explanation(pattern)
        assert "maior sequência parada" in translated
        assert "Longest idle run" not in translated
        assert pattern.identifier == "IDLE"

        analytics = SimpleNamespace(
            stagnation=SimpleNamespace(
                best_fitness_stagnant=True,
                generations_since_best_improvement=12,
                species_count_declining=True,
                species_count_declined_generations=5,
                structural_diversity_declining=False,
                structural_diversity_declined_generations=0,
            )
        )
        warnings = viewer._stagnation_warnings(analytics)
        assert warnings == [
            "O melhor desempenho não melhora há 12 gerações consecutivas.",
            "A quantidade de espécies diminui há 5 gerações consecutivas.",
        ]
    finally:
        viewer.close()


def test_episode_replay_events_controls_and_statuses_are_localized():
    viewer = TrainingViewer(load_config(), fps=120)
    try:
        replay = viewer.start_replay(rich_behavior())
        assert replay is not None
        viewer.replay_marker_index = 1
        records, renderer, original = _record_renderer_text(viewer)
        try:
            viewer._draw_side_panel()
            rendered = " ".join(
                " ".join(text for text, _, _ in records).split()
            )
            for marker in (
                "REPLAY DO EPISÓDIO",
                "PASSO: 0/5",
                "PROGRESSO:",
                "PAUSADO | VELOCIDADE: 1X",
                "LINHA DO TEMPO DOS EVENTOS",
                "OBSTÁCULO SUPERADO",
                "POSIÇÃO REGISTRADA (ESQUEMA)",
                "ESQUEMA APENAS: SEM GEOMETRIA DO MUNDO OU AÇÕES",
                "ESPAÇO: REPRODUZIR/PAUSAR | ESQ/DIR: PASSO",
                "CIMA/BAIXO/TAB: EVENTO | HOME: REINICIAR",
                "+/-: VELOCIDADE | R: VOLTAR À ANÁLISE",
                "REPLAY | R: VOLTAR | ESPAÇO: REPRODUZIR/PAUSAR",
            ):
                assert marker in rendered, (marker, rendered)

            viewer.handle_dashboard_key(pygame.K_SPACE)
            assert replay.playing is True
            assert viewer._tr("replay", "status_playing") == "REPRODUZINDO"
            assert viewer.handle_dashboard_key(pygame.K_RIGHT) is True
            assert replay.current_step == 1
            assert viewer.handle_dashboard_key(pygame.K_LEFT) is True
            assert replay.current_step == 0
            assert viewer.handle_dashboard_key(pygame.K_HOME) is True
            assert replay.current_step == 0
            assert viewer.handle_dashboard_key(pygame.K_r) is True
            assert viewer.replay_active is False
        finally:
            renderer._text = original
    finally:
        viewer.close()


def test_comparison_metrics_unavailable_and_warnings_are_localized():
    viewer = TrainingViewer(load_config(), fps=120)
    try:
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
        records, renderer, original = _record_renderer_text(viewer)
        try:
            viewer.set_view("comparison")
            rendered = " ".join(
                " ".join(text for text, _, _ in records).split()
            )
            for marker in (
                "COMPARAÇÃO DE EPISÓDIOS",
                "MÉTRICA",
                "Desempenho",
                "Progresso",
                "Conclusão",
                "Distância total",
                "Eficiência de mov.",
                "Fração parada",
                "Mov. para trás",
                "Total de saltos",
                "Fração aterrissada",
                "Encontros c/ obst.",
                "Taxa de superação",
                "Taxa de colisão",
                "Encontros c/ inimigos",
                "Colisões confirmadas",
                "Padrões detectados",
                "Contagem de padrões",
                "AVISOS DE COMPATIBILIDADE",
                "indisponível",
            ):
                assert marker in rendered, (marker, rendered)
            original_warning = "configuration fingerprints differ; episodes are not directly equivalent"
            assert "Configurações diferem" in pt_br.comparison_warning(original_warning)
            assert viewer._comparison_cell(True) == "SIM"
            assert viewer._comparison_cell(None) == "-"
        finally:
            renderer._text = original
    finally:
        viewer.close()


def test_experiment_statuses_and_controls_are_localized():
    expected = {
        "CREATED": "CRIADO",
        "RUNNING": "EM EXECUÇÃO",
        "COMPLETED": "CONCLUÍDO",
        "INTERRUPTED": "INTERROMPIDO",
        "FAILED": "FALHOU",
    }
    assert pt_br.STATUS_LABELS == expected
    viewer = TrainingViewer(load_config(), fps=120)
    try:
        viewer.set_experiment(
            {
                "id": "exp-1",
                "name": "teste",
                "status": "COMPLETED",
                "generations_executed": 2,
                "seed": 3,
                "env_seed": 4,
                "max_steps": 100,
                "best_fitness": 1.5,
                "best_progress": 0.5,
                "neat_config_fingerprint": "abc123",
                "latest_checkpoint": "neat-checkpoint-2",
                "checkpoint_dir": "/tmp/exp-1",
                "training_config": {"population_size": 4},
            }
        )
        records, renderer, original = _record_renderer_text(viewer)
        try:
            viewer.set_view("experiments")
            rendered = " ".join(
                " ".join(text for text, _, _ in records).split()
            )
            for marker in (
                "IDENTIFICAÇÃO DO EXPERIMENTO",
                "RESULTADOS E CONFIGURAÇÃO",
                "CHECKPOINT E ARMAZENAMENTO",
                "STATUS: CONCLUÍDO",
                "CONFIGURAÇÃO: abc123",
                "DIRETÓRIO: /tmp/exp-1",
            ):
                assert marker in rendered, (marker, rendered)
        finally:
            renderer._text = original
    finally:
        viewer.close()
