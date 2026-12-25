from __future__ import annotations

import re

LOCALE = "pt_BR"

COMMON = {
    "window_title": "Super Mario World NEAT - Treinamento",
    "title": "TREINAMENTO VISUAL",
    "paused": "PAUSADO",
    "space_resume": "ESPAÇO: CONTINUAR",
    "esc_stop_speed": "ESC: PARAR  +/-: VELOCIDADE",
    "yes": "SIM",
    "no": "NÃO",
    "unavailable": "INDISPONÍVEL",
    "calculating": "CALCULANDO",
    "dead": "MORTO",
    "alive": "VIVO",
    "calculating_duration": "CALCULANDO",
    "steps": "PASSOS",
    "step": "PASSO",
    "seed": "SEED",
    "done": "CONCLUÍDO",
    "no_history": "SEM HISTÓRICO AINDA",
    "no_recorded_data": "SEM DADOS REGISTRADOS",
    "no_events": "NENHUM EVENTO REGISTRADO",
    "no_movement_samples": "SEM AMOSTRAS DE MOVIMENTO",
    "no_species_analytics": "AINDA SEM ANÁLISE DE ESPÉCIES",
    "no_analytics_warnings": "SEM OBSERVAÇÕES DE ESTAGNAÇÃO",
    "no_behavior_episode": "NENHUM EPISÓDIO DE COMPORTAMENTO DISPONÍVEL",
    "no_experiment_metadata": "SEM METADADOS DE EXPERIMENTO",
    "legacy_training_session": "SESSÃO DE TREINAMENTO LEGADA",
    "no_replay_loaded": "NENHUM REPLAY CARREGADO",
    "press_r_return": "PRESSIONE R PARA VOLTAR",
    "selected_episode": "episódio selecionado",
    "episode_prefix": "EPISÓDIO",
    "no_compatibility_warnings": "SEM AVISOS DE COMPATIBILIDADE",
    "compatibility_warnings": "AVISOS DE COMPATIBILIDADE",
    "warnings_count": "{count} PROBLEMA(S)",
    "unavailable_rates_note": "TAXAS INDISPONÍVEIS APARECEM COMO '-', NÃO ZERO",
    "no_collision_not_avoidance": "SEM COLISÃO NÃO É DESVIO INTENCIONAL",
    "no_obstacle_encounters": "SEM ENCONTROS COM OBSTÁCULOS",
    "no_enemy_encounters": "SEM ENCONTROS COM INIMIGOS",
    "no_landed_jump_durations": "SEM DURAÇÃO DE SALTOS COM ATERRISSAGEM",
    "no_landed_jump_displacements": "SEM DESLOCAMENTO DE SALTOS COM ATERRISSAGEM",
}

NAVIGATION = {
    "legacy_badge": "TELA {index}/{total}: {view}",
    "all_badge": "TELA {index}/{total}: {view}",
    "footer_page": "TAB/SETAS: PÁGINA | PGUP/PGDN: TODAS | 1-9,0,C: TELA",
    "footer_actions": "G: GERAÇÃO | [ ]: EPISÓDIO | ENTER: REPLAY | A: COMPARAR",
}

VIEW_LABELS = {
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

AXIS_LABELS = {
    "step": "PASSO",
    "gen": "GER",
    "value": "VALOR",
    "position": "POSIÇÃO",
    "velocity": "VELOCIDADE",
    "fitness": "DESEMPENHO",
    "species": "ESPÉCIES",
    "avg_complexity": "COMPLEXIDADE MÉDIA",
    "jump": "SALTO",
    "steps": "PASSOS",
    "distance": "DISTÂNCIA",
    "encounter": "ENCONTRO",
    "event": "EVENTO",
    "index": "ÍNDICE",
}

STATE_LABELS = {
    "SMALL": "PEQUENO",
    "BIG": "GRANDE",
    "FIRE": "FOGO",
    "PLAYING": "JOGANDO",
    "DEAD": "MORTO",
    "COMPLETED": "CONCLUÍDO",
    "GAME_OVER": "FIM DE JOGO",
    "GAME_COMPLETE": "CAMPANHA CONCLUÍDA",
    "DONE": "CONCLUÍDO",
    "PAUSED": "PAUSADO",
}

DIRECTION_LABELS = {
    "right": "DIREITA",
    "left": "ESQUERDA",
    "idle": "PARADO",
}

STATUS_LABELS = {
    "CREATED": "CRIADO",
    "RUNNING": "EM EXECUÇÃO",
    "COMPLETED": "CONCLUÍDO",
    "INTERRUPTED": "INTERROMPIDO",
    "FAILED": "FALHOU",
}

OVERVIEW = {
    "current_agent": "AGENTE ATUAL",
    "genome": "GENOMA",
    "fitness": "DESEMPENHO",
    "progress": "PROGRESSO",
    "steps": "PASSOS",
    "distance": "DISTÂNCIA",
    "player_state": "ESTADO DO JOGADOR",
    "training": "TREINAMENTO",
    "generation": "GERAÇÃO",
    "total_generations": "TOTAL DE GERAÇÕES",
    "population": "POPULAÇÃO",
    "evaluated": "AVALIADOS",
    "episode_status": "STATUS DO EPISÓDIO",
    "status": "STATUS",
    "completed": "CONCLUÍDO",
    "duration": "DURAÇÃO",
    "duration_steps": "{steps} PASSOS",
    "generation_statistics": "ESTATÍSTICAS DA GERAÇÃO",
    "best_fitness": "MELHOR DESEMPENHO",
    "mean_fitness": "DESEMPENHO MÉDIO",
    "best_progress": "MAIOR PROGRESSO",
    "completion": "CONCLUSÕES",
    "species_count": "QUANTIDADE DE ESPÉCIES",
    "history_chart": "HISTÓRICO DE DESEMPENHO E PROGRESSO",
    "legend_best": "MELHOR",
    "legend_mean": "MÉDIA",
    "legend_progress": "PROGRESSO%",
}

FITNESS = {
    "summary": "RESUMO DE DESEMPENHO",
    "generation": "GERAÇÃO",
    "best": "MELHOR",
    "mean": "MÉDIA",
    "minimum": "MÍNIMO",
    "std_dev": "DESVIO PADRÃO",
    "improvement": "EVOLUÇÃO",
    "completion_rate": "TAXA DE CONCLUSÃO",
    "trends": "TENDÊNCIAS E CONCLUSÕES",
    "chart_title": "DESEMPENHO POR GERAÇÃO",
    "legend_best": "MELHOR",
    "legend_mean": "MÉDIA",
    "legend_min": "MÍNIMO",
}

SPECIES = {
    "summary": "RESUMO DAS ESPÉCIES",
    "species_count": "QUANTIDADE DE ESPÉCIES",
    "largest": "MAIOR ESPÉCIE",
    "smallest": "MENOR ESPÉCIE",
    "average_size": "TAMANHO MÉDIO",
    "appearing_disappeared": "SURGIRAM/DESAPARECERAM",
    "chart_title": "HISTÓRICO DE ESPÉCIES",
    "legend_species": "ESPÉCIES",
    "latest": "ESPÉCIES ATUAIS",
    "row_id": "ID {id}:",
    "row_size": "TAMANHO {value}",
    "row_best": "MELHOR {value}",
    "row_age": "IDADE {value}",
    "row_stagnation": "ESTAGNADA {value}",
}

DIVERSITY = {
    "complexity_summary": "RESUMO DA COMPLEXIDADE",
    "structural_diversity": "DIVERSIDADE ESTRUTURAL",
    "avg_nodes": "MÉDIA DE NÓS",
    "avg_connections": "MÉDIA DE CONEXÕES",
    "node_range": "FAIXA DE NÓS",
    "connection_range": "FAIXA DE CONEXÕES",
    "distinct_structures": "ESTRUTURAS DISTINTAS",
    "structure_ratio": "PROPORÇÃO DE ESTRUTURAS",
    "species_entropy": "ENTROPIA DAS ESPÉCIES",
    "chart_title": "HISTÓRICO DE COMPLEXIDADE",
    "legend_nodes": "NÓS",
    "legend_connections": "CONEXÕES",
    "stagnation": "OBSERVAÇÕES DE ESTAGNAÇÃO",
}

EXPERIMENTS = {
    "metadata_card": "METADADOS DO EXPERIMENTO",
    "identity_card": "IDENTIFICAÇÃO DO EXPERIMENTO",
    "results_card": "RESULTADOS E CONFIGURAÇÃO",
    "storage_card": "CHECKPOINT E ARMAZENAMENTO",
    "id": "ID",
    "name": "NOME",
    "status": "STATUS",
    "generations": "GERAÇÕES",
    "best_fitness": "MELHOR DESEMPENHO",
    "best_progress": "MAIOR PROGRESSO",
    "training_seed": "SEED DE TREINAMENTO",
    "env_seed": "SEED DO AMBIENTE",
    "max_steps": "LIMITE DE PASSOS",
    "population": "POPULAÇÃO",
    "config": "CONFIGURAÇÃO",
    "checkpoint": "CHECKPOINT",
    "directory": "DIRETÓRIO",
}

BEHAVIOR_HEADER = {
    "episode": "EPISÓDIO: {label}",
    "steps_seed_done": "PASSOS: {steps} | SEED: {seed} | CONCLUÍDO: {done}",
}

MOVEMENT = {
    "metrics_card": "MÉTRICAS DE MOVIMENTO",
    "total_displacement": "DESLOCAMENTO TOTAL",
    "total_distance": "DISTÂNCIA TOTAL",
    "avg_velocity": "VELOCIDADE MÉDIA",
    "max_velocity": "VELOCIDADE MÁXIMA",
    "moving_steps": "PASSOS EM MOVIMENTO",
    "idle_steps": "PASSOS PARADOS",
    "backward_steps": "PASSOS PARA TRÁS",
    "efficiency": "EFICIÊNCIA DO MOVIMENTO",
    "position_chart": "POSIÇÃO HORIZONTAL POR PASSO",
    "velocity_chart": "VELOCIDADE HORIZONTAL POR PASSO",
    "direction_chart": "LINHA DO TEMPO DA DIREÇÃO",
    "summary": "EM MOVIMENTO {moving} | PARADO {idle} | PARA TRÁS {backward}",
    "direction_rows": "D,P,E",
}

JUMPS = {
    "metrics_card": "MÉTRICAS DE SALTO",
    "total": "TOTAL DE SALTOS",
    "landed": "SALTOS COM ATERRISSAGEM",
    "unlanded": "SALTOS SEM ATERRISSAGEM",
    "avg_duration": "DURAÇÃO MÉDIA COM ATERRISSAGEM",
    "max_duration": "DURAÇÃO MÁXIMA",
    "releases": "SOLTURAS DE SALTO",
    "avg_displacement": "DESLOCAMENTO MÉDIO DO SALTO",
    "frequency": "FREQUÊNCIA DE SALTOS",
    "outcomes": "RESULTADOS DOS SALTOS",
    "outcomes_value": "ATER. {landed} | SEM ATER. {unlanded} | MORTE {death}",
    "timeline": "LINHA DO TEMPO DOS SALTOS",
    "duration_distribution": "DISTRIBUIÇÃO DE DURAÇÃO",
    "displacement_distribution": "DISTRIBUIÇÃO DE DESLOCAMENTO",
}

OBSTACLES = {
    "outcomes_card": "RESULTADOS DOS OBSTÁCULOS",
    "encounters": "ENCONTROS COM OBSTÁCULOS",
    "passed": "SUPERADOS",
    "collisions": "COLISÕES",
    "unresolved": "NÃO DETERMINADOS",
    "pass_rate": "TAXA DE SUPERAÇÃO",
    "collision_rate": "TAXA DE COLISÃO",
    "min_distance": "DISTÂNCIA MÍNIMA",
    "avg_distance": "DISTÂNCIA MÉDIA",
    "max_distance": "DISTÂNCIA MÁXIMA",
    "timeline": "LINHA DO TEMPO DOS ENCONTROS",
    "distance_distribution": "DISTRIBUIÇÃO DE DISTÂNCIAS",
}

ENEMIES = {
    "metrics_card": "MÉTRICAS DE INIMIGOS",
    "encounters": "ENCONTROS COM INIMIGOS",
    "confirmed_collisions": "COLISÕES CONFIRMADAS",
    "stomps": "INIMIGOS DERROTADOS POR SALTO",
    "damage": "DANO RECEBIDO",
    "no_collision": "SEM COLISÃO",
    "other": "OUTRAS INTERAÇÕES",
    "unresolved": "NÃO DETERMINADOS",
    "min_distance": "DISTÂNCIA MÍNIMA",
    "avg_distance": "DISTÂNCIA MÉDIA",
    "confirmed_avoidances": "DESVIOS CONFIRMADOS",
    "timeline": "LINHA DO TEMPO DOS ENCONTROS",
    "distance_distribution": "DISTRIBUIÇÃO DE DISTÂNCIAS",
}

BEHAVIOR = {
    "card": "PADRÕES DE COMPORTAMENTO",
    "summary": "PADRÕES DETECTADOS: {detected} | TIPOS OBSERVADOS: {observed}",
    "detected": "{identifier}: DETECTADO x{count} | PASSOS {start}-{end}",
    "not_detected": "{identifier}: NÃO DETECTADO",
    "supporting_metrics": "MÉTRICAS DE APOIO: {metrics}",
    "more_occurrences": "+{remaining} MAIS OCORRÊNCIA(S); VER LINHA DO TEMPO DO ARTEFATO",
}

COMPARISON = {
    "card": "COMPARAÇÃO DE EPISÓDIOS",
    "metric_column": "MÉTRICA",
    "no_episodes": "NENHUM EPISÓDIO SELECIONADO PARA COMPARAÇÃO",
    "select_hint": "SELECIONE EPISÓDIO E PRESSIONE A PARA ADICIONAR",
    "compare_hint": "COMPARE VÁRIOS EPISÓDIOS/GENOMAS",
    "showing": "EXIBINDO 2 DE {total}",
    "episode_header": "EP{index}:{name}",
}

COMPARISON_FIELDS = {
    "fitness": "Desempenho",
    "progress": "Progresso",
    "completed": "Conclusão",
    "total_distance": "Distância total",
    "movement_efficiency": "Eficiência de mov.",
    "idle_fraction": "Fração parada",
    "backward_steps": "Mov. para trás",
    "jump_count": "Total de saltos",
    "landed_jump_fraction": "Fração aterrissada",
    "obstacle_encounters": "Encontros c/ obst.",
    "obstacle_pass_rate": "Taxa de superação",
    "obstacle_collision_rate": "Taxa de colisão",
    "enemy_encounters": "Encontros c/ inimigos",
    "enemy_confirmed_collisions": "Colisões confirmadas",
    "patterns": "Padrões detectados",
    "pattern_counts": "Contagem de padrões",
}

REPLAY = {
    "title": "REPLAY DO EPISÓDIO",
    "episode": "EPISÓDIO: {label}",
    "step_progress": "PASSO: {step}/{total} | PROGRESSO: {progress}",
    "status_speed": "{status} | VELOCIDADE: {speed}X",
    "status_playing": "REPRODUZINDO",
    "status_paused": "PAUSADO",
    "position_line": "X: {x} Y: {y} | DIR: {direction} | SOLO: {grounded}",
    "position_unavailable": "POSIÇÃO INDISPONÍVEL NO PASSO {step}",
    "event_timeline": "LINHA DO TEMPO DOS EVENTOS",
    "event_select": "EVENTO: SELECIONE COM CIMA/BAIXO",
    "event_line": "EVENTO: {label} | PASSO {step}",
    "position_event": "POSIÇÃO: X {x} Y {y}",
    "metadata": "METADADOS: {metadata}",
    "position_schematic": "POSIÇÃO REGISTRADA (ESQUEMA)",
    "schematic_note": "ESQUEMA APENAS: SEM GEOMETRIA DO MUNDO OU AÇÕES",
    "samples_markers": "AMOSTRAS REGISTRADAS: {samples} | MARCADORES DE EVENTOS: {markers}",
    "controls_play": "ESPAÇO: REPRODUZIR/PAUSAR | ESQ/DIR: PASSO",
    "controls_events": "CIMA/BAIXO/TAB: EVENTO | HOME: REINICIAR",
    "controls_speed": "+/-: VELOCIDADE | R: VOLTAR À ANÁLISE",
    "position_note": "POSIÇÃO EXIBIDA APENAS QUANDO REGISTRADA NO PASSO",
    "footer": "REPLAY | R: VOLTAR | ESPAÇO: REPRODUZIR/PAUSAR",
    "no_movement_samples": "SEM AMOSTRAS DE MOVIMENTO REGISTRADAS",
    "start_only": "APENAS INÍCIO; SEM AMOSTRAS DE PASSOS",
}

EVENT_LABELS = {
    "jump_start": "INÍCIO DO SALTO",
    "jump_release": "SOLTURA DO SALTO",
    "jump_landing": "POUSO DO SALTO",
    "obstacle_encounter": "OBSTÁCULO {outcome}",
    "enemy_encounter": "INIMIGO {outcome}",
    "episode_death": "MORTE",
    "episode_completion": "CONCLUSÃO DA FASE",
    "episode_termination": "TÉRMINO {reason}",
}

EVENT_OUTCOME_LABELS = {
    "passed": "SUPERADO",
    "collided": "COLISÃO",
    "unresolved": "INDETERMINADO",
    "stomp": "DERROTADO POR SALTO",
    "damage": "DANO RECEBIDO",
    "no_collision": "SEM COLISÃO",
    "other_interaction": "OUTRA INTERAÇÃO",
}

TERMINATION_REASON_LABELS = {
    "death": "MORTE",
    "completion": "CONCLUSÃO",
    "max_steps": "LIMITE DE PASSOS",
    "terminated": "ENCERRADO",
}

PATTERN_DESCRIPTIONS = {
    "IDLE": "Período prolongado com velocidade horizontal mínima.",
    "BACKTRACKING": "Movimento recorrente para trás com pouco avanço líquido.",
    "REPETITIVE_JUMPING": "Saltos repetidos em uma janela curta de passos.",
    "UNNECESSARY_JUMPING": "Saltos com baixo deslocamento sem encontro próximo; heurística observável, não intenção.",
    "PROGRESSIVE_MOVEMENT": "Avanço consistente para frente com deslocamento líquido relevante.",
}

PATTERN_EXPLANATION_TEMPLATES = {
    "IDLE": (
        "A maior sequência parada teve {longest_idle_steps} passos; "
        "{idle_steps} de {sample_count} amostras ficaram no limite de velocidade "
        "{velocity_threshold:.4f}."
    ),
    "BACKTRACKING": (
        "{backward_steps} de {sample_count} amostras foram para trás "
        "(fração {backward_fraction:.3f}) com deslocamento líquido "
        "{net_horizontal_displacement:.2f}."
    ),
    "REPETITIVE_JUMPING": (
        "{count} saltos ocorreram em {steps} passos "
        "(limite da janela {window})."
    ),
    "UNNECESSARY_JUMPING": (
        "{qualifying_jumps} saltos com aterrissagem tiveram deslocamento horizontal "
        "<= {horizontal_displacement_threshold:.2f} sem encontro com obstáculo/inimigo "
        "em {context_steps} passos; esta é uma heurística observável, não uma "
        "afirmação de intenção."
    ),
    "PROGRESSIVE_MOVEMENT": (
        "O deslocamento horizontal líquido foi {net_horizontal_displacement:.2f} "
        "com {forward_steps} de {sample_count} amostras para frente "
        "(fração {forward_fraction:.3f})."
    ),
}

_REPETITIVE_PATTERN = re.compile(
    r"^(\d+) jumps occurred within (\d+) steps \(window threshold (\d+)\.\)$"
)

COMPARISON_WARNING_LABELS = {
    "configuration fingerprints differ; episodes are not directly equivalent": (
        "Configurações diferem; episódios não são diretamente equivalentes."
    ),
    "configuration fingerprints are unavailable; compatibility cannot be confirmed": (
        "Configuração indisponível; compatibilidade não confirmada."
    ),
    "one or more episode seeds are unavailable; compatibility cannot be confirmed": (
        "Seed de episódio indisponível; compatibilidade não confirmada."
    ),
    "episodes have different seeds; comparisons may not be directly equivalent": (
        "Seeds diferentes; comparações podem não ser diretamente equivalentes."
    ),
    "episodes have different maximum step limits; comparisons may not be directly equivalent": (
        "Limites de passos diferem; comparações podem não ser equivalentes."
    ),
    "episodes have different recorded episode lengths; comparisons may not be directly equivalent": (
        "Durações registradas diferem; comparações podem não ser equivalentes."
    ),
    "fitness or progress is unavailable in behavior artifacts; unavailable values are shown as unavailable rather than zero": (
        "Desempenho/progresso indisponível; não exibir indisponível como zero."
    ),
}

STAGNATION_WARNING_TEMPLATES = {
    "best": (
        "O melhor desempenho não melhora há {count} gerações consecutivas."
    ),
    "species": (
        "A quantidade de espécies diminui há {count} gerações consecutivas."
    ),
    "structural": (
        "A diversidade estrutural diminui há {count} gerações consecutivas."
    ),
}

CATALOG = {
    "common": COMMON,
    "navigation": NAVIGATION,
    "views": VIEW_LABELS,
    "axes": AXIS_LABELS,
    "states": STATE_LABELS,
    "status": STATUS_LABELS,
    "directions": DIRECTION_LABELS,
    "overview": OVERVIEW,
    "fitness": FITNESS,
    "species": SPECIES,
    "diversity": DIVERSITY,
    "experiments": EXPERIMENTS,
    "behavior_header": BEHAVIOR_HEADER,
    "movement": MOVEMENT,
    "jumps": JUMPS,
    "obstacles": OBSTACLES,
    "enemies": ENEMIES,
    "behavior": BEHAVIOR,
    "comparison": COMPARISON,
    "comparison_fields": COMPARISON_FIELDS,
    "replay": REPLAY,
}


def _localized_state(raw) -> str:
    text = str(raw)
    return STATE_LABELS.get(text.upper(), text)


def state_label(value) -> str:
    return _localized_state(value)


def status_label(value) -> str:
    if value is None:
        return "-"
    text = str(value)
    return STATUS_LABELS.get(text.upper(), text)


def event_label(event) -> str:
    kind = event.kind
    if kind in ("jump_start", "jump_release", "jump_landing"):
        return EVENT_LABELS[kind]
    if kind in ("episode_death", "episode_completion"):
        return EVENT_LABELS[kind]
    if kind in ("obstacle_encounter", "enemy_encounter"):
        raw_outcome = str(event.outcome)
        outcome = EVENT_OUTCOME_LABELS.get(raw_outcome, raw_outcome.upper())
        return EVENT_LABELS[kind].format(outcome=outcome)
    if kind == "episode_termination":
        reason = event.reason
        rendered = (
            TERMINATION_REASON_LABELS.get(reason, str(reason).upper())
            if reason is not None
            else ""
        )
        return EVENT_LABELS[kind].format(reason=rendered).strip()
    return str(kind).upper()


def pattern_explanation(identifier: str, pattern, behavior) -> str:
    metrics = pattern.metrics
    sample_count = behavior.movement.sample_count
    if identifier == "REPETITIVE_JUMPING":
        match = _REPETITIVE_PATTERN.match(str(pattern.explanation))
        if match is not None:
            count, steps, window = match.groups()
            values = {"count": count, "steps": steps, "window": window}
        else:
            values = {
                "count": metrics.get("jumps_in_window", 0),
                "steps": metrics.get("window_steps", 0),
                "window": metrics.get("window_steps", 0),
            }
        return PATTERN_EXPLANATION_TEMPLATES[identifier].format(**values)
    template = PATTERN_EXPLANATION_TEMPLATES.get(identifier)
    if template is None:
        return str(pattern.explanation)
    values = dict(metrics)
    values["sample_count"] = sample_count
    try:
        return template.format(**values)
    except (KeyError, TypeError, ValueError):
        return str(pattern.explanation)


def stagnation_warnings(analytics) -> list[str]:
    if analytics is None:
        return []
    stagnation = analytics.stagnation
    warnings = []
    if stagnation.best_fitness_stagnant:
        warnings.append(
            STAGNATION_WARNING_TEMPLATES["best"].format(
                count=stagnation.generations_since_best_improvement
            )
        )
    if stagnation.species_count_declining:
        warnings.append(
            STAGNATION_WARNING_TEMPLATES["species"].format(
                count=stagnation.species_count_declined_generations
            )
        )
    if stagnation.structural_diversity_declining:
        warnings.append(
            STAGNATION_WARNING_TEMPLATES["structural"].format(
                count=stagnation.structural_diversity_declined_generations
            )
        )
    return warnings


def comparison_warning(warning: str) -> str:
    text = str(warning)
    return COMPARISON_WARNING_LABELS.get(text, text)


def comparison_warnings(warnings) -> list[str]:
    return [comparison_warning(item) for item in warnings]
