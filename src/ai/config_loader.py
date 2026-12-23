from __future__ import annotations

from pathlib import Path

import neat

from game.action_controller import ACTION_COUNT
from game.observation import OBSERVATION_SIZE

DEFAULT_NEAT_CONFIG = Path(__file__).resolve().parents[2] / "config" / "neat.ini"


class NeatConfigurationError(ValueError):
    pass


def validate_neat_config(
    config: neat.Config,
    *,
    expected_inputs: int = OBSERVATION_SIZE,
    expected_outputs: int = ACTION_COUNT,
) -> neat.Config:
    if not isinstance(config, neat.Config):
        raise NeatConfigurationError("expected a neat.Config instance")
    genome_config = config.genome_config
    if genome_config.num_inputs != expected_inputs:
        raise NeatConfigurationError(
            f"NEAT config defines {genome_config.num_inputs} inputs, "
            f"expected {expected_inputs} observations"
        )
    if genome_config.num_outputs != expected_outputs:
        raise NeatConfigurationError(
            f"NEAT config defines {genome_config.num_outputs} outputs, "
            f"expected {expected_outputs} actions"
        )
    if config.pop_size < 1:
        raise NeatConfigurationError(
            f"NEAT population size must be at least 1, got {config.pop_size}"
        )
    if genome_config.num_hidden < 0:
        raise NeatConfigurationError(
            f"NEAT hidden node count cannot be negative, got {genome_config.num_hidden}"
        )
    if not genome_config.feed_forward:
        raise NeatConfigurationError(
            "NEAT config must enable feed_forward networks"
        )
    return config


def load_neat_config(
    path: str | Path | None = None,
    *,
    expected_inputs: int = OBSERVATION_SIZE,
    expected_outputs: int = ACTION_COUNT,
) -> neat.Config:
    config_path = DEFAULT_NEAT_CONFIG if path is None else Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"NEAT configuration file not found: {config_path}")
    try:
        config = neat.Config(
            neat.DefaultGenome,
            neat.DefaultReproduction,
            neat.DefaultSpeciesSet,
            neat.DefaultStagnation,
            str(config_path),
        )
    except Exception as exc:
        raise NeatConfigurationError(
            f"invalid NEAT configuration file {config_path}: {exc}"
        ) from exc
    return validate_neat_config(
        config,
        expected_inputs=expected_inputs,
        expected_outputs=expected_outputs,
    )
