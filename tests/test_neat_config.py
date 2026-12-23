from __future__ import annotations

from pathlib import Path

import neat
import pytest

from ai.config_loader import (
    DEFAULT_NEAT_CONFIG,
    NeatConfigurationError,
    load_neat_config,
    validate_neat_config,
)
from game.action_controller import ACTION_COUNT
from game.observation import OBSERVATION_SIZE


def _variant(tmp_path, old, new):
    source = DEFAULT_NEAT_CONFIG.read_text(encoding="utf-8")
    assert old in source
    path = tmp_path / "neat.ini"
    path.write_text(source.replace(old, new, 1), encoding="utf-8")
    return path


def test_default_neat_config_loads_with_expected_initial_values():
    config = load_neat_config()

    assert config.pop_size == 100
    assert config.fitness_criterion == "max"
    assert config.genome_config.num_inputs == OBSERVATION_SIZE == 14
    assert config.genome_config.num_outputs == ACTION_COUNT == 4
    assert config.genome_config.num_hidden == 0
    assert config.genome_config.feed_forward is True
    assert config.genome_config.initial_connection == "full_direct"
    assert config.genome_config.activation_default == "sigmoid"
    assert config.genome_config.aggregation_default == "sum"
    assert config.seed == 0


def test_loaded_config_is_compatible_with_installed_neat():
    config = load_neat_config()

    assert validate_neat_config(config) is config
    assert config.genome_config.input_keys == [-1, -2, -3, -4, -5, -6, -7,
                                               -8, -9, -10, -11, -12, -13, -14]
    assert config.genome_config.output_keys == [0, 1, 2, 3]


def test_installed_neat_version_matches_pinned_requirement():
    requirements = (
        Path(__file__).resolve().parents[1] / "requirements.txt"
    ).read_text(encoding="utf-8")
    pinned = next(
        line.split("==", 1)[1].strip()
        for line in requirements.splitlines()
        if line.strip().startswith("neat-python==")
    )

    assert neat.__version__ == pinned == "2.0.0"


def test_missing_config_file_has_clear_error(tmp_path):
    missing = tmp_path / "missing.ini"

    with pytest.raises(FileNotFoundError, match="missing.ini"):
        load_neat_config(missing)


def test_invalid_input_count_is_rejected(tmp_path):
    path = _variant(tmp_path, "num_inputs = 14", "num_inputs = 13")

    with pytest.raises(NeatConfigurationError, match="13 inputs"):
        load_neat_config(path)


def test_invalid_output_count_is_rejected(tmp_path):
    path = _variant(tmp_path, "num_outputs = 4", "num_outputs = 3")

    with pytest.raises(NeatConfigurationError, match="3 outputs"):
        load_neat_config(path)


def test_invalid_population_size_is_rejected(tmp_path):
    path = _variant(tmp_path, "pop_size = 100", "pop_size = 0")

    with pytest.raises(NeatConfigurationError, match="at least 1"):
        load_neat_config(path)


def test_negative_hidden_node_count_is_rejected(tmp_path):
    path = _variant(tmp_path, "num_hidden = 0", "num_hidden = -1")

    with pytest.raises(NeatConfigurationError, match="hidden node count"):
        load_neat_config(path)


def test_recurrent_configuration_is_rejected(tmp_path):
    path = _variant(tmp_path, "feed_forward = True", "feed_forward = False")

    with pytest.raises(NeatConfigurationError, match="feed_forward"):
        load_neat_config(path)


def test_missing_required_parameter_is_reported(tmp_path):
    path = _variant(tmp_path, "fitness_threshold = 1000000.0\n", "")

    with pytest.raises(NeatConfigurationError, match="fitness_threshold"):
        load_neat_config(path)


def test_unknown_parameter_is_reported(tmp_path):
    path = _variant(tmp_path, "seed = 0", "seed = 0\nmade_up_parameter = 1")

    with pytest.raises(NeatConfigurationError, match="made_up_parameter"):
        load_neat_config(path)


def test_missing_required_section_is_reported(tmp_path):
    path = _variant(
        tmp_path,
        "[DefaultSpeciesSet]\ncompatibility_threshold = 3.0\n",
        "",
    )

    with pytest.raises(NeatConfigurationError):
        load_neat_config(path)
