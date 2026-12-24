from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from ai import train
from ai.experiments import (
    EXPERIMENT_FILENAME,
    load_experiment,
    load_or_adopt_experiment,
)
from ai.persistence import CHECKPOINT_PREFIX, load_metadata


def _args(config_path, *extra):
    return [
        "--config",
        str(config_path),
        "--seed",
        "42",
        "--env-seed",
        "7",
        "--max-steps",
        "3",
        *extra,
    ]


def test_cli_creates_unique_named_experiments_lists_and_compares(
    small_neat_config_path, tmp_path, monkeypatch, capsys
):
    monkeypatch.chdir(tmp_path)
    first = train.main(
        _args(
            small_neat_config_path,
            "--generations",
            "1",
            "--experiment-name",
            "baseline",
        )
    )
    assert first == 0
    capsys.readouterr()

    second = train.main(
        _args(
            small_neat_config_path,
            "--generations",
            "1",
            "--experiment-name",
            "baseline",
        )
    )
    assert second == 0
    capsys.readouterr()

    base = tmp_path / "checkpoints"
    first_store = load_experiment(base / "baseline")
    second_store = load_experiment(base / "baseline-2")
    assert first_store.id != second_store.id
    assert first_store.name == second_store.name == "baseline"
    assert first_store.status == "COMPLETED"
    assert second_store.status == "COMPLETED"
    assert (base / "baseline" / EXPERIMENT_FILENAME).is_file()
    assert (base / "baseline-2" / EXPERIMENT_FILENAME).is_file()
    assert (
        base / "baseline" / f"{CHECKPOINT_PREFIX}1"
    ).is_file()

    assert train.main(["--list-experiments"]) == 0
    listing = capsys.readouterr().out
    assert "Experiments in checkpoints" in listing
    assert "baseline" in listing
    assert "baseline-2" in listing
    assert "COMPLETED" in listing

    comparison_path = tmp_path / "comparison.json"
    assert (
        train.main(
            [
                "--compare-experiments",
                first_store.id,
                second_store.id,
                "--comparison-output",
                str(comparison_path),
            ]
        )
        == 0
    )
    rendered = capsys.readouterr().out
    assert "Experiment comparison" in rendered
    assert "NEAT configuration fingerprint" in rendered
    assert "Best fitness" in rendered
    assert "Completion rate" in rendered
    exported = json.loads(comparison_path.read_text(encoding="utf-8"))
    assert [item["id"] for item in exported["experiments"]] == [
        "baseline",
        "baseline-2",
    ]


def test_cli_creates_explicit_experiment_directory_and_resumes_identity(
    small_neat_config_path, tmp_path, capsys
):
    directory = tmp_path / "manual-experiment"
    assert (
        train.main(
            _args(
                small_neat_config_path,
                "--generations",
                "2",
                "--experiment-dir",
                str(directory),
                "--experiment-name",
                "manual-run",
            )
        )
        == 0
    )
    capsys.readouterr()
    original = load_experiment(directory)
    assert original.id == "manual-experiment"
    assert original.name == "manual-run"
    assert original.record["generations_executed"] == 2
    assert original.status == "COMPLETED"

    checkpoint = directory / f"{CHECKPOINT_PREFIX}1"
    assert (
        train.main(
            [
                "--resume",
                str(checkpoint),
                "--generations",
                "1",
            ]
        )
        == 0
    )
    resumed = load_experiment(directory)
    assert resumed.id == original.id
    assert resumed.name == original.name
    assert resumed.status == "COMPLETED"
    assert resumed.record["generations_executed"] == 2
    assert [
        item["generation"]
        for item in load_metadata(directory)["history"]
    ] == [0, 1]

    with pytest.raises(SystemExit) as exc:
        train.main(
            [
                "--resume",
                str(checkpoint),
                "--generations",
                "1",
                "--experiment-name",
                "different-name",
            ]
        )
    assert exc.value.code == 2
    assert "does not match" in capsys.readouterr().err.lower()
    assert load_experiment(directory).name == "manual-run"


def test_cli_legacy_checkpoint_dir_and_resume_are_backward_compatible(
    small_neat_config_path, tmp_path, capsys
):
    directory = tmp_path / "legacy"
    args = _args(
        small_neat_config_path,
        "--generations",
        "2",
        "--checkpoint-dir",
        str(directory),
    )
    assert train.main(args) == 0
    capsys.readouterr()
    assert not (directory / EXPERIMENT_FILENAME).exists()
    assert load_metadata(directory)["current_generation"] == 2

    assert (
        train.main(
            [
                "--resume",
                str(directory / f"{CHECKPOINT_PREFIX}2"),
                "--generations",
                "1",
            ]
        )
        == 0
    )
    capsys.readouterr()
    adopted = load_experiment(directory)
    assert adopted.id == "legacy"
    assert adopted.status == "COMPLETED"
    assert load_metadata(directory)["current_generation"] == 3


def test_cli_rejects_mixing_experiment_and_comparison_actions(
    tmp_path, small_neat_config_path, capsys
):
    with pytest.raises(SystemExit) as exc:
        train.main(
            [
                "--list-experiments",
                "--compare-experiments",
                "one",
                "two",
            ]
        )
    assert exc.value.code == 2
    assert "cannot be combined" in capsys.readouterr().err

    with pytest.raises(SystemExit) as exc:
        train.main(
            _args(
                small_neat_config_path,
                "--experiment-name",
                "bad",
                "--experiment-dir",
                str(tmp_path / "a"),
                "--checkpoint-dir",
                str(tmp_path / "b"),
            )
        )
    assert exc.value.code == 2
    assert "same directory" in capsys.readouterr().err


def test_cli_experiment_commands_and_training_stay_headless_without_pygame(
    small_neat_config_path, tmp_path
):
    root = Path(__file__).resolve().parents[1]
    run_env = dict(os.environ)
    run_env["PYTHONPATH"] = str(root / "src")
    run_env.pop("DISPLAY", None)
    base = tmp_path / "experiments"
    script = "\n".join(
        [
            "import sys",
            "from ai import train",
            f"assert train.main({['--config', str(small_neat_config_path), '--generations', '1', '--seed', '3', '--env-seed', '2', '--max-steps', '2', '--experiment-name', 'headless', '--experiments-dir', str(base)]!r}) == 0",
            f"assert train.main(['--list-experiments', '--experiments-dir', {str(base)!r}]) == 0",
            f"assert train.main(['--compare-experiments', 'headless', 'headless', '--experiments-dir', {str(base)!r}]) == 0",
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
    assert "Experiments in" in result.stdout
    assert "Experiment comparison" in result.stdout
    assert "Traceback" not in result.stderr
    assert load_or_adopt_experiment(base / "headless").status == "COMPLETED"
