from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from ai.evolution import TrainingResult
from ai import train


def test_train_cli_validates_invalid_arguments(tmp_path, capsys):
    for argv in (
        ["--generations", "0"],
        ["--generations", "-1"],
        ["--generations", "1.5"],
        ["--max-steps", "0"],
        ["--seed", "not-an-int"],
        ["--env-seed", "not-an-int"],
    ):
        with pytest.raises(SystemExit) as exc:
            train.main(argv)
        assert exc.value.code == 2


def test_train_cli_reports_missing_config(tmp_path, capsys):
    missing = tmp_path / "missing.ini"

    with pytest.raises(SystemExit) as exc:
        train.main(["--config", str(missing), "--generations", "1"])

    assert exc.value.code == 2
    assert "config" in capsys.readouterr().err.lower()


def test_train_cli_reports_invalid_config(tmp_path, capsys):
    invalid = tmp_path / "invalid.ini"
    invalid.write_text("not a NEAT configuration", encoding="utf-8")

    with pytest.raises(SystemExit) as exc:
        train.main(["--config", str(invalid), "--generations", "1"])

    assert exc.value.code == 2
    assert "config" in capsys.readouterr().err.lower()


def test_train_cli_runs_short_training_and_prints_best(
    small_neat_config_path, capsys
):
    exit_code = train.main(
        [
            "--config",
            str(small_neat_config_path),
            "--generations",
            "1",
            "--seed",
            "1",
            "--env-seed",
            "0",
            "--max-steps",
            "3",
        ]
    )

    assert exit_code == 0
    output = capsys.readouterr().out
    assert "Generation 0" in output
    assert "best=" in output
    assert "mean=" in output
    assert "species=" in output
    assert "Best genome" in output
    assert "progress=" in output
    assert "completed=" in output


def test_train_cli_returns_interrupted_exit_code(monkeypatch, small_neat_config_path, capsys):
    def interrupted_run(self):
        return TrainingResult(
            generations_run=0,
            stats=(),
            best_genome=None,
            best_generation=None,
            best_fitness=None,
            best_episode=None,
            interrupted=True,
        )

    monkeypatch.setattr(train.EvolutionTrainer, "run", interrupted_run)

    exit_code = train.main(
        [
            "--config",
            str(small_neat_config_path),
            "--generations",
            "1",
            "--max-steps",
            "1",
        ]
    )

    assert exit_code == 130
    assert "interrupted" in capsys.readouterr().out.lower()


def test_train_module_runs_headless_as_subprocess(small_neat_config_path):
    root = Path(__file__).resolve().parents[1]
    run_env = dict(os.environ)
    run_env["PYTHONPATH"] = str(root / "src")
    run_env.pop("DISPLAY", None)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "ai.train",
            "--config",
            str(small_neat_config_path),
            "--generations",
            "1",
            "--seed",
            "1",
            "--env-seed",
            "0",
            "--max-steps",
            "2",
        ],
        cwd=root,
        env=run_env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "Generation 0" in result.stdout
    assert "Best genome" in result.stdout
    assert "Traceback" not in result.stderr
