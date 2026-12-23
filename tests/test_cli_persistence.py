from __future__ import annotations

from pathlib import Path

import pytest

from ai import train
from ai.agent_runner import EpisodeResult
from ai.config_loader import load_neat_config
from ai.evolution import TrainingResult
from ai.persistence import (
    CHECKPOINT_PREFIX,
    METADATA_FILENAME,
    load_best_genome,
    load_metadata,
)


def _checkpoint(directory: Path, generation: int) -> Path:
    return directory / f"{CHECKPOINT_PREFIX}{generation}"


def _new_training_args(config_path: Path, directory: Path, **overrides):
    args = [
        "--config",
        str(config_path),
        "--generations",
        "2",
        "--seed",
        "11",
        "--env-seed",
        "5",
        "--max-steps",
        "4",
        "--checkpoint-dir",
        str(directory),
    ]
    for flag, value in overrides.items():
        args.extend([flag, str(value)])
    return args


def test_cli_uses_default_checkpoint_directory_and_explicit_interval(
    monkeypatch, small_neat_config_path, tmp_path, capsys
):
    monkeypatch.chdir(tmp_path)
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
            "2",
        ]
    )

    assert exit_code == 0
    directory = tmp_path / "checkpoints"
    assert _checkpoint(directory, 1).is_file()
    metadata = load_metadata(directory)
    assert metadata["current_generation"] == 1
    output = capsys.readouterr().out
    assert "Generation 0" in output
    assert "Best genome" in output

    interval_dir = tmp_path / "interval"
    assert (
        train.main(_new_training_args(small_neat_config_path, interval_dir) + ["--checkpoint-every", "2"])
        == 0
    )
    assert not _checkpoint(interval_dir, 1).exists()
    assert _checkpoint(interval_dir, 2).is_file()
    assert load_metadata(interval_dir)["checkpoint_every"] == 2
    capsys.readouterr()


def test_cli_resume_runs_additional_generations_and_inherits_settings(
    small_neat_config_path, tmp_path, capsys
):
    directory = tmp_path / "resume-cli"
    assert train.main(_new_training_args(small_neat_config_path, directory)) == 0
    capsys.readouterr()
    before = {
        path.name: path.read_bytes()
        for path in directory.glob(f"{CHECKPOINT_PREFIX}*")
    }

    exit_code = train.main(
        [
            "--resume",
            str(_checkpoint(directory, 2)),
            "--generations",
            "2",
        ]
    )

    assert exit_code == 0
    output = capsys.readouterr().out
    assert "Generation 2" in output
    assert "Generation 3" in output
    assert "Best genome" in output
    metadata = load_metadata(directory)
    assert metadata["current_generation"] == 4
    assert [item["generation"] for item in metadata["history"]] == [0, 1, 2, 3]
    assert metadata["latest_checkpoint"] == f"{CHECKPOINT_PREFIX}4"
    for name, payload in before.items():
        assert (directory / name).read_bytes() == payload


def test_cli_resume_rejects_incompatible_settings_and_config(
    small_neat_config_path, tmp_path, capsys
):
    directory = tmp_path / "cli-compat"
    assert train.main(_new_training_args(small_neat_config_path, directory)) == 0
    capsys.readouterr()
    checkpoint = _checkpoint(directory, 2)

    with pytest.raises(SystemExit) as exc:
        train.main(
            [
                "--config",
                str(small_neat_config_path),
                "--resume",
                str(checkpoint),
                "--generations",
                "1",
                "--env-seed",
                "99",
            ]
        )
    assert exc.value.code == 2
    stderr = capsys.readouterr().err
    assert "env_seed" in stderr.lower()
    assert "checkpoint" in stderr.lower()

    changed_path = tmp_path / "changed.ini"
    changed_path.write_text(
        small_neat_config_path.read_text(encoding="utf-8").replace(
            "pop_size = 4", "pop_size = 5", 1
        ),
        encoding="utf-8",
    )
    with pytest.raises(SystemExit) as exc:
        train.main(
            [
                "--config",
                str(changed_path),
                "--resume",
                str(checkpoint),
                "--generations",
                "1",
            ]
        )
    assert exc.value.code == 2
    stderr = capsys.readouterr().err
    assert "pop_size" in stderr
    assert "configuration" in stderr.lower()


def test_cli_resume_errors_on_missing_or_corrupt_checkpoint_without_training(
    small_neat_config_path, tmp_path, capsys
):
    missing = tmp_path / "does-not-exist" / "neat-checkpoint-1"
    with pytest.raises(SystemExit) as exc:
        train.main(["--resume", str(missing), "--generations", "1"])
    assert exc.value.code == 2
    assert "not found" in capsys.readouterr().err.lower()

    directory = tmp_path / "corrupt-cli"
    assert train.main(_new_training_args(small_neat_config_path, directory)) == 0
    capsys.readouterr()
    _checkpoint(directory, 2).write_bytes(b"corrupt")
    with pytest.raises(SystemExit) as exc:
        train.main(
            [
                "--resume",
                str(_checkpoint(directory, 2)),
                "--generations",
                "1",
            ]
        )
    assert exc.value.code == 2
    assert "corrupt" in capsys.readouterr().err.lower()


def test_cli_interrupted_training_prints_checkpoint_location(
    monkeypatch, small_neat_config_path, tmp_path, capsys
):
    directory = tmp_path / "interrupt-cli"

    def interrupted_run(self):
        return TrainingResult(
            generations_run=1,
            stats=(),
            best_genome=None,
            best_generation=None,
            best_fitness=None,
            best_episode=None,
            interrupted=True,
            checkpoint_dir=str(directory),
            latest_checkpoint=str(_checkpoint(directory, 1)),
        )

    monkeypatch.setattr(train.EvolutionTrainer, "run", interrupted_run)
    exit_code = train.main(_new_training_args(small_neat_config_path, directory))

    assert exit_code == 130
    output = capsys.readouterr().out
    assert "interrupted" in output.lower()
    assert str(directory) in output
    assert str(_checkpoint(directory, 1)) in output
    assert "Best genome" not in output


def test_cli_play_best_loads_saved_genome_and_defaults_from_metadata(
    monkeypatch, small_neat_config_path, tmp_path, capsys
):
    directory = tmp_path / "playback"
    assert (
        train.main(
            _new_training_args(
                small_neat_config_path,
                directory,
                **{"--seed": "21", "--env-seed": "8", "--max-steps": "5"},
            )
        )
        == 0
    )
    capsys.readouterr()
    metadata = load_metadata(directory)
    saved_genome = load_best_genome(directory)
    calls = []

    def play_best(
        neat_config,
        game_config,
        genome,
        *,
        seed,
        max_steps,
        fps,
    ):
        calls.append(
            {
                "config": neat_config,
                "game_config": game_config,
                "genome": genome,
                "seed": seed,
                "max_steps": max_steps,
                "fps": fps,
            }
        )
        return EpisodeResult(
            timesteps=max_steps,
            distance_traveled=10.0,
            final_state="completed",
            stage=1,
            died=False,
            completed=True,
            max_progress=1.0,
        )

    game_config = object()
    monkeypatch.setattr(train, "_load_game_config", lambda: game_config)
    monkeypatch.setattr(train, "_play_best_genome", play_best)

    exit_code = train.main(
        [
            "--config",
            str(small_neat_config_path),
            "--play-best",
            str(directory),
            "--fps",
            "120",
        ]
    )

    assert exit_code == 0
    assert len(calls) == 1
    assert calls[0]["genome"].key == saved_genome.key
    assert calls[0]["seed"] == metadata["env_seed"] == 8
    assert calls[0]["max_steps"] == metadata["max_steps"] == 5
    assert calls[0]["fps"] == 120
    assert calls[0]["game_config"] is game_config
    output = capsys.readouterr().out
    assert "Playback result" in output
    assert "completed=True" in output

    assert (
        train.main(
            [
                "--config",
                str(small_neat_config_path),
                "--play-best",
                str(directory),
                "--best-seed",
                "9",
            ]
        )
        == 0
    )
    assert calls[1]["seed"] == 9
    capsys.readouterr()


def test_cli_play_best_rejects_mismatched_config(
    monkeypatch, small_neat_config_path, tmp_path, capsys
):
    directory = tmp_path / "playback-mismatch"
    assert train.main(_new_training_args(small_neat_config_path, directory)) == 0
    capsys.readouterr()
    changed_path = tmp_path / "playback-changed.ini"
    changed_path.write_text(
        small_neat_config_path.read_text(encoding="utf-8").replace(
            "pop_size = 4", "pop_size = 5", 1
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(train, "_load_game_config", lambda: object())

    with pytest.raises(SystemExit) as exc:
        train.main(
            [
                "--config",
                str(changed_path),
                "--play-best",
                str(directory),
            ]
        )
    assert exc.value.code == 2
    assert "configuration" in capsys.readouterr().err.lower()


def test_cli_resume_show_best_plays_loaded_best(
    monkeypatch, small_neat_config_path, tmp_path, capsys
):
    directory = tmp_path / "resume-play"
    assert train.main(_new_training_args(small_neat_config_path, directory)) == 0
    capsys.readouterr()
    calls = []

    def play_best(
        neat_config,
        game_config,
        genome,
        *,
        seed,
        max_steps,
        fps,
    ):
        calls.append((genome.key, seed, max_steps, fps))
        return EpisodeResult(
            timesteps=max_steps,
            distance_traveled=1.0,
            final_state="playing",
            stage=1,
            died=False,
            completed=False,
            max_progress=0.5,
        )

    monkeypatch.setattr(train, "_load_game_config", lambda: object())
    monkeypatch.setattr(train, "_play_best_genome", play_best)

    exit_code = train.main(
        [
            "--resume",
            str(_checkpoint(directory, 2)),
            "--generations",
            "1",
            "--show-best",
        ]
    )

    assert exit_code == 0
    assert len(calls) == 1
    assert calls[0][1] == 5
    assert calls[0][2] == 4
    output = capsys.readouterr().out
    assert "Generation 2" in output
    assert "Playback result" in output
