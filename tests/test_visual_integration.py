from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pytest

from ai import train
from ai.agent_runner import EpisodeResult


def test_cli_headless_import_does_not_import_pygame():
    root = Path(__file__).resolve().parents[1]
    code = (
        "import sys; "
        "import ai.train; "
        "assert 'pygame' not in sys.modules; "
        "assert 'ai.visualizer' not in sys.modules"
    )
    run_env = dict(os.environ)
    run_env["PYTHONPATH"] = str(root / "src")
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=root,
        env=run_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_cli_headless_training_never_imports_pygame(
    small_neat_config_path,
):
    root = Path(__file__).resolve().parents[1]
    code = (
        "import sys; "
        "from ai import train; "
        "rc = train.main(["
        f"'--config', {str(small_neat_config_path)!r}, "
        "'--generations', '1', '--seed', '1', '--env-seed', '0', "
        "'--max-steps', '1']); "
        "assert rc == 0; "
        "assert 'pygame' not in sys.modules; "
        "assert 'ai.visualizer' not in sys.modules"
    )
    run_env = dict(os.environ)
    run_env["PYTHONPATH"] = str(root / "src")
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=root,
        env=run_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_cli_validates_visual_options():
    for argv in (
        ["--visual", "--fps", "0"],
        ["--visual", "--fps", "1.5"],
        ["--visual", "--render-every", "0"],
        ["--visual", "--render-every", "-2"],
    ):
        with pytest.raises(SystemExit) as exc:
            train.main(argv)
        assert exc.value.code == 2


def test_visual_training_matches_headless_results(
    small_neat_config_path, capsys
):
    base_argv = [
        "--config",
        str(small_neat_config_path),
        "--generations",
        "1",
        "--seed",
        "13",
        "--env-seed",
        "5",
        "--max-steps",
        "2",
    ]
    assert train.main(base_argv) == 0
    headless_output = capsys.readouterr().out

    assert (
        train.main(
            base_argv
            + [
                "--visual",
                "--fps",
                "1000",
                "--render-every",
                "2",
            ]
        )
        == 0
    )
    visual_output = capsys.readouterr().out

    training_lines = [
        line
        for line in visual_output.splitlines()
        if line.startswith(("Generation ", "Best genome:"))
    ]
    assert "\n".join(training_lines) + "\n" == headless_output
    assert "Generation 0" in visual_output
    assert "Best genome" in visual_output


class FakeTrainingViewer:
    def __init__(self, config, *, fps, render_every):
        self.config = config
        self.fps = fps
        self.render_every = render_every
        self.closed = False
        self.events = []

    def generation_started(self, generation, *, total_genomes):
        self.events.append(("generation_started", generation, total_genomes))

    def genome_started(self, genome_key, index, total, max_steps):
        self.events.append(("genome_started", genome_key, index, total, max_steps))

    def episode_step(self, env, genome_key, timesteps, max_progress, distance):
        self.events.append(("episode_step", genome_key, timesteps))

    def genome_finished(self, evaluation, index, total):
        self.events.append(("genome_finished", evaluation.genome_key, index, total))

    def generation_finished(self, stats):
        self.events.append(("generation_finished", stats.generation))

    def close(self):
        self.closed = True


def test_cli_visual_flag_creates_observer_and_closes_viewer(
    monkeypatch, small_neat_config_path, capsys
):
    created = []

    def create_viewer(config, *, fps, render_every):
        viewer = FakeTrainingViewer(config, fps=fps, render_every=render_every)
        created.append(viewer)
        return viewer

    monkeypatch.setattr(train, "_load_game_config", lambda: object())
    monkeypatch.setattr(train, "_create_training_viewer", create_viewer)

    exit_code = train.main(
        [
            "--config",
            str(small_neat_config_path),
            "--generations",
            "1",
            "--seed",
            "3",
            "--env-seed",
            "2",
            "--max-steps",
            "1",
            "--visual",
            "--fps",
            "144",
            "--render-every",
            "2",
        ]
    )

    assert exit_code == 0
    assert len(created) == 1
    viewer = created[0]
    assert viewer.fps == 144
    assert viewer.render_every == 2
    assert viewer.closed is True
    kinds = [event[0] for event in viewer.events]
    assert kinds[0] == "generation_started"
    assert kinds[-1] == "generation_finished"
    assert kinds.count("genome_started") == 4
    assert kinds.count("genome_finished") == 4
    assert kinds.count("generation_finished") == 1


class InterruptingViewer(FakeTrainingViewer):
    def episode_step(self, env, genome_key, timesteps, max_progress, distance):
        self.events.append(("episode_step", genome_key, timesteps))
        raise KeyboardInterrupt


def test_cli_visual_interrupt_closes_viewer_and_returns_130(
    monkeypatch, small_neat_config_path, capsys
):
    created = []

    def create_viewer(config, *, fps, render_every):
        viewer = InterruptingViewer(config, fps=fps, render_every=render_every)
        created.append(viewer)
        return viewer

    monkeypatch.setattr(train, "_load_game_config", lambda: object())
    monkeypatch.setattr(train, "_create_training_viewer", create_viewer)

    exit_code = train.main(
        [
            "--config",
            str(small_neat_config_path),
            "--generations",
            "1",
            "--seed",
            "3",
            "--env-seed",
            "2",
            "--max-steps",
            "2",
            "--visual",
        ]
    )

    assert exit_code == 130
    assert created[0].closed is True
    output = capsys.readouterr().out
    assert "interrupted" in output.lower()
    assert "Best genome" not in output


def test_cli_show_best_plays_best_genome_with_configurable_seed(
    monkeypatch, small_neat_config_path, capsys
):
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
                "genome_key": genome.key,
                "seed": seed,
                "max_steps": max_steps,
                "fps": fps,
            }
        )
        return EpisodeResult(
            timesteps=max_steps,
            distance_traveled=12.5,
            final_state="completed",
            stage=1,
            died=False,
            completed=True,
            max_progress=1.0,
        )

    monkeypatch.setattr(train, "_load_game_config", lambda: object())
    monkeypatch.setattr(train, "_play_best_genome", play_best)
    base = [
        "--config",
        str(small_neat_config_path),
        "--generations",
        "1",
        "--seed",
        "4",
        "--env-seed",
        "6",
        "--max-steps",
        "2",
        "--show-best",
    ]

    assert train.main(base + ["--best-seed", "9"]) == 0
    assert calls[0]["seed"] == 9
    assert calls[0]["max_steps"] == 2
    assert calls[0]["fps"] == 60
    output = capsys.readouterr().out
    assert "Playback result" in output
    assert "completed=True" in output
    assert "timesteps=2" in output

    assert train.main(base) == 0
    assert calls[1]["seed"] == 6
    capsys.readouterr()


def test_cli_visual_and_show_best_run_with_dummy_sdl(
    small_neat_config_path,
):
    root = Path(__file__).resolve().parents[1]
    run_env = dict(os.environ)
    run_env["PYTHONPATH"] = str(root / "src")
    run_env["SDL_VIDEODRIVER"] = "dummy"
    run_env["SDL_AUDIODRIVER"] = "dummy"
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
            "1",
            "--visual",
            "--fps",
            "240",
            "--render-every",
            "2",
            "--show-best",
            "--best-seed",
            "4",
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
    assert "Playback result" in result.stdout
    assert "Traceback" not in result.stderr
