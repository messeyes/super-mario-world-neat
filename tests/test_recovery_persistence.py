from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import neat
import pytest

from ai import train
from ai.persistence import (
    BEST_GENOME_FILENAME,
    CHECKPOINT_PREFIX,
    METADATA_FILENAME,
    AtomicCheckpointer,
    CheckpointError,
    load_best_genome,
    load_metadata,
    restore_population,
)


def _checkpoint(directory: Path, generation: int) -> Path:
    return directory / f"{CHECKPOINT_PREFIX}{generation}"


def _run_env():
    root = Path(__file__).resolve().parents[1]
    run_env = dict(os.environ)
    run_env["PYTHONPATH"] = str(root / "src")
    run_env.pop("DISPLAY", None)
    return root, run_env


def _run_generation(population):
    def evaluate(genomes, config):
        for key, genome in genomes:
            genome.fitness = float(key + 1)

    population.run(evaluate, n=1)


def test_real_sigint_interrupts_training_and_resume_matches_uninterrupted(
    small_neat_config_path, tmp_path
):
    root, run_env = _run_env()
    directory = tmp_path / "interrupted"
    checkpoint = _checkpoint(directory, 1)

    script = "\n".join(
        [
            "import signal",
            "from ai import train",
            "from ai.evaluator import Evaluator",
            "original = Evaluator.evaluate_population",
            "calls = [0]",
            "def interrupting_evaluate(self, genomes):",
            "    calls[0] += 1",
            "    if calls[0] == 2:",
            "        signal.raise_signal(signal.SIGINT)",
            "    return original(self, genomes)",
            "Evaluator.evaluate_population = interrupting_evaluate",
            "raise SystemExit(train.main([",
            f"    '--config', {str(small_neat_config_path)!r},",
            "    '--generations', '3',",
            "    '--seed', '11',",
            "    '--env-seed', '5',",
            "    '--max-steps', '4',",
            f"    '--checkpoint-dir', {str(directory)!r},",
            "]))",
        ]
    )
    interrupted = subprocess.run(
        [sys.executable, "-c", script],
        cwd=root,
        env=run_env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert interrupted.returncode == 130, interrupted.stderr
    assert "Generation 0" in interrupted.stdout
    assert "Training interrupted" in interrupted.stdout
    assert "Checkpoint directory:" in interrupted.stdout
    assert str(directory) in interrupted.stdout
    assert "Latest checkpoint:" in interrupted.stdout
    assert str(checkpoint) in interrupted.stdout
    assert "Generation 1" not in interrupted.stdout
    assert "Traceback" not in interrupted.stderr
    assert checkpoint.is_file()
    assert not _checkpoint(directory, 2).exists()
    assert not _checkpoint(directory, 3).exists()

    partial_metadata = load_metadata(directory)
    assert partial_metadata["current_generation"] == 1
    assert [item["generation"] for item in partial_metadata["history"]] == [0]
    assert load_best_genome(directory) is not None

    resumed = subprocess.run(
        [
            sys.executable,
            "-m",
            "ai.train",
            "--resume",
            str(checkpoint),
            "--generations",
            "2",
            "--checkpoint-dir",
            str(directory),
        ],
        cwd=root,
        env=run_env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert resumed.returncode == 0, resumed.stderr
    assert "Generation 1" in resumed.stdout
    assert "Generation 2" in resumed.stdout
    assert "Best genome:" in resumed.stdout
    assert "Traceback" not in resumed.stderr
    assert _checkpoint(directory, 2).is_file()
    assert _checkpoint(directory, 3).is_file()
    resumed_metadata = load_metadata(directory)
    assert resumed_metadata["current_generation"] == 3
    assert [
        item["generation"] for item in resumed_metadata["history"]
    ] == [0, 1, 2]
    assert len(resumed_metadata["history"]) == len(
        {item["generation"] for item in resumed_metadata["history"]}
    )

    full_directory = tmp_path / "full"
    full = subprocess.run(
        [
            sys.executable,
            "-m",
            "ai.train",
            "--config",
            str(small_neat_config_path),
            "--generations",
            "3",
            "--seed",
            "11",
            "--env-seed",
            "5",
            "--max-steps",
            "4",
            "--checkpoint-dir",
            str(full_directory),
        ],
        cwd=root,
        env=run_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert full.returncode == 0, full.stderr
    full_metadata = load_metadata(full_directory)

    assert resumed_metadata["history"] == full_metadata["history"]
    assert resumed_metadata["best_history"] == full_metadata["best_history"]
    assert resumed_metadata["best_genome"] == full_metadata["best_genome"]
    assert resumed_metadata["best_fitness"] == full_metadata["best_fitness"]
    assert resumed_metadata["best_generation"] == full_metadata["best_generation"]


class RecordingViewer:
    def __init__(self, config, *, fps, render_every):
        self.config = config
        self.fps = fps
        self.render_every = render_every
        self.closed = False
        self.events = []

    def generation_started(self, generation, *, total_genomes):
        self.events.append(("generation_started", generation, total_genomes))

    def genome_started(self, genome_key, index, total, max_steps):
        self.events.append(("genome_started", genome_key, index, total))

    def episode_step(self, env, genome_key, timesteps, max_progress, distance):
        pass

    def genome_finished(self, evaluation, index, total):
        self.events.append(("genome_finished", evaluation.genome_key, index, total))

    def generation_finished(self, stats):
        self.events.append(("generation_finished", stats.generation))

    def close(self):
        self.closed = True


def test_cli_visual_resume_restores_generation_and_closes_viewer(
    monkeypatch, small_neat_config_path, tmp_path, capsys
):
    directory = tmp_path / "visual-resume"
    exit_code = train.main(
        [
            "--config",
            str(small_neat_config_path),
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
    )
    assert exit_code == 0
    capsys.readouterr()
    created = []

    def create_viewer(config, *, fps, render_every):
        viewer = RecordingViewer(config, fps=fps, render_every=render_every)
        created.append(viewer)
        return viewer

    monkeypatch.setattr(train, "_load_game_config", lambda: object())
    monkeypatch.setattr(train, "_create_training_viewer", create_viewer)

    exit_code = train.main(
        [
            "--resume",
            str(_checkpoint(directory, 2)),
            "--generations",
            "1",
            "--checkpoint-dir",
            str(directory),
            "--visual",
            "--fps",
            "120",
            "--render-every",
            "2",
        ]
    )

    assert exit_code == 0
    assert len(created) == 1
    viewer = created[0]
    assert viewer.closed is True
    assert viewer.fps == 120
    assert viewer.render_every == 2
    assert viewer.events[0] == ("generation_started", 2, 4)
    assert viewer.events[-1] == ("generation_finished", 2)
    assert sum(event[0] == "genome_started" for event in viewer.events) == 4
    output = capsys.readouterr().out
    assert "Generation 2" in output
    assert "Best genome:" in output
    metadata = load_metadata(directory)
    assert metadata["current_generation"] == 3
    assert [item["generation"] for item in metadata["history"]] == [0, 1, 2]


def test_failed_atomic_checkpoint_write_preserves_previous_valid_file(
    small_neat_config, tmp_path, monkeypatch
):
    import ai.persistence as persistence

    directory = tmp_path / "atomic"
    directory.mkdir()
    population = neat.Population(small_neat_config, seed=5)
    checkpointer = AtomicCheckpointer(
        1, filename_prefix=str(directory / CHECKPOINT_PREFIX)
    )
    population.add_reporter(checkpointer)
    _run_generation(population)
    checkpoint = _checkpoint(directory, 1)
    original = checkpoint.read_bytes()

    def fail_replace(source, destination):
        raise OSError("simulated disk failure")

    monkeypatch.setattr(persistence.os, "replace", fail_replace)
    replacement = AtomicCheckpointer(
        1, filename_prefix=str(directory / CHECKPOINT_PREFIX)
    )
    with pytest.raises(CheckpointError, match="simulated disk failure"):
        replacement.save_checkpoint(
            population.config,
            population.population,
            population.species,
            1,
        )

    assert checkpoint.read_bytes() == original
    assert list(directory.glob("*.tmp")) == []
    restored, _ = restore_population(checkpoint)
    assert restored.generation == 1


def test_load_best_genome_accepts_checkpoint_or_metadata_path(
    small_neat_config, tmp_path
):
    from ai.evolution import EvolutionTrainer

    directory = tmp_path / "load-best"
    EvolutionTrainer(
        small_neat_config,
        generations=1,
        neat_seed=3,
        env_seed=0,
        max_steps=2,
        checkpoint_dir=directory,
    ).run()

    expected = load_best_genome(directory)
    assert expected is not None
    assert load_best_genome(directory / METADATA_FILENAME).key == expected.key
    assert load_best_genome(_checkpoint(directory, 1)).key == expected.key
    assert (directory / BEST_GENOME_FILENAME).is_file()
