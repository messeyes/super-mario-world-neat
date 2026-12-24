from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from ai.evolution import GenerationStats
from ai.persistence import TrainingPersistence
from tests.test_behavior_reader import rich_behavior


def _artifact_directory(small_neat_config, tmp_path):
    directory = tmp_path / "headless-behavior"
    store = TrainingPersistence(
        directory,
        config=small_neat_config,
        seed=11,
        env_seed=7,
        max_steps=10,
    )
    store.record_generation(
        GenerationStats(
            generation=0,
            best_fitness=2.0,
            mean_fitness=1.0,
            min_fitness=0.5,
            species_count=1,
            evaluated=4,
            best_progress=0.5,
            completed=1,
        ),
        best_genome=None,
        best_generation=None,
        best_fitness=None,
        best_episode=None,
        behavior_episodes={1: rich_behavior(seed=7)},
    )
    return directory


def test_behavior_reader_replay_comparison_and_cli_never_import_pygame(
    small_neat_config, tmp_path
):
    directory = _artifact_directory(small_neat_config, tmp_path)
    root = Path(__file__).resolve().parents[1]
    run_env = dict(os.environ)
    run_env["PYTHONPATH"] = str(root / "src")
    run_env.pop("DISPLAY", None)
    script = "\n".join(
        [
            "import sys",
            "from ai.behavior import BehaviorArtifactReader, EpisodeReplay, compare_episode_behaviors",
            f"reader = BehaviorArtifactReader({str(directory)!r})",
            "loaded = reader.load(0, 1)",
            "replay = EpisodeReplay(loaded.behavior)",
            "assert replay.step_forward() == 1",
            "comparison = compare_episode_behaviors([loaded, loaded])",
            "assert comparison['episodes'][0]['jump_count'] == 1",
            "assert comparison['episodes'][0]['fitness'] is None",
            "from ai import train",
            f"assert train.main(['--list-experiments', '--experiments-dir', {str(tmp_path / 'none')!r}]) == 0",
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
    assert "No experiments found" in result.stdout
    assert "Traceback" not in result.stderr
