from __future__ import annotations

import math
import os
import sys
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pygame

from ai.evolution import GenerationStats
from ai.behavior import (
    LoadedBehaviorEpisode,
    MovementEvent,
    ObstacleEvent,
    JumpEvent,
    EnemyEvent,
    EpisodeEvent,
    analyze_events,
)
from ai.visualizer.training_viewer import TrainingViewer
from game.config import load_config
from game.environment import Environment

OUTPUT = ROOT / "docs" / "screenshots"


def sample_behavior():
    events = []
    for step in range(1, 121):
        if 45 <= step <= 65:
            x = 420.0
            vx = 0.0
            direction = "idle"
            grounded = True
        else:
            x = 40.0 + step * 3.2
            vx = 160.0 + 60.0 * math.sin(step / 8.0)
            direction = "right"
            grounded = step % 20 not in range(3, 10)
        events.append(
            MovementEvent(
                step,
                round(x, 1),
                round(320.0 - 80.0 * abs(math.sin(step / 9.0)), 1),
                round(vx, 1),
                round(180.0 * math.cos(step / 9.0), 1),
                direction,
                grounded,
                step % 7 == 0,
            )
        )
    events.extend(
        (
            JumpEvent(
                "jump_start",
                12,
                78.4,
                240.0,
                1,
                start_step=12,
                start_x=78.4,
                start_y=240.0,
            ),
            JumpEvent(
                "jump_release",
                17,
                94.4,
                200.0,
                1,
                start_step=12,
                start_x=78.4,
                duration=5,
                horizontal_displacement=16.0,
            ),
            JumpEvent(
                "jump_landing",
                24,
                116.8,
                240.0,
                1,
                start_step=12,
                start_x=78.4,
                end_x=116.8,
                end_y=240.0,
                duration=12,
                horizontal_displacement=38.4,
            ),
            ObstacleEvent(
                31,
                139.2,
                220.0,
                "pipe-1",
                "pipe",
                42.0,
                "passed",
                45,
                184.0,
                220.0,
            ),
            EnemyEvent(
                38,
                161.6,
                230.0,
                "enemy-1",
                "walker",
                36.0,
                4.0,
                "no_collision",
                False,
                resolved_step=43,
                resolved_x=178.0,
                resolved_y=230.0,
            ),
            EpisodeEvent("episode_completion", 120, 424.0, 240.0, "finish"),
        )
    )
    priority = {
        "movement": 0,
        "jump_start": 1,
        "jump_release": 1,
        "jump_landing": 1,
        "obstacle_encounter": 2,
        "enemy_encounter": 3,
        "episode_completion": 4,
    }
    events.sort(key=lambda event: (event.step, priority.get(event.kind, 9)))
    return analyze_events(
        events,
        start_x=40.0,
        start_y=240.0,
        timesteps=120,
        max_steps=120,
        seed=7,
        completed=True,
        final_state="completed",
        thresholds={
            "idle_min_steps": 15,
            "idle_min_fraction": 0.1,
            "repetitive_jump_min_jumps": 2,
            "unnecessary_jump_min_jumps": 2,
            "unnecessary_jump_max_horizontal_displacement": 50.0,
            "progressive_min_steps": 20,
            "progressive_min_displacement": 50.0,
        },
    )


def main() -> int:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    config = load_config()
    env = Environment(config)
    env.reset(seed=7)
    behavior = sample_behavior()
    loaded = LoadedBehaviorEpisode(
        experiment_dir=Path("checkpoints/behavior-demo"),
        generation=0,
        genome_key=7,
        artifact_path=Path("checkpoints/behavior-demo/behavior/episode-g0-k7.json"),
        behavior=behavior,
        summary={},
    )
    viewer = TrainingViewer(config, fps=60)
    try:
        viewer.window.renderer.draw(env)
        viewer.generation = 2
        viewer.total_genomes = 100
        viewer.evaluated = 100
        viewer.current_genome_key = 7
        viewer.current_fitness = 42.5
        viewer.current_progress = 0.75
        viewer.current_timesteps = 120
        viewer.current_max_steps = 120
        viewer.current_distance = 384.0
        viewer.current_player_state = "SMALL"
        viewer.current_final_state = "COMPLETED"
        viewer.current_completed = True
        viewer.current_died = False
        viewer.best_fitness = 42.5
        viewer.mean_fitness = 24.75
        viewer.best_progress = 0.75
        viewer.completed = 1
        viewer.species_count = 3
        viewer.set_total_generations(10)
        viewer.load_history(
            [
                GenerationStats(
                    generation=index,
                    best_fitness=10.0 + index * 12.5,
                    mean_fitness=5.0 + index * 7.0,
                    min_fitness=1.0,
                    species_count=2 + index,
                    evaluated=100,
                    best_progress=0.25 + index * 0.2,
                    completed=index,
                )
                for index in range(4)
            ]
        )
        viewer.set_experiment(
            {
                "id": "behavior-demo",
                "name": "Behavior Demo",
                "status": "RUNNING",
                "generations_executed": 3,
                "seed": 7,
                "env_seed": 7,
                "max_steps": 120,
                "best_fitness": 42.5,
                "best_progress": 0.75,
                "neat_config_fingerprint": "abcdef1234567890",
                "latest_checkpoint": "neat-checkpoint-3",
                "checkpoint_dir": "checkpoints/behavior-demo",
                "training_config": {"population_size": 100},
            }
        )
        viewer.set_loaded_episode(loaded)
        viewer.set_view("overview")
        viewer.window.renderer.draw(env)
        viewer._draw_side_panel()
        pygame.image.save(
            viewer.window.screen, str(OUTPUT / "visual_training_pt_br.png")
        )
        pygame.image.save(
            viewer.window.screen, str(OUTPUT / "behavior_overview_pt_br.png")
        )
        viewer.compare_behaviors(
            [
                {
                    "behavior": loaded,
                    "label": "behavior-demo:g0:k7",
                    "fitness": 42.0,
                    "progress": 0.75,
                },
                {
                    "behavior": loaded,
                    "label": "behavior-demo:g0:k8",
                    "fitness": 31.0,
                    "progress": 0.5,
                    "max_steps": 150,
                },
            ]
        )
        viewer.set_view("movement")
        viewer.window.renderer.draw(env)
        viewer._draw_side_panel()
        pygame.image.save(
            viewer.window.screen, str(OUTPUT / "behavior_dashboard_pt_br.png")
        )
        replay = viewer.start_replay(behavior)
        assert replay is not None, viewer.replay_error
        replay.select_event(4)
        viewer.replay_marker_index = 4
        viewer.window.renderer.draw(env)
        viewer._draw_side_panel()
        pygame.image.save(
            viewer.window.screen, str(OUTPUT / "behavior_replay_pt_br.png")
        )
    finally:
        viewer.close()
    print(f"saved dashboard screenshots to {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
