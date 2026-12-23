from __future__ import annotations

import argparse
from typing import Sequence

from ai.config_loader import (
    DEFAULT_NEAT_CONFIG,
    NeatConfigurationError,
)
from ai.evolution import EvolutionTrainer, TrainingResult


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train a NEAT population headlessly or with a visualizer.",
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_NEAT_CONFIG),
        help="Path to the NEAT configuration file.",
    )
    parser.add_argument(
        "--generations",
        type=_positive_int,
        default=10,
        help="Maximum number of generations to evaluate.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="NEAT initialization/evolution seed (defaults to config seed).",
    )
    parser.add_argument(
        "--env-seed",
        type=int,
        default=0,
        help="Fixed environment seed used for every genome evaluation.",
    )
    parser.add_argument(
        "--max-steps",
        type=_positive_int,
        default=1000,
        help="Maximum environment steps per episode.",
    )
    parser.add_argument(
        "--visual",
        action="store_true",
        help="Open a live training window while evaluating genomes.",
    )
    parser.add_argument(
        "--fps",
        type=_positive_int,
        default=60,
        help="Maximum graphics update rate in frames per second.",
    )
    parser.add_argument(
        "--render-every",
        type=_positive_int,
        default=1,
        help="Render one out of every N evaluated genomes, starting with the first.",
    )
    parser.add_argument(
        "--show-best",
        action="store_true",
        help="Play the best genome visually after training.",
    )
    parser.add_argument(
        "--best-seed",
        type=int,
        default=None,
        help="Environment seed for best-agent playback (defaults to --env-seed).",
    )
    return parser


def format_best(result: TrainingResult) -> str:
    genome = result.best_genome
    if genome is None:
        return "No completed generation yet; no best genome available."
    line = (
        f"Best genome: id={genome.key} | "
        f"fitness={result.best_fitness:.4f} | "
        f"generation={result.best_generation}"
    )
    episode = result.best_episode
    if episode is not None:
        line += (
            f" | stage={episode.stage}"
            f" | progress={episode.max_progress:.4f}"
            f" | completed={episode.completed}"
            f" | died={episode.died}"
            f" | timesteps={episode.timesteps}"
            f" | distance={episode.distance_traveled:.2f}"
        )
    return line


def format_playback(result) -> str:
    return (
        f"Playback result: state={result.final_state}"
        f" | stage={result.stage}"
        f" | progress={result.max_progress:.4f}"
        f" | completed={result.completed}"
        f" | died={result.died}"
        f" | timesteps={result.timesteps}"
        f" | distance={result.distance_traveled:.2f}"
    )


def _load_game_config():
    from game.config import load_config

    return load_config()


def _create_training_viewer(game_config, *, fps: int, render_every: int):
    from ai.visualizer.training_viewer import TrainingViewer

    return TrainingViewer(game_config, fps=fps, render_every=render_every)


def _play_best_genome(
    neat_config,
    game_config,
    genome,
    *,
    seed: int,
    max_steps: int,
    fps: int,
):
    from ai.visualizer.best_agent_viewer import BestAgentViewer

    viewer = BestAgentViewer(neat_config, game_config=game_config, fps=fps)
    try:
        return viewer.play(genome, seed=seed, max_steps=max_steps)
    finally:
        viewer.close()


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    viewer = None
    game_config = None
    try:
        try:
            if args.visual or args.show_best:
                game_config = _load_game_config()
            if args.visual:
                viewer = _create_training_viewer(
                    game_config,
                    fps=args.fps,
                    render_every=args.render_every,
                )
            trainer = EvolutionTrainer(
                args.config,
                generations=args.generations,
                neat_seed=args.seed,
                env_seed=args.env_seed,
                max_steps=args.max_steps,
                observer=viewer if args.visual else None,
            )
            result = trainer.run()
        except FileNotFoundError:
            parser.error(f"NEAT config file not found: {args.config}")
        except NeatConfigurationError as exc:
            parser.error(f"invalid NEAT configuration: {exc}")
        except (TypeError, ValueError) as exc:
            parser.error(f"invalid training configuration: {exc}")
        except KeyboardInterrupt:
            print("Training interrupted by user.", flush=True)
            return 130
    finally:
        if viewer is not None:
            viewer.close()

    if result.interrupted:
        print("Training interrupted by user.", flush=True)
    print(format_best(result), flush=True)
    if args.show_best and not result.interrupted:
        if result.best_genome is None:
            print("No best genome available for playback.", flush=True)
        else:
            best_seed = (
                args.best_seed if args.best_seed is not None else args.env_seed
            )
            try:
                playback = _play_best_genome(
                    trainer.config,
                    game_config,
                    result.best_genome,
                    seed=best_seed,
                    max_steps=args.max_steps,
                    fps=args.fps,
                )
            except KeyboardInterrupt:
                print("Playback interrupted by user.", flush=True)
                return 130
            print(format_playback(playback), flush=True)
    return 130 if result.interrupted else 0


if __name__ == "__main__":
    raise SystemExit(main())
