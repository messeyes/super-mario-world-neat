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
        description="Train a NEAT population headlessly.",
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


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        trainer = EvolutionTrainer(
            args.config,
            generations=args.generations,
            neat_seed=args.seed,
            env_seed=args.env_seed,
            max_steps=args.max_steps,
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

    if result.interrupted:
        print("Training interrupted by user.", flush=True)
    print(format_best(result), flush=True)
    return 130 if result.interrupted else 0


if __name__ == "__main__":
    raise SystemExit(main())
