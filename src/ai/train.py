from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from ai.config_loader import (
    DEFAULT_NEAT_CONFIG,
    NeatConfigurationError,
    load_neat_config,
    validate_neat_config,
)
from ai.evolution import EvolutionTrainer, TrainingResult
from ai.experiments import (
    ExperimentError,
    compare_experiments,
    create_experiment,
    export_comparison,
    format_comparison,
    format_experiment_list,
    list_experiments,
    load_experiment_or_none,
    load_or_adopt_experiment,
)
from ai.persistence import (
    METADATA_FILENAME,
    ConfigurationMismatchError,
    PersistenceError,
    load_best_genome,
    load_metadata,
    neat_config_fingerprint,
)

DEFAULT_CHECKPOINT_DIR = "checkpoints"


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
        default=None,
        help=(
            "Path to the NEAT configuration file (defaults to config/neat.ini, "
            "or the saved checkpoint configuration when resuming)."
        ),
    )
    parser.add_argument(
        "--generations",
        type=_positive_int,
        default=10,
        help=(
            "Number of generations to evaluate. With --resume, this is the "
            "number of additional generations after the restored generation."
        ),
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
        default=None,
        help=(
            "Fixed environment seed used for every genome evaluation "
            "(defaults to 0, or the saved checkpoint value on resume)."
        ),
    )
    parser.add_argument(
        "--max-steps",
        type=_positive_int,
        default=None,
        help=(
            "Maximum environment steps per episode "
            "(defaults to 1000, or the saved checkpoint value on resume)."
        ),
    )
    parser.add_argument(
        "--checkpoint-dir",
        default=None,
        help=(
            "Directory for checkpoint, metadata, and best-genome files "
            "(defaults to checkpoints, or the resumed checkpoint's directory)."
        ),
    )
    parser.add_argument(
        "--checkpoint-every",
        type=_positive_int,
        default=None,
        help=(
            "Save a population checkpoint every N completed generations "
            "(defaults to 1, or the saved checkpoint interval on resume)."
        ),
    )
    parser.add_argument(
        "--collect-behavior",
        action="store_true",
        help=(
            "Collect deterministic behavioral events and metrics during episode "
            "evaluation; disabled by default to preserve normal headless overhead."
        ),
    )
    parser.add_argument(
        "--experiment-name",
        default=None,
        help="Human-readable name for a new managed experiment.",
    )
    parser.add_argument(
        "--experiment-dir",
        default=None,
        help="Create or resume a managed experiment in this exact directory.",
    )
    parser.add_argument(
        "--experiments-dir",
        default=None,
        help=(
            "Base directory used to organize and list named experiments "
            "(defaults to checkpoints)."
        ),
    )
    parser.add_argument(
        "--list-experiments",
        action="store_true",
        help="List stored experiments and exit without training.",
    )
    parser.add_argument(
        "--compare-experiments",
        nargs="+",
        default=None,
        metavar="EXPERIMENT",
        help="Compare two or more experiment IDs, names, or directories.",
    )
    parser.add_argument(
        "--comparison-output",
        default=None,
        metavar="PATH",
        help="Export --compare-experiments results to a .json or .csv file.",
    )
    parser.add_argument(
        "--resume",
        default=None,
        help="Path to a saved neat-checkpoint-N file to resume training from.",
    )
    parser.add_argument(
        "--play-best",
        default=None,
        metavar="DIRECTORY",
        help=(
            "Load the saved best genome from a checkpoint directory and play "
            "it visually without running training."
        ),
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


def _metadata_directory(path: Path) -> Path:
    if path.is_dir():
        return path
    if path.name == METADATA_FILENAME:
        return path.parent
    if path.exists():
        return path.parent
    return path


def _play_saved_best(args, game_config) -> int:
    directory = _metadata_directory(Path(args.play_best))
    metadata = load_metadata(directory)
    config = load_neat_config(args.config)
    if neat_config_fingerprint(config) != metadata["neat_config_fingerprint"]:
        raise ConfigurationMismatchError(
            "NEAT configuration differs from saved training metadata "
            f"in {directory}"
        )
    genome = load_best_genome(directory)
    if genome is None:
        print("No saved best genome available for playback.", flush=True)
        return 0
    seed = (
        args.best_seed
        if args.best_seed is not None
        else args.env_seed
        if args.env_seed is not None
        else metadata["env_seed"]
    )
    max_steps = (
        args.max_steps
        if args.max_steps is not None
        else metadata["max_steps"]
    )
    try:
        playback = _play_best_genome(
            config,
            game_config,
            genome,
            seed=seed,
            max_steps=max_steps,
            fps=args.fps,
        )
    except KeyboardInterrupt:
        print("Playback interrupted by user.", flush=True)
        return 130
    print(format_playback(playback), flush=True)
    return 0


def _experiment_base(args) -> str:
    if args.experiments_dir is not None:
        return args.experiments_dir
    if args.checkpoint_dir is not None:
        return args.checkpoint_dir
    return DEFAULT_CHECKPOINT_DIR


def _run_experiment_action(args, parser) -> int | None:
    if args.list_experiments and args.compare_experiments:
        parser.error("--list-experiments and --compare-experiments cannot be combined")
    if not args.list_experiments and args.compare_experiments is None:
        if args.comparison_output is not None:
            parser.error("--comparison-output requires --compare-experiments")
        return None
    if args.resume is not None or args.play_best is not None or args.visual:
        parser.error("experiment listing and comparison cannot run training or playback")
    base = _experiment_base(args)
    if args.list_experiments:
        summaries = list_experiments(base)
        print(format_experiment_list(summaries, base), flush=True)
        return 0
    comparison = compare_experiments(args.compare_experiments, base)
    if args.comparison_output is not None:
        export_comparison(args.comparison_output, comparison)
    print(format_comparison(comparison), flush=True)
    return 0


def _mark_experiment_failed(experiment, error) -> None:
    if experiment is None:
        return
    try:
        if experiment.status not in (STATUS_INTERRUPTED, STATUS_FAILED):
            experiment.fail(error)
    except Exception:
        pass


def _prepare_new_experiment(args):
    explicit = args.experiment_dir or args.checkpoint_dir
    managed = (
        args.experiment_name is not None
        or args.experiment_dir is not None
        or args.experiments_dir is not None
    )
    if not managed:
        checkpoint_dir = args.checkpoint_dir
        if checkpoint_dir is None:
            checkpoint_dir = DEFAULT_CHECKPOINT_DIR
        return None, checkpoint_dir, args.config
    if args.experiment_dir is not None and args.checkpoint_dir is not None:
        if Path(args.experiment_dir).resolve() != Path(args.checkpoint_dir).resolve():
            raise ValueError(
                "--experiment-dir and --checkpoint-dir must refer to the same directory"
            )
    config = load_neat_config(args.config)
    config = validate_neat_config(config)
    if explicit is not None:
        experiment = create_experiment(
            directory=explicit,
            name=args.experiment_name,
            config=config,
        )
    else:
        base = args.experiments_dir or DEFAULT_CHECKPOINT_DIR
        experiment = create_experiment(
            base,
            name=args.experiment_name,
            config=config,
        )
    return experiment, experiment.directory, config


def _prepare_resume_experiment(args):
    resume = Path(args.resume)
    if not resume.is_file():
        raise PathNotFoundCheckpoint(f"checkpoint file not found: {resume}")
    experiment = load_experiment_or_none(resume.parent)
    if experiment is None:
        experiment = load_or_adopt_experiment(resume.parent)
    if args.experiment_dir is not None:
        if Path(args.experiment_dir).resolve() != resume.parent.resolve():
            raise ValueError(
                f"--experiment-dir {args.experiment_dir} does not match resumed "
                f"checkpoint directory {resume.parent}"
            )
    if args.checkpoint_dir is not None:
        if Path(args.checkpoint_dir).resolve() != resume.parent.resolve():
            raise ValueError(
                f"checkpoint directory {args.checkpoint_dir} does not match "
                f"resume checkpoint directory {resume.parent}"
            )
    if args.experiment_name is not None and args.experiment_name != experiment.name:
        raise ValueError(
            f"experiment name {args.experiment_name!r} does not match stored "
            f"experiment name {experiment.name!r}"
        )
    return experiment


class PathNotFoundCheckpoint(Exception):
    pass


def _print_checkpoint_location(result: TrainingResult) -> None:
    if result.checkpoint_dir:
        print(f"Checkpoint directory: {result.checkpoint_dir}", flush=True)
    if result.latest_checkpoint:
        print(f"Latest checkpoint: {result.latest_checkpoint}", flush=True)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        action_result = _run_experiment_action(args, parser)
        if action_result is not None:
            return action_result
    except (ExperimentError, TypeError, ValueError) as exc:
        parser.error(f"experiment error: {exc}")

    viewer = None
    game_config = None
    trainer = None
    experiment = None
    try:
        try:
            if args.play_best is not None:
                game_config = _load_game_config()
                return _play_saved_best(args, game_config)
            training_config = args.config
            if args.resume is not None:
                try:
                    experiment = _prepare_resume_experiment(args)
                except PathNotFoundCheckpoint as exc:
                    raise PersistenceError(str(exc)) from exc
            else:
                experiment, checkpoint_dir, training_config = (
                    _prepare_new_experiment(args)
                )
            if args.visual or args.show_best:
                game_config = _load_game_config()
            if args.visual:
                viewer = _create_training_viewer(
                    game_config,
                    fps=args.fps,
                    render_every=args.render_every,
                )
            trainer_kwargs = {
                "generations": args.generations,
                "neat_seed": args.seed,
                "observer": viewer if args.visual else None,
            }
            if args.env_seed is not None:
                trainer_kwargs["env_seed"] = args.env_seed
            if args.max_steps is not None:
                trainer_kwargs["max_steps"] = args.max_steps
            if args.checkpoint_every is not None:
                trainer_kwargs["checkpoint_every"] = args.checkpoint_every
            if args.collect_behavior:
                trainer_kwargs["collect_behavior"] = True
            if args.resume is not None:
                trainer_kwargs["resume"] = args.resume
                if experiment is not None:
                    trainer_kwargs["experiment"] = experiment
                    trainer_kwargs["checkpoint_dir"] = experiment.directory
            else:
                if experiment is not None:
                    trainer_kwargs["experiment"] = experiment
                if checkpoint_dir is not None:
                    trainer_kwargs["checkpoint_dir"] = checkpoint_dir
            trainer = EvolutionTrainer(training_config, **trainer_kwargs)
            result = trainer.run()
        except FileNotFoundError:
            config_label = (
                args.config
                if args.config is not None
                else DEFAULT_NEAT_CONFIG
            )
            _mark_experiment_failed(experiment, FileNotFoundError(config_label))
            parser.error(f"NEAT config file not found: {config_label}")
        except NeatConfigurationError as exc:
            _mark_experiment_failed(experiment, exc)
            parser.error(f"invalid NEAT configuration: {exc}")
        except ExperimentError as exc:
            _mark_experiment_failed(experiment, exc)
            parser.error(f"experiment error: {exc}")
        except PersistenceError as exc:
            _mark_experiment_failed(experiment, exc)
            parser.error(f"checkpoint error: {exc}")
        except (TypeError, ValueError) as exc:
            _mark_experiment_failed(experiment, exc)
            parser.error(f"invalid training configuration: {exc}")
        except KeyboardInterrupt:
            print("Training interrupted by user.", flush=True)
            return 130
    finally:
        if viewer is not None:
            viewer.close()

    if result.interrupted:
        print("Training interrupted by user.", flush=True)
        _print_checkpoint_location(result)
    print(format_best(result), flush=True)
    if args.show_best and not result.interrupted:
        if result.best_genome is None:
            print("No best genome available for playback.", flush=True)
        else:
            best_seed = (
                args.best_seed
                if args.best_seed is not None
                else args.env_seed
                if args.env_seed is not None
                else trainer.evaluator.env_seed
            )
            try:
                playback = _play_best_genome(
                    trainer.config,
                    game_config,
                    result.best_genome,
                    seed=best_seed,
                    max_steps=trainer.evaluator.max_steps,
                    fps=args.fps,
                )
            except KeyboardInterrupt:
                print("Playback interrupted by user.", flush=True)
                return 130
            print(format_playback(playback), flush=True)
    return 130 if result.interrupted else 0


if __name__ == "__main__":
    raise SystemExit(main())
