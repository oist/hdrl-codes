import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections.abc import Sequence

from .train import run_train


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train a hierarchical SAC agent."
    )
    parser.add_argument(
        "--seed",
        type=int,
        required=True,
        help="First random seed.",
    )
    parser.add_argument(
        "--total-timesteps",
        type=int,
        default=-1,
        help="Override the number of training timesteps from the config.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="./config.json",
        help="Agent config path.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="./results/",
        help="Output root path.",
    )
    parser.add_argument(
        "--verbose",
        type=int,
        default=1,
        help="Verbose level.",
    )
    parser.add_argument(
        "--nrun",
        type=int,
        default=1,
        help="Number of consecutive seeds to run.",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=4,
        help="Maximum number of parallel runs.",
    )
    parser.add_argument(
        "--checkpoint",
        choices=("best", "every"),
        default="best",
        help=(
            "Evaluation checkpoint policy: save only the best policy, or "
            "also save every evaluated policy (default: best)."
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None):
    args = build_parser().parse_args(argv)
    seeds = range(args.seed, args.seed + args.nrun)

    with ProcessPoolExecutor(max_workers=args.jobs) as executor:
        futures = [
            executor.submit(
                run_train,
                args.config,
                seed,
                args.total_timesteps,
                args.verbose,
                args.output,
                args.checkpoint,
            )
            for seed in seeds
        ]
        for future in as_completed(futures):
            future.result()


if __name__ == "__main__":
    main()
