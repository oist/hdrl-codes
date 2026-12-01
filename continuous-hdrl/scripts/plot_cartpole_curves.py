"""Plot the Continuous Cart-Pole Navigation evaluation reward."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from learning_curves import summarize_curve


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = {
    "hd-base": dict(label="CHD Base", color="tab:orange", linestyle="dotted", linewidth=1.0),
    "hd-pruning-sigmoid": dict(label="CHD Pruning", color="tab:green", linestyle="dashed", linewidth=1.0),
    "hd-relabel": dict(label="CHD Relabel", color="tab:blue", linestyle="dashed", linewidth=1.0),
    "hd-full-sigmoid": dict(label="CHD Full", color="tab:red", linestyle="solid", linewidth=1.5),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "figures" / "cpnavi")
    parser.add_argument("--pdf", action="store_true", help="Also save a PDF.")
    args = parser.parse_args()

    figure, axis = plt.subplots(figsize=(6.5, 4.0))
    for experiment, style in EXPERIMENTS.items():
        curve, count = summarize_curve(args.results_root / "cpnavi" / experiment, "reward_mean")
        axis.plot(
            curve["timestep"], curve["median"], color=style["color"],
            linestyle=style["linestyle"], linewidth=style["linewidth"],
            label=f"{style['label']} (n={count})",
        )
        axis.fill_between(
            curve["timestep"], curve["q25"], curve["q75"],
            color=style["color"], alpha=0.16, linewidth=0,
        )

    axis.set(
        title="CartPole", xlabel="Total timesteps", ylabel="Evaluation reward",
        xlim=(0, 1_000_000),
    )
    axis.grid(True, alpha=0.25)
    axis.ticklabel_format(axis="x", style="sci", scilimits=(6, 6), useMathText=True)
    axis.legend(fontsize=8, loc="best")
    figure.tight_layout()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.output_dir / "cpnavi-learning-reward"
    figure.savefig(stem.with_suffix(".png"), dpi=180, bbox_inches="tight")
    if args.pdf:
        figure.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    main()
