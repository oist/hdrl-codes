"""Plot the success rate for the three TWIP context mixtures."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, MultipleLocator

from learning_curves import summarize_curve


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = {
    "hd-full-orig000": dict(label=r"$\rho=0.0$", color="tab:blue", linestyle="--", linewidth=1.15),
    "hd-full-orig040": dict(label=r"$\rho=0.4$", color="tab:red", linestyle="-", linewidth=1.45),
    "hd-full-orig080": dict(label=r"$\rho=0.8$", color="tab:green", linestyle="-.", linewidth=1.15),
}

STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.labelsize": 9,
    "axes.linewidth": 0.65,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "pdf.fonttype": 42,
    "path.simplify": False,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "figures" / "twip")
    parser.add_argument("--pdf", action="store_true", help="Also save a PDF.")
    args = parser.parse_args()

    with plt.rc_context(STYLE):
        figure, axis = plt.subplots(figsize=(160 / 25.4, 2.95))
        figure.subplots_adjust(left=0.105, right=0.975, bottom=0.19, top=0.97)
        for experiment, style in EXPERIMENTS.items():
            curve, _ = summarize_curve(args.results_root / "twip" / experiment, "success_rate")
            steps = curve["timestep"] / 1_000_000
            axis.fill_between(
                steps, curve["q25"], curve["q75"], color=style["color"],
                alpha=0.17, linewidth=0,
            )
            axis.plot(steps, curve["median"], **style)

        axis.set(
            xlim=(0, 1), ylim=(-0.02, 1.02),
            xlabel="Training steps (millions)", ylabel="Success rate",
        )
        axis.xaxis.set_major_locator(MultipleLocator(0.2))
        axis.yaxis.set_major_locator(MultipleLocator(0.2))
        axis.xaxis.set_major_formatter(FormatStrFormatter("%g"))
        axis.grid(alpha=0.2, linewidth=0.4)
        axis.legend(loc="upper left", frameon=False, handlelength=2.8)

        args.output_dir.mkdir(parents=True, exist_ok=True)
        stem = args.output_dir / "twip-learning-success-rate"
        figure.savefig(stem.with_suffix(".png"), dpi=300)
        if args.pdf:
            figure.savefig(stem.with_suffix(".pdf"))
        plt.close(figure)


if __name__ == "__main__":
    main()
