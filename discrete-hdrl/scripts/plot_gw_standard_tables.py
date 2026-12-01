"""Plot the final high-level Q and phi tables for GridWalk standard."""

from __future__ import annotations

import argparse
from pathlib import Path

from plot_common import TablePanel, save_table_figure


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results-root",
        type=Path,
        default=project_root / "results" / "gw-standard",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "figures" / "gridworld-standard",
    )
    parser.add_argument("--environment", default="four_rooms_pit-stochastic")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pdf", action="store_true")
    parser.add_argument("--dpi", type=int, default=600)
    args = parser.parse_args()

    def table_path(case: str, table: str) -> Path:
        return (
            args.results_root
            / case
            / args.environment
            / f"seed-{args.seed}-{table}.csv"
        )

    panels = (
        TablePanel(
            "A1", r"HD Full: $Q^{hi}(s^{hi},c)$",
            table_path("gw-hd-full", "q"), "cividis", -10.0, 10.0),
        TablePanel(
            "A2", r"HD Full: $\phi(s^{hi},c)$",
            table_path("gw-hd-full", "phi"), "bone", 0.0, 1.0),
        TablePanel(
            "B1", r"HD Pruning: $Q^{hi}(s^{hi},c)$",
            table_path("gw-hd-pruning", "q"), "cividis", -10.0, 10.0),
        TablePanel(
            "B2", r"HD Pruning: $\phi(s^{hi},c)$",
            table_path("gw-hd-pruning", "phi"), "bone", 0.0, 1.0),
        TablePanel(
            "C", r"HD Relabel: $Q^{hi}(s^{hi},c)$",
            table_path("gw-hd-relabel", "q"), "cividis", -10.0, 10.0),
        TablePanel(
            "D", r"HD Base: $Q^{hi}(s^{hi},c)$",
            table_path("gw-hd-base", "q"), "cividis", -10.0, 10.0),
    )
    for path in save_table_figure(
        panels=panels,
        y_size=13,
        x_size=13,
        y_command_size=7,
        x_command_size=7,
        x_label=r"$x$",
        y_label=r"$y$",
        x_range=(-0.5, 12.5),
        y_range=(-0.5, 12.5),
        origin="upper",
        aspect=1.0,
        figure_size=(190.0 / 25.4, 8.6),
        output_stem=args.output_dir / "gridworld-standard-tables",
        pdf=args.pdf,
        dpi=args.dpi,
        axis_label_size=9.0,
        tick_label_size=8.0,
        panel_title_size=9.5,
        panel_label_size=12.0,
        colorbar_tick_size=8.0,
    ):
        print(path)


if __name__ == "__main__":
    main()
