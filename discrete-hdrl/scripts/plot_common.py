"""Small CSV loader and plotting helper for the paper-code phase experiments."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean, pstdev
from typing import Any, Mapping

FULL_WIDTH_INCHES = 190.0 / 25.4

METRICS = {
    "reward_mean": ("Mean reward", "reward"),
    "length_mean": ("Mean episode length", "length"),
    "success_rate": ("Success rate", "success-rate"),
}


@dataclass(frozen=True)
class Style:
    label: str
    color: str
    linestyle: str = "solid"
    linewidth: float = 1.0


@dataclass(frozen=True)
class Run:
    path: Path
    timesteps: list[float]
    columns: dict[str, list[float]]


@dataclass(frozen=True)
class Curve:
    timesteps: list[float]
    mean: list[float]
    lower: list[float]
    upper: list[float]
    num_runs: int


@dataclass(frozen=True)
class TableData:
    rows: int
    cols: int
    values: list[list[float]]


@dataclass(frozen=True)
class StructuredTable:
    values: list[list[float]]
    x_stride: int
    y_stride: int


@dataclass(frozen=True)
class TablePanel:
    label: str
    title: str
    path: Path
    cmap: str
    vmin: float
    vmax: float


def configure_matplotlib() -> None:
    import matplotlib as mpl
    from matplotlib import font_manager

    font_family = "DejaVu Sans"
    for candidate in ("Helvetica", "Arial"):
        try:
            font_manager.findfont(candidate, fallback_to_default=False)
        except ValueError:
            continue
        font_family = candidate
        break

    mpl.rcParams.update({
        "font.family": font_family,
        "mathtext.fontset": "custom",
        "mathtext.rm": font_family,
        "mathtext.it": f"{font_family}:italic",
        "mathtext.bf": f"{font_family}:bold",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def read_run(path: Path) -> Run:
    with path.open(newline="") as file:
        reader = csv.DictReader(file)
        required = {"timestep", *METRICS}
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"missing columns {sorted(missing)} in {path}")
        rows = list(reader)

    if not rows:
        raise ValueError(f"empty result file: {path}")
    return Run(
        path=path,
        timesteps=[float(row["timestep"]) for row in rows],
        columns={
            metric: [float(row[metric]) for row in rows]
            for metric in METRICS
        },
    )


def discover_runs(
    results_root: Path,
    cases: Mapping[str, Style],
    case_subdirectory: str | None = None,
) -> dict[str, list[Run]]:
    discovered: dict[str, list[Run]] = {}
    missing: list[Path] = []
    for case_name in cases:
        case_dir = results_root / case_name
        if case_subdirectory is not None:
            case_dir /= case_subdirectory
        paths = (
            sorted(
                path
                for path in case_dir.glob("seed-*.csv")
                if path.stem.removeprefix("seed-").isdigit()
            )
            if case_dir.is_dir()
            else []
        )
        if paths:
            discovered[case_name] = [read_run(path) for path in paths]
        else:
            missing.append(case_dir)
    if missing:
        expected = ", ".join(str(path) for path in missing)
        raise ValueError(f"missing result CSV files under: {expected}")
    return discovered


def aggregate(runs: list[Run], metric: str) -> Curve:
    timesteps = runs[0].timesteps
    for run in runs[1:]:
        if run.timesteps != timesteps:
            raise ValueError(f"timestep grid mismatch: {run.path}")

    columns = [run.columns[metric] for run in runs]
    means: list[float] = []
    deviations: list[float] = []
    for index in range(len(timesteps)):
        values = [column[index] for column in columns]
        means.append(fmean(values))
        deviations.append(pstdev(values))
    return Curve(
        timesteps=timesteps,
        mean=means,
        lower=[mean - deviation for mean, deviation in zip(means, deviations)],
        upper=[mean + deviation for mean, deviation in zip(means, deviations)],
        num_runs=len(runs),
    )


def read_table(path: Path) -> TableData:
    with path.open(newline="") as file:
        reader = csv.reader(file)
        header = next(reader, None)
        if header is None or len(header) < 2 or header[0] != "row":
            raise ValueError(f"invalid table header: {path}")
        if header[1:] != [f"a{index}" for index in range(len(header) - 1)]:
            raise ValueError(f"invalid table action columns: {path}")
        values: list[list[float]] = []
        for expected_row, record in enumerate(reader):
            if len(record) != len(header) or int(record[0]) != expected_row:
                raise ValueError(f"invalid table row {expected_row}: {path}")
            values.append([float(value) for value in record[1:]])
    if not values:
        raise ValueError(f"empty table: {path}")
    return TableData(rows=len(values), cols=len(header) - 1, values=values)


def structure_table(
    table: TableData,
    *,
    y_size: int,
    x_size: int,
    y_command_size: int,
    x_command_size: int,
) -> StructuredTable:
    expected_rows = y_size * x_size
    expected_cols = y_command_size * x_command_size
    if (table.rows, table.cols) != (expected_rows, expected_cols):
        raise ValueError(
            f"table shape mismatch: expected {(expected_rows, expected_cols)}, "
            f"got {(table.rows, table.cols)}"
        )

    grid = [
        [float("nan")] * (x_size * x_command_size)
        for _ in range(y_size * y_command_size)
    ]
    for y_observation in range(y_size):
        for x_observation in range(x_size):
            row = y_observation * x_size + x_observation
            for y_command in range(y_command_size):
                for x_command in range(x_command_size):
                    command = y_command * x_command_size + x_command
                    grid[
                        y_observation * y_command_size + y_command
                    ][
                        x_observation * x_command_size + x_command
                    ] = table.values[row][command]
    return StructuredTable(
        values=grid,
        x_stride=x_command_size,
        y_stride=y_command_size,
    )


def _boundary_positions(
    value_range: tuple[float, float],
    num_cells: int,
    stride: int,
) -> list[float]:
    low, high = value_range
    return [
        low + (high - low) * index / num_cells
        for index in range(0, num_cells + 1, stride)
    ]


def save_table_figure(
    *,
    panels: tuple[TablePanel, ...],
    y_size: int,
    x_size: int,
    y_command_size: int,
    x_command_size: int,
    x_label: str,
    y_label: str,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    origin: str,
    aspect: float,
    figure_size: tuple[float, float],
    output_stem: Path,
    pdf: bool,
    dpi: int,
    axis_label_size: float,
    tick_label_size: float,
    panel_title_size: float,
    panel_label_size: float,
    colorbar_tick_size: float,
) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    configure_matplotlib()
    import matplotlib.pyplot as plt

    if len(panels) != 6:
        raise ValueError(f"expected six table panels, got {len(panels)}")

    fig, axes = plt.subplots(3, 2, figsize=figure_size, squeeze=False)
    for ax, panel in zip(axes.ravel(), panels):
        table = structure_table(
            read_table(panel.path),
            y_size=y_size,
            x_size=x_size,
            y_command_size=y_command_size,
            x_command_size=x_command_size,
        )
        y_cells = len(table.values)
        x_cells = len(table.values[0])
        x_edges = [
            x_range[0] + (x_range[1] - x_range[0]) * index / x_cells
            for index in range(x_cells + 1)
        ]
        y_edges = [
            y_range[0] + (y_range[1] - y_range[0]) * index / y_cells
            for index in range(y_cells + 1)
        ]
        values = table.values[::-1] if origin == "upper" else table.values
        image = ax.pcolormesh(
            x_edges,
            y_edges,
            values,
            shading="flat",
            rasterized=True,
            antialiased=False,
            edgecolors="none",
            linewidth=0,
            snap=True,
            cmap=panel.cmap,
            vmin=panel.vmin,
            vmax=panel.vmax,
        )
        ax.set_xlim(x_range)
        ax.set_ylim(y_range)
        ax.set_aspect(aspect)
        for y in _boundary_positions(y_range, y_cells, table.y_stride):
            ax.axhline(y, color="black", linewidth=0.8, alpha=0.2)
        for x in _boundary_positions(x_range, x_cells, table.x_stride):
            ax.axvline(x, color="black", linewidth=0.8, alpha=0.2)
        ax.set_xlabel(x_label, fontsize=axis_label_size)
        ax.set_ylabel(y_label, fontsize=axis_label_size)
        ax.tick_params(axis="both", labelsize=tick_label_size)
        ax.set_title(panel.title, fontsize=panel_title_size)
        ax.text(
            -0.12,
            1.10,
            panel.label,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=panel_label_size,
            fontweight="bold",
        )
        colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        colorbar.solids.set_rasterized(True)
        colorbar.ax.tick_params(labelsize=colorbar_tick_size)

    fig.tight_layout()
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    png_path = output_stem.with_suffix(".png")
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight")
    saved = [png_path]
    if pdf:
        pdf_path = output_stem.with_suffix(".pdf")
        fig.savefig(pdf_path, dpi=dpi, bbox_inches="tight")
        saved.append(pdf_path)
    plt.close(fig)
    return saved


def plot_metric(
    ax: Any,
    *,
    runs_by_case: Mapping[str, list[Run]],
    cases: Mapping[str, Style],
    draw_order: tuple[str, ...],
    metric: str,
) -> None:
    if len(draw_order) != len(cases) or set(draw_order) != set(cases):
        raise ValueError("draw_order must contain every case exactly once")
    line_zorders = {
        case_name: index + 2
        for index, case_name in enumerate(draw_order)
    }

    for case_name, style in cases.items():
        curve = aggregate(runs_by_case[case_name], metric)
        ax.plot(
            curve.timesteps,
            curve.mean,
            color=style.color,
            linestyle=style.linestyle,
            linewidth=style.linewidth,
            label=f"{style.label} (n={curve.num_runs})",
            zorder=line_zorders[case_name],
        )
        ax.fill_between(
            curve.timesteps,
            curve.lower,
            curve.upper,
            color=style.color,
            alpha=0.15,
            linewidth=0,
            zorder=1,
        )


def finish_axis(
    ax: Any,
    metric_label: str,
    *,
    y_limits: tuple[float, float] | None,
    axis_label_size: float,
    tick_label_size: float,
    legend_size: float | None,
) -> None:
    ax.set_xlabel("Total timesteps", fontsize=axis_label_size)
    ax.set_ylabel(metric_label, fontsize=axis_label_size)
    ax.tick_params(axis="both", labelsize=tick_label_size)
    ax.grid(True, alpha=0.25)
    if y_limits is not None:
        ax.set_ylim(y_limits)
    if legend_size is not None:
        ax.legend(fontsize=legend_size, loc="best")


def save_figures(
    *,
    stem: str,
    cases: Mapping[str, Style],
    draw_order: tuple[str, ...],
    metric_y_limits: Mapping[str, tuple[float, float]],
    results_root: Path,
    output_dir: Path,
    pdf: bool,
    dpi: int,
    case_subdirectory: str | None = None,
) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    configure_matplotlib()
    import matplotlib.pyplot as plt

    runs_by_case = discover_runs(results_root, cases, case_subdirectory)
    output_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    for metric, (metric_label, metric_stem) in METRICS.items():
        fig, ax = plt.subplots(figsize=(7.0, 4.2))
        plot_metric(
            ax,
            runs_by_case=runs_by_case,
            cases=cases,
            draw_order=draw_order,
            metric=metric,
        )
        finish_axis(
            ax,
            metric_label,
            y_limits=metric_y_limits.get(metric),
            axis_label_size=10.0,
            tick_label_size=9.0,
            legend_size=8.0,
        )
        fig.tight_layout()

        png_path = output_dir / f"{stem}-{metric_stem}.png"
        fig.savefig(png_path, dpi=dpi, bbox_inches="tight")
        saved.append(png_path)
        if pdf:
            pdf_path = output_dir / f"{stem}-{metric_stem}.pdf"
            fig.savefig(pdf_path, bbox_inches="tight")
            saved.append(pdf_path)
        plt.close(fig)
    return saved


def save_grouped_figures(
    *,
    stem: str,
    cases: Mapping[str, Style],
    groups: Mapping[str, str],
    draw_order: tuple[str, ...],
    metric_y_limits: Mapping[str, tuple[float, float]],
    results_root: Path,
    output_dir: Path,
    pdf: bool,
    dpi: int,
) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    configure_matplotlib()
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for metric, (metric_label, metric_stem) in METRICS.items():
        fig, axes = plt.subplots(
            2,
            2,
            figsize=(FULL_WIDTH_INCHES, 5.0),
            squeeze=False,
        )
        for panel_index, (ax, (group_name, group_label)) in enumerate(
            zip(axes.ravel(), groups.items())
        ):
            runs_by_case = discover_runs(results_root, cases, group_name)
            plot_metric(
                ax,
                runs_by_case=runs_by_case,
                cases=cases,
                draw_order=draw_order,
                metric=metric,
            )
            ax.set_title(group_label, fontsize=9.0)
            ax.text(
                -0.16,
                1.11,
                chr(ord("A") + panel_index),
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=11.0,
                fontweight="bold",
            )
            finish_axis(
                ax,
                metric_label,
                y_limits=metric_y_limits.get(metric),
                axis_label_size=8.5,
                tick_label_size=8.0,
                legend_size=None,
            )

        handles, labels = axes[0][0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.01),
            ncol=len(cases),
            fontsize=7.25,
        )
        fig.tight_layout(rect=(0.0, 0.07, 1.0, 1.0))

        png_path = output_dir / f"{stem}-{metric_stem}.png"
        fig.savefig(png_path, dpi=dpi, bbox_inches="tight")
        saved.append(png_path)
        if pdf:
            pdf_path = output_dir / f"{stem}-{metric_stem}.pdf"
            fig.savefig(pdf_path, bbox_inches="tight")
            saved.append(pdf_path)
        plt.close(fig)
    return saved


def parse_cli(
    default_results_name: str,
    default_output_name: str,
) -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results-root",
        type=Path,
        default=project_root / "results" / default_results_name,
        help="Directory containing per-case result directories.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "figures" / default_output_name,
        help="Directory for generated figures.",
    )
    parser.add_argument("--pdf", action="store_true", help="Also write PDF files.")
    parser.add_argument("--dpi", type=int, default=160, help="PNG resolution.")
    return parser.parse_args()


def run_cli(
    *,
    stem: str,
    cases: Mapping[str, Style],
    draw_order: tuple[str, ...],
    metric_y_limits: Mapping[str, tuple[float, float]],
    default_results_name: str,
    default_output_name: str,
) -> None:
    args = parse_cli(default_results_name, default_output_name)

    for path in save_figures(
        stem=stem,
        cases=cases,
        draw_order=draw_order,
        metric_y_limits=metric_y_limits,
        results_root=args.results_root,
        output_dir=args.output_dir,
        pdf=args.pdf,
        dpi=args.dpi,
    ):
        print(path)


def run_grouped_cli(
    *,
    stem: str,
    cases: Mapping[str, Style],
    groups: Mapping[str, str],
    draw_order: tuple[str, ...],
    metric_y_limits: Mapping[str, tuple[float, float]],
    default_results_name: str,
    default_output_name: str,
) -> None:
    args = parse_cli(default_results_name, default_output_name)
    for path in save_grouped_figures(
        stem=stem,
        cases=cases,
        groups=groups,
        draw_order=draw_order,
        metric_y_limits=metric_y_limits,
        results_root=args.results_root,
        output_dir=args.output_dir,
        pdf=args.pdf,
        dpi=args.dpi,
    ):
        print(path)
