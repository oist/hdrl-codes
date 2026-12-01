"""Summarize GridWalk success-rate learning curves by method and environment."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean, pstdev


METHODS = {
    "gw-hd-full": "HD Full",
    "gw-hd-pruning": "HD Pruning",
    "gw-hd-relabel": "HD Relabel",
    "gw-hd-base": "HD Base",
    "gw-flat": "Flat Q",
}

ENVIRONMENTS = {
    "four_rooms-deterministic": "Wall Boundary / Deterministic",
    "four_rooms-stochastic": "Wall Boundary / Stochastic",
    "four_rooms_pit-deterministic": "Pit Boundary / Deterministic",
    "four_rooms_pit-stochastic": "Pit Boundary / Stochastic",
}

SUCCESS_TOLERANCE = 1e-12


@dataclass(frozen=True)
class SeedStats:
    method: str
    case: str
    environment: str
    environment_id: str
    seed: int
    sr_auc: float
    tte_sr1_observed: bool
    tte_sr1_timesteps: float | None
    post_tte_aoc: float | None


def is_full_success(value: float) -> bool:
    return value >= 1.0 - SUCCESS_TOLERANCE


def seed_from_path(path: Path) -> int:
    suffix = path.stem.removeprefix("seed-")
    if not suffix.isdigit():
        raise ValueError(f"invalid seed result filename: {path}")
    return int(suffix)


def read_success_curve(path: Path) -> tuple[list[float], list[float]]:
    with path.open(newline="") as file:
        reader = csv.DictReader(file)
        required = {"timestep", "success_rate"}
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"missing columns {sorted(missing)} in {path}")
        rows = list(reader)

    if len(rows) < 2:
        raise ValueError(f"expected at least two evaluations in {path}")

    timesteps = [float(row["timestep"]) for row in rows]
    success_rates = [float(row["success_rate"]) for row in rows]
    if any(
        current <= previous
        for previous, current in zip(timesteps, timesteps[1:])
    ):
        raise ValueError(f"timesteps must be strictly increasing in {path}")
    if any(rate < 0.0 or rate > 1.0 for rate in success_rates):
        raise ValueError(f"success_rate must be in [0, 1] in {path}")
    return timesteps, success_rates


def compute_seed_stats(
    path: Path,
    *,
    method: str,
    case: str,
    environment: str,
    environment_id: str,
) -> SeedStats:
    timesteps, success_rates = read_success_curve(path)
    duration = timesteps[-1] - timesteps[0]
    area = sum(
        (left_rate + right_rate) * 0.5 * (right_time - left_time)
        for left_time, right_time, left_rate, right_rate in zip(
            timesteps,
            timesteps[1:],
            success_rates,
            success_rates[1:],
        )
    )
    sr_auc = area / duration

    first_full = next(
        (
            index
            for index, success_rate in enumerate(success_rates)
            if is_full_success(success_rate)
        ),
        None,
    )
    if first_full is None:
        tte_sr1_timesteps = None
        post_tte_aoc = None
    else:
        tte_sr1_timesteps = timesteps[first_full]
        post_tte_duration = timesteps[-1] - timesteps[first_full]
        if post_tte_duration == 0.0:
            post_tte_aoc = None
        else:
            deficit_area = sum(
                ((1.0 - left_rate) + (1.0 - right_rate))
                * 0.5
                * (right_time - left_time)
                for left_time, right_time, left_rate, right_rate in zip(
                    timesteps[first_full:],
                    timesteps[first_full + 1:],
                    success_rates[first_full:],
                    success_rates[first_full + 1:],
                )
            )
            post_tte_aoc = deficit_area / post_tte_duration

    return SeedStats(
        method=method,
        case=case,
        environment=environment,
        environment_id=environment_id,
        seed=seed_from_path(path),
        sr_auc=sr_auc,
        tte_sr1_observed=first_full is not None,
        tte_sr1_timesteps=tte_sr1_timesteps,
        post_tte_aoc=post_tte_aoc,
    )


def discover_seed_stats(results_root: Path) -> list[SeedStats]:
    rows: list[SeedStats] = []
    for case, method in METHODS.items():
        for environment_id, environment in ENVIRONMENTS.items():
            result_dir = results_root / case / environment_id
            paths = sorted(
                (
                    path
                    for path in result_dir.glob("seed-*.csv")
                    if path.stem.removeprefix("seed-").isdigit()
                ),
                key=seed_from_path,
            )
            if not paths:
                raise ValueError(f"missing result CSV files under {result_dir}")
            rows.extend(
                compute_seed_stats(
                    path,
                    method=method,
                    case=case,
                    environment=environment,
                    environment_id=environment_id,
                )
                for path in paths
            )
    return rows


def mean_std(values: list[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    return fmean(values), pstdev(values)


def aggregate_stats(seed_rows: list[SeedStats]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for case, method in METHODS.items():
        for environment_id, environment in ENVIRONMENTS.items():
            selected = [
                row
                for row in seed_rows
                if row.case == case and row.environment_id == environment_id
            ]
            auc_mean, auc_std = mean_std([row.sr_auc for row in selected])
            tte_values = [
                row.tte_sr1_timesteps
                for row in selected
                if row.tte_sr1_timesteps is not None
            ]
            post_tte_aoc_values = [
                row.post_tte_aoc
                for row in selected
                if row.post_tte_aoc is not None
            ]
            tte_mean, tte_std = mean_std(tte_values)
            post_tte_aoc_mean, post_tte_aoc_std = mean_std(
                post_tte_aoc_values
            )
            reached = len(tte_values)
            rows.append({
                "method": method,
                "case": case,
                "environment": environment,
                "environment_id": environment_id,
                "runs": len(selected),
                "sr_auc_mean": auc_mean,
                "sr_auc_std": auc_std,
                "tte_sr1_observed_runs": reached,
                "tte_sr1_observed_rate": reached / len(selected),
                "tte_sr1_mean_timesteps": tte_mean,
                "tte_sr1_std_timesteps": tte_std,
                "post_tte_aoc_mean": post_tte_aoc_mean,
                "post_tte_aoc_std": post_tte_aoc_std,
            })
    return rows


def csv_value(value: object) -> object:
    if value is None:
        return ""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, float):
        return f"{value:.12g}"
    return value


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: csv_value(value)
                for key, value in row.items()
            })


def format_mean_std(mean: object, std: object, digits: int) -> str:
    if mean is None or std is None:
        return "-"
    return f"{float(mean):.{digits}f} +/- {float(std):.{digits}f}"


def write_markdown(path: Path, rows: list[dict[str, object]]) -> None:
    lines = [
        "# GridWalk success-rate statistics",
        "",
        "| Method | Environment | n | SR-AUC | TTE-SR1.0 | Reached SR=1.0 | "
        "Post-TTE AOC |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| "
            + " | ".join([
                str(row["method"]),
                str(row["environment"]),
                str(row["runs"]),
                format_mean_std(row["sr_auc_mean"], row["sr_auc_std"], 3),
                format_mean_std(
                    row["tte_sr1_mean_timesteps"],
                    row["tte_sr1_std_timesteps"],
                    0,
                ),
                (
                    f"{row['tte_sr1_observed_runs']}/{row['runs']} "
                    f"({float(row['tte_sr1_observed_rate']):.0%})"
                ),
                format_mean_std(
                    row["post_tte_aoc_mean"],
                    row["post_tte_aoc_std"],
                    3,
                ),
            ])
            + " |"
        )

    lines.extend([
        "",
        "- SR-AUC: trapezoidal area under the success-rate curve, normalized "
        "by the observed timestep span.",
        "- TTE-SR1.0: first evaluated timestep with success rate equal to 1.0.",
        "- Post-TTE AOC: trapezoidal area over the success-rate curve "
        "(1 - SR) after TTE-SR1.0, normalized by the remaining timestep span.",
        "- TTE and Post-TTE AOC summaries include only runs that reached "
        "SR=1.0.",
        "- Values are mean +/- population standard deviation across seeds.",
        "",
    ])
    path.write_text("\n".join(lines))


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
        default=project_root / "stats",
    )
    args = parser.parse_args()

    seed_stats = discover_seed_stats(args.results_root)
    table_rows = aggregate_stats(seed_stats)

    seed_path = args.output_dir / "gridworld-success-seed-stats.csv"
    table_path = args.output_dir / "gridworld-success-table.csv"
    markdown_path = args.output_dir / "gridworld-success-table.md"

    write_csv(
        seed_path,
        [
            {
                "method": row.method,
                "case": row.case,
                "environment": row.environment,
                "environment_id": row.environment_id,
                "seed": row.seed,
                "sr_auc": row.sr_auc,
                "tte_sr1_observed": row.tte_sr1_observed,
                "tte_sr1_timesteps": row.tte_sr1_timesteps,
                "post_tte_aoc": row.post_tte_aoc,
            }
            for row in seed_stats
        ],
    )
    write_csv(table_path, table_rows)
    write_markdown(markdown_path, table_rows)

    print(seed_path)
    print(table_path)
    print(markdown_path)


if __name__ == "__main__":
    main()
