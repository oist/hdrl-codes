"""Median and interquartile range of evaluation logs across training seeds."""

from pathlib import Path

import numpy as np
import pandas as pd


def summarize_curve(experiment_dir: Path, metric: str) -> tuple[pd.DataFrame, int]:
    seed_dirs = sorted(
        path for path in experiment_dir.glob("seed*")
        if path.is_dir() and path.name[4:].isdigit()
    )
    if not seed_dirs:
        raise FileNotFoundError(f"No seed directories in {experiment_dir}")

    timesteps = None
    series = []
    for seed_dir in seed_dirs:
        path = seed_dir / "eval.dat"
        frame = pd.read_csv(path, usecols=["total_timesteps", metric])
        steps = frame["total_timesteps"].to_numpy(dtype=np.float64)
        values = frame[metric].to_numpy(dtype=np.float64)
        if not len(steps) or not np.isfinite(steps).all() or not np.isfinite(values).all():
            raise ValueError(f"Empty or non-finite evaluation data in {path}")
        if np.any(np.diff(steps) <= 0):
            raise ValueError(f"Evaluation timesteps must be strictly increasing in {path}")
        if timesteps is None:
            timesteps = steps
        elif not np.array_equal(steps, timesteps):
            raise ValueError(f"Inconsistent evaluation timesteps in {path}")
        series.append(values)

    values = np.column_stack(series)
    q25, q75 = np.quantile(values, [0.25, 0.75], axis=1)
    return pd.DataFrame(
        {
            "timestep": timesteps,
            "median": np.median(values, axis=1),
            "q25": q25,
            "q75": q75,
        }
    ), len(series)
