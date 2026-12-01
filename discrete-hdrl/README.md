# Discrete HDRL experiments

Run these commands from `discrete-hdrl/`. Building requires a C++23 compiler and
CMake 3.25 or newer. Plotting uses uv and Python 3.14 or newer.

## Build and test

```sh
cmake --preset release
cmake --build --preset release --parallel
ctest --preset release
```

## Short run and plot

Run GridWalk goal change with one seed and 20,000 steps per phase.

```sh
./build/release/gw-goal-change --steps 20000 --runs 1 \
  --output results/smoke/gw-goal-change

uv sync --locked
uv run --locked python scripts/plot_gw_goal_change.py \
  --results-root results/smoke/gw-goal-change \
  --output-dir figures/smoke/gw-goal-change --pdf
```

## Reproduce the experiments

The defaults run 20 seeds (GridWalk 42–61, CartPole 7–26). Goal change runs
one million steps per phase. The other experiments run one million steps total.

```sh
./build/release/gw-standard
./build/release/gw-hindsight-none
./build/release/gw-goal-change
./build/release/gw-lolevel-reuse
./build/release/cartpole-discretized
```

Each program writes CSVs to `results/<experiment>/`. Use `--help` for options
and `--output` with a fresh directory to keep a rerun separate.

## Reproduce the figures and statistics

```sh
uv run --locked python scripts/plot_gw_standard.py --pdf
uv run --locked python scripts/plot_gw_hindsight_none.py --pdf
uv run --locked python scripts/plot_gw_goal_change.py --pdf
uv run --locked python scripts/plot_gw_lolevel_reuse.py --pdf
uv run --locked python scripts/plot_cartpole_discretized.py --pdf
uv run --locked python scripts/plot_gw_standard_tables.py --pdf
uv run --locked python scripts/plot_cartpole_discretized_tables.py --pdf
uv run --locked python scripts/stat_gw_table.py
```

The scripts read `results/` and write to `figures/` or `stats/`. Use
`--results-root` to point a script at an experiment's results elsewhere.
