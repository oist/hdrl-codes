# Continuous HDRL experiments

Run these commands from `continuous-hdrl/` with uv and Python 3.14 or newer.

## Setup and short run

```sh
uv sync --locked
uv run --locked hdrl-train --config configs/cpnavi/hd-full.json \
  --seed 0 --jobs 1 --total-timesteps 10001 --output results/smoke
```

## Reproduce the experiments

Train each condition for one million steps with seeds 0–19.

```sh
for config in configs/cpnavi/hd-*.json; do
  uv run --locked hdrl-train --config "$config" --seed 0 --nrun 20
done

for config in configs/twip/*.json; do
  uv run --locked hdrl-train --config "$config" --seed 0 --nrun 20 --checkpoint every
done
```

Each run writes `eval.dat` to `results/<suite>/<experiment>/seed<N>/`.
TWIP's `--checkpoint every` also saves the policy at each 10,000-step evaluation.
Use a fresh `--output` directory to keep a rerun separate.

## Plot the learning curves

```sh
uv run --locked python scripts/plot_cartpole_curves.py --pdf
uv run --locked python scripts/plot_twip_curves.py --pdf
```

The scripts read `results/` and write figures to `figures/`. Curves show the
median and interquartile range across seeds. Use `--results-root` and
`--output-dir` for custom paths.

## Optional Flat SAC baseline

```sh
uv run --locked hdrl-train --config configs/cpnavi/flat-sac-freq20.json \
  --seed 0 --nrun 20
```
