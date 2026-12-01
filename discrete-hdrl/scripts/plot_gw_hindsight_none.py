"""Plot GridWalk cases with low-level context hindsight disabled."""

from plot_common import Style, run_grouped_cli


CASES = {
    "gw-hindsight-none-hd-full": Style("HD Full", "tab:red", "solid", linewidth=1.5),
    "gw-hindsight-none-hd-pruning": Style("HD Pruning", "tab:green", "dashed"),
    "gw-hindsight-none-hd-relabel": Style("HD Relabel", "tab:blue", "dashdot"),
    "gw-hindsight-none-hd-base": Style("HD Base", "tab:orange", "dotted"),
}

DRAW_ORDER = tuple(reversed(CASES))

ENVIRONMENTS = {
    "four_rooms-deterministic": "Wall Boundary / Deterministic",
    "four_rooms-stochastic": "Wall Boundary / Stochastic",
    "four_rooms_pit-deterministic": "Pit Boundary / Deterministic",
    "four_rooms_pit-stochastic": "Pit Boundary / Stochastic",
}

Y_LIMITS = {
    "reward_mean": (-20.0, 15.0),
    "success_rate": (-0.05, 1.05),
}


if __name__ == "__main__":
    run_grouped_cli(
        stem="gridworld-hindsight-none",
        cases=CASES,
        draw_order=DRAW_ORDER,
        groups=ENVIRONMENTS,
        metric_y_limits=Y_LIMITS,
        default_results_name="gw-hindsight-none",
        default_output_name="gridworld-hindsight-none",
    )
