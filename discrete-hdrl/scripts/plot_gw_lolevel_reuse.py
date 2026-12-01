"""Plot the GridWalk lower-level module reuse comparison."""

from plot_common import Style, run_cli


CASES = {
    "gw-lolevel-reuse": Style("Reuse lower module", "tab:red", linewidth=1.5),
    "gw-lolevel-scratch": Style("Fresh lower module", "tab:blue", linestyle="dashed"),
}

DRAW_ORDER = tuple(reversed(CASES))

Y_LIMITS = {
    "success_rate": (-0.05, 1.05),
}


if __name__ == "__main__":
    run_cli(
        stem="gridworld-lolevel-reuse",
        cases=CASES,
        draw_order=DRAW_ORDER,
        metric_y_limits=Y_LIMITS,
        default_results_name="gw-lolevel-reuse",
        default_output_name="gridworld-lolevel-reuse",
    )
