"""Plot the five discretized CartPole cases."""

from plot_common import Style, run_cli


CASES = {
    "cartpole-hd-full": Style("HD Full", "tab:red", "solid", linewidth=1.8),
    "cartpole-hd-pruning": Style("HD Pruning", "tab:green", "dashed"),
    "cartpole-hd-relabel": Style("HD Relabel", "tab:blue", "dashdot"),
    "cartpole-hd-base": Style("HD Base", "tab:orange", "dotted"),
    "cartpole-flat": Style("Flat Q", "black", "solid", linewidth=1.0),
}

DRAW_ORDER = tuple(reversed(CASES))

Y_LIMITS = {
    "success_rate": (-0.05, 1.05),
}


if __name__ == "__main__":
    run_cli(
        stem="cartpole-discretized",
        cases=CASES,
        draw_order=DRAW_ORDER,
        metric_y_limits=Y_LIMITS,
        default_results_name="cartpole-discretized",
        default_output_name="cartpole-discretized",
    )
