"""Plot the flat and HD Full GridWalk goal-change cases."""

from plot_common import Style, run_cli


CASES = {
    "gw-goal-change-flat": Style("Flat Q-Learning", "black", linestyle="dashed"),
    "gw-goal-change-hd-full": Style("HD Full", "tab:red", linewidth=1.5),
}

DRAW_ORDER = tuple(CASES)

Y_LIMITS = {
    "success_rate": (-0.05, 1.05),
}


if __name__ == "__main__":
    run_cli(
        stem="gridworld-goal-change",
        cases=CASES,
        draw_order=DRAW_ORDER,
        metric_y_limits=Y_LIMITS,
        default_results_name="gw-goal-change",
        default_output_name="gridworld-goal-change",
    )
