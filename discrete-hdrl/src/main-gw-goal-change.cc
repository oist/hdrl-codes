#include "gridwalk_experiment.hpp"

namespace {

constexpr std::array<std::string_view, 13> goal_before{
  "WWWWWWWWWWWWW",
  "W.....W.....W",
  "W.S...W.....W",
  "W.....W.....W",
  "W...........W",
  "W.....W.....W",
  "WW.WWWW.....W",
  "W.....WWW.WWW",
  "W.....W.....W",
  "W.....W..G..W",
  "W...........W",
  "W.....W.....W",
  "WWWWWWWWWWWWW",
};

constexpr std::array<std::string_view, 13> goal_after{
  "WWWWWWWWWWWWW",
  "W.....W.....W",
  "W.S...W.....W",
  "W.....W.....W",
  "W...........W",
  "W.....W.....W",
  "WW.WWWW.....W",
  "W.....WWW.WWW",
  "W.....W.....W",
  "W...........W",
  "W...........W",
  "W.....W..G..W",
  "WWWWWWWWWWWWW",
};

const hdrl::Options defaults{
  .total_timesteps = 1'000'000,
  .eval_interval = 10'000,
  .eval_episodes = 100,
  .max_steps = 500,
  .runs = 20,
  .seed = 42,
  .eval_seed = 42,
  .env = "all",
  .output = "results/gw-goal-change",
  .help = false,
};

constexpr hdrl::QLearning::Config flat_config{
  .alpha = 0.2,
  .gamma = 0.99,
  .epsilon = 0.05,
};

constexpr hdrl::HDAgent<hdrl::GridWalk>::Config hd_config{
  .high = {
    .relabel = true,
    .pruning = true,
    .alpha = 0.1,
    .gamma = 0.99,
    .epsilon = 0.05,
    .pruning_decay = 0.8,
    .masking_threshold = 0.01,
  },
  .low = {
    .relabel = false,
    .pruning = false,
    .alpha = 0.1,
    .gamma = 0.9,
    .epsilon = 0.05,
    .pruning_decay = 0.8,
    .masking_threshold = 0.01,
  },
  .lambda_reward = 0.01,
  .all_commands = true,
};

constexpr hdrl::GridWalk::Config source_env{"goal-before", true, goal_before};
constexpr hdrl::GridWalk::Config target_env{"goal-after", true, goal_after};

}  // namespace

namespace hdrl {

inline void run_goal_change_case(
    const Options& options,
    bool hierarchical,
    GridWalk::Config source_config,
    GridWalk::Config target_config,
    QLearning::Config flat_config,
    HDAgent<GridWalk>::Config hd_config) {
  const std::string_view name = hierarchical ? "gw-goal-change-hd-full" : "gw-goal-change-flat";
  const GridWalk source(source_config);
  const GridWalk target(target_config);
  for (std::int64_t run = 0; run < options.runs; ++run) {
    const auto train_seed = options.seed + static_cast<std::uint64_t>(run);
    const auto eval_seed = options.eval_seed + static_cast<std::uint64_t>(run);
    const auto output_dir = options.output / name;
    std::vector<Evaluation> evaluations;
    if (hierarchical) {
      auto agent = make_hd_agent(source, hd_config);
      auto state = make_training_state(source, agent, train_seed);
      run_phase(source, agent, options, eval_seed, options.total_timesteps, state);
      state = switch_environment(std::move(state), target, agent);
      run_phase(target, agent, options, eval_seed, options.total_timesteps, state);
      evaluations = std::move(state.evaluations);
      write_agent_tables(output_dir, train_seed, agent);
    } else {
      auto agent = make_flat_agent(source, flat_config);
      auto state = make_training_state(source, agent, train_seed);
      run_phase(source, agent, options, eval_seed, options.total_timesteps, state);
      state = switch_environment(std::move(state), target, agent);
      run_phase(target, agent, options, eval_seed, options.total_timesteps, state);
      evaluations = std::move(state.evaluations);
      write_agent_tables(output_dir, train_seed, agent);
    }

    const auto filename = output_dir /
      ("seed-" + std::to_string(train_seed) + ".csv");
    write_evaluations(filename, evaluations);
    const auto& final = evaluations.back();
    std::cout << name
              << " seed=" << train_seed
              << " success="
              << static_cast<double>(final.successes) /
                   static_cast<double>(final.reward.count)
              << " -> " << filename.string() << '\n';
  }
}

} // namespace hdrl

int main(int argc, char** argv) {
  try {
    const auto options = hdrl::parse_options(argc, argv, defaults);
    if (options.help) {
      hdrl::print_help("gw-goal-change", defaults, false);
      std::cout << "\n--steps is the number of steps in each phase.\n";
      return 0;
    }
    hdrl::run_goal_change_case(options, false, source_env, target_env, flat_config, hd_config);
    hdrl::run_goal_change_case(options, true, source_env, target_env, flat_config, hd_config);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
  }
}
