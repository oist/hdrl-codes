#include "gridwalk_experiment.hpp"

namespace {

constexpr auto reuse_source = std::to_array<std::string_view>({
  "WWWWWWWWWWWWWWW",
  "W.............W",
  "W.S.........S.W",
  "W.............W",
  "W.............W",
  "W.............W",
  "W......G......W",
  "W.............W",
  "W.............W",
  "W.............W",
  "W.S.........S.W",
  "W.............W",
  "WWWWWWWWWWWWWWW",
});

constexpr auto reuse_target = std::to_array<std::string_view>({
  "WWWWWWWWWWWWWWW",
  "W.......W.....W",
  "W.....W.W..S..W",
  "W.....W.W.....W",
  "W.....W.......W",
  "W.....WWWWWW.WW",
  "WW.WWWW.......W",
  "W.....WWW.WWWWW",
  "W.....W.......W",
  "W.....WWW.....W",
  "W.G...........W",
  "W.....W.......W",
  "WWWWWWWWWWWWWWW",
});

const hdrl::Options defaults{
  .total_timesteps = 1'000'000,
  .eval_interval = 10'000,
  .eval_episodes = 100,
  .max_steps = 500,
  .runs = 20,
  .seed = 42,
  .eval_seed = 42,
  .env = "all",
  .output = "results/gw-lolevel-reuse",
  .help = false,
};

constexpr hdrl::HDAgent<hdrl::GridWalk>::Config reuse_config{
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
  .all_commands = false,
};

constexpr auto source_agent_config = reuse_config;
constexpr auto reused_agent_config = reuse_config;

constexpr hdrl::HDAgent<hdrl::GridWalk>::Config scratch_agent_config{
  .high = reuse_config.high,
  .low = reuse_config.low,
  .lambda_reward = reuse_config.lambda_reward,
  .all_commands = true,
};

constexpr hdrl::GridWalk::Config source_env{"reuse-source", true, reuse_source};
constexpr hdrl::GridWalk::Config target_env{"reuse-target", true, reuse_target};

}  // namespace

namespace hdrl {
inline void run_lolevel_reuse_case(
    const Options& options,
    bool reuse_low,
    GridWalk::Config source_config,
    GridWalk::Config target_config,
    HDAgent<GridWalk>::Config source_agent_config,
    HDAgent<GridWalk>::Config reused_agent_config,
    HDAgent<GridWalk>::Config scratch_agent_config) {
  const std::string_view name = reuse_low ? "gw-lolevel-reuse" : "gw-lolevel-scratch";
  const auto source_steps = options.total_timesteps / 2;
  const auto target_steps = options.total_timesteps - source_steps;
  const GridWalk source(source_config);
  const GridWalk target(target_config);

  for (std::int64_t run = 0; run < options.runs; ++run) {
    const auto train_seed = options.seed + static_cast<std::uint64_t>(run);
    const auto eval_seed = options.eval_seed + static_cast<std::uint64_t>(run);
    const auto output_dir = options.output / name;
    auto source_agent = make_hd_agent(source, source_agent_config);
    auto state = make_training_state(source, source_agent, train_seed);
    run_phase(source, source_agent, options, eval_seed, source_steps, state);

    if (reuse_low) {
      auto target_agent = make_hd_agent(target, reused_agent_config, source_agent.low_module());
      state = switch_environment(std::move(state), target, target_agent);
      run_phase(target, target_agent, options, eval_seed, target_steps, state);
      write_agent_tables(output_dir, train_seed, target_agent);
    } else {
      // The comparison condition starts with a fresh standard lower module.
      auto target_agent = make_hd_agent(target, scratch_agent_config);
      state = switch_environment(std::move(state), target, target_agent);
      run_phase(target, target_agent, options, eval_seed, target_steps, state);
      write_agent_tables(output_dir, train_seed, target_agent);
    }

    const auto filename = output_dir / ("seed-" + std::to_string(train_seed) + ".csv");
    write_evaluations(filename, state.evaluations);
    const auto& final = state.evaluations.back();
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
      hdrl::print_help("gw-lolevel-reuse", defaults, false);
      std::cout << "\n--steps is split evenly between source and target phases.\n";
      return 0;
    }
    hdrl::run_lolevel_reuse_case(
      options,
      true,
      source_env,
      target_env,
      source_agent_config,
      reused_agent_config,
      scratch_agent_config);
    hdrl::run_lolevel_reuse_case(
      options,
      false,
      source_env,
      target_env,
      source_agent_config,
      reused_agent_config,
      scratch_agent_config);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
  }
}
