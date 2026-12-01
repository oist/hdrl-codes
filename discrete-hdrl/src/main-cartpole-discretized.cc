#include "cartpole_experiment.hpp"

namespace {

using hdrl::cartpole::CartPole;

const hdrl::cartpole::Options defaults{
  .total_timesteps = 1'000'000,
  .eval_interval = 10'000,
  .eval_episodes = 100,
  .max_steps = 500,
  .runs = 20,
  .seed = 7,
  .eval_seed = 1'000'007,
  .output = "results/cartpole-discretized",
  .help = false,
};

constexpr CartPole::State goal_low{-1.0, -0.6, -0.1, -0.6};
constexpr CartPole::State goal_high{1.0, 0.6, 0.1, 0.6};

constexpr CartPole::Config flat_env_config{
  .bins = {22, 22, 22, 22},
  .goal_low = goal_low,
  .goal_high = goal_high,
};

constexpr CartPole::Config hd_env_config{
  .bins = {22, 42, 22, 22},
  .goal_low = goal_low,
  .goal_high = goal_high,
};

constexpr hdrl::QLearning::Config flat_agent_config{
  .alpha = 0.2,
  .gamma = 0.995,
  .epsilon = 0.1,
};

constexpr hdrl::HDAgent<CartPole>::Config hd_agent_config{
  .high = {
    .relabel = false,
    .pruning = false,
    .alpha = 0.01,
    .gamma = 0.995,
    .epsilon = 0.1,
    .pruning_decay = 0.99,
    .masking_threshold = 0.01,
  },
  .low = {
    .relabel = false,
    .pruning = false,
    .alpha = 0.05,
    .gamma = 0.99,
    .epsilon = 0.1,
    .pruning_decay = 0.99,
    .masking_threshold = 0.01,
  },
  .lambda_reward = 0.005,
  .all_commands = true,
};

constexpr std::array experiments{
  hdrl::cartpole::Experiment::Flat,
  hdrl::cartpole::Experiment::HDFull,
  hdrl::cartpole::Experiment::HDPruning,
  hdrl::cartpole::Experiment::HDRelabel,
  hdrl::cartpole::Experiment::HDBase,
};

}  // namespace

int main(int argc, char** argv) {
  try {
    const auto options =
      hdrl::cartpole::parse_options(argc, argv, defaults);
    if (options.help) {
      hdrl::cartpole::print_help("cartpole-discretized", defaults);
      return 0;
    }
    for (const auto experiment : experiments) {
      hdrl::cartpole::run_case(
        options,
        experiment,
        flat_env_config,
        hd_env_config,
        flat_agent_config,
        hd_agent_config);
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
  }
}
