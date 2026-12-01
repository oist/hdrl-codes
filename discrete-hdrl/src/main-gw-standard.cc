#include "gridwalk_experiment.hpp"

namespace {

constexpr std::array<std::string_view, 13> four_rooms{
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

constexpr std::array<std::string_view, 13> four_rooms_pit{
  "PPPPPPPPPPPPP",
  "P.....W.....P",
  "P.S...W.....P",
  "P.....W.....P",
  "P...........P",
  "P.....W.....P",
  "PW.WWWW.....P",
  "P.....WWW.WWP",
  "P.....W.....P",
  "P.....W..G..P",
  "P...........P",
  "P.....W.....P",
  "PPPPPPPPPPPPP",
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
  .output = "results/gw-standard",
  .help = false,
};

constexpr hdrl::QLearning::Config flat_config{
  .alpha = 0.2,
  .gamma = 0.99,
  .epsilon = 0.05,
};

constexpr hdrl::HDAgent<hdrl::GridWalk>::Config hd_config{
  .high = {
    .relabel = false,
    .pruning = false,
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

constexpr std::array environments{
  hdrl::GridWalk::Config{
    "four_rooms-deterministic", false, four_rooms},
  hdrl::GridWalk::Config{
    "four_rooms-stochastic", true, four_rooms},
  hdrl::GridWalk::Config{
    "four_rooms_pit-deterministic", false, four_rooms_pit},
  hdrl::GridWalk::Config{
    "four_rooms_pit-stochastic", true, four_rooms_pit},
};

constexpr std::array experiments{
  hdrl::Experiment::Flat,
  hdrl::Experiment::HDFull,
  hdrl::Experiment::HDPruning,
  hdrl::Experiment::HDRelabel,
  hdrl::Experiment::HDBase,
};

}  // namespace

int main(int argc, char** argv) {
  try {
    const auto options = hdrl::parse_options(argc, argv, defaults);
    if (options.help) {
      hdrl::print_help("gw-standard", defaults, true);
      return 0;
    }
    for (const auto experiment : experiments) {
      hdrl::run_standard_case(
        options, experiment, environments, flat_config, hd_config);
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
  }
}
