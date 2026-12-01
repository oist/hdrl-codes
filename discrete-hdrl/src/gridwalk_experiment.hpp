#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "agents.hpp"
#include "gridwalk.hpp"

namespace hdrl {

inline auto make_flat_agent(
    const GridWalk& env,
    QLearning::Config config) {
  return FlatAgent<GridWalk>(env, config);
}

inline auto make_hd_agent(
    const GridWalk& env,
    HDAgent<GridWalk>::Config config) {
  return HDAgent<GridWalk>(env, config);
}

inline auto make_hd_agent(
    const GridWalk& env,
    HDAgent<GridWalk>::Config config,
    HDModule low) {
  return HDAgent<GridWalk>(env, config, std::move(low));
}

struct Options {
  std::int64_t total_timesteps;
  std::int64_t eval_interval;
  std::int64_t eval_episodes;
  std::int64_t max_steps;
  std::int64_t runs;
  std::uint64_t seed;
  std::uint64_t eval_seed;
  std::string env;
  std::filesystem::path output;
  bool help;
};

inline std::string_view next_argument(int argc, char** argv, int& index) {
  require(index + 1 < argc, "missing command-line value");
  return argv[++index];
}

inline Options parse_options(int argc, char** argv, Options options) {
  for (int i = 1; i < argc; ++i) {
    const std::string_view argument{argv[i]};
    if (argument == "--steps") {
      options.total_timesteps = std::stoll(std::string(next_argument(argc, argv, i)));
    } else if (argument == "--eval-interval") {
      options.eval_interval = std::stoll(std::string(next_argument(argc, argv, i)));
    } else if (argument == "--eval-episodes") {
      options.eval_episodes = std::stoll(std::string(next_argument(argc, argv, i)));
    } else if (argument == "--max-steps") {
      options.max_steps = std::stoll(std::string(next_argument(argc, argv, i)));
    } else if (argument == "--runs") {
      options.runs = std::stoll(std::string(next_argument(argc, argv, i)));
    } else if (argument == "--seed") {
      options.seed = std::stoull(std::string(next_argument(argc, argv, i)));
    } else if (argument == "--eval-seed") {
      options.eval_seed = std::stoull(std::string(next_argument(argc, argv, i)));
    } else if (argument == "--env") {
      options.env = next_argument(argc, argv, i);
    } else if (argument == "--output") {
      options.output = next_argument(argc, argv, i);
    } else if (argument == "--help" || argument == "-h") {
      options.help = true;
    } else {
      throw std::runtime_error("unknown option: " + std::string(argument));
    }
  }
  require(options.total_timesteps >= 0, "steps must be non-negative");
  require(options.eval_interval > 0, "eval interval must be positive");
  require(options.eval_episodes > 0, "eval episodes must be positive");
  require(options.max_steps > 0, "max steps must be positive");
  require(options.runs > 0, "runs must be positive");
  return options;
}

template<class Agent>
Evaluation evaluate(const GridWalk& env, const Agent& agent, RNG& rng, const Options& options, const std::int64_t timestep) {
  Evaluation result{.timestep = timestep};
  for (std::int64_t episode = 0; episode < options.eval_episodes; ++episode) {
    auto state = env.reset(rng);
    auto observation = env.observe(state);
    typename Agent::Context context{};
    agent.reset(context, observation, rng);
    double reward = 0.0;
    bool success = false;
    bool done = false;
    std::int64_t length = 0;
    for (; length < options.max_steps; ++length) {
      const auto sample = agent.sample(context, observation, true, rng);
      const auto step = env.step(state, sample.action, rng);
      reward += step.reward();
      state = step.state;
      observation = step.observation;
      success = step.success;
      done = step.done();
      if (done) {
        ++length;
        break;
      }
    }
    result.reward.push(reward);
    result.length.push(static_cast<double>(length));
    result.successes += success ? 1 : 0;
    result.done += (done || length >= options.max_steps) ? 1 : 0;
  }
  return result;
}

template<class Agent>
std::vector<Evaluation> train(const GridWalk& env, Agent& agent, const Options& options, std::uint64_t train_seed, std::uint64_t eval_seed) {
  RNG train_rng(train_seed);
  auto state = env.reset(train_rng);
  auto observation = env.observe(state);
  typename Agent::Context context{};
  agent.reset(context, observation, train_rng);
  std::int64_t episode_steps = 0;
  std::uint64_t eval_index = 0;

  std::vector<Evaluation> evaluations;
  const auto run_evaluation = [&](std::int64_t timestep) {
    RNG eval_rng(eval_seed + eval_index++);
    return evaluate(env, agent, eval_rng, options, timestep);
  };
  evaluations.push_back(run_evaluation(0));
  for (std::int64_t timestep = 1; timestep <= options.total_timesteps; ++timestep) {
    const auto sample = agent.sample(context, observation, false, train_rng);
    const auto step = env.step(state, sample.action, train_rng);
    agent.learn(context, step, train_rng);
    state = step.state;
    observation = step.observation;
    ++episode_steps;

    if (step.done() || episode_steps >= options.max_steps) {
      state = env.reset(train_rng);
      observation = env.observe(state);
      agent.reset(context, observation, train_rng);
      episode_steps = 0;
    }
    if (timestep % options.eval_interval == 0) {
      evaluations.push_back(run_evaluation(timestep));
    }
  }
  return evaluations;
}

template<class Agent>
struct TrainingState {
  RNG train_rng;
  GridWalk::State state;
  GridWalk::Observation observation;
  typename Agent::Context agent_context;
  std::int64_t episode_steps{};
  std::int64_t total_steps{};
  std::int64_t next_eval{};
  std::vector<Evaluation> evaluations;
};

template<class Agent>
TrainingState<Agent> make_training_state(const GridWalk& env, const Agent& agent, std::uint64_t seed) {
  RNG rng(seed);
  auto state = env.reset(rng);
  auto observation = env.observe(state);
  typename Agent::Context agent_context{};
  agent.reset(agent_context, observation, rng);
  return TrainingState<Agent>{
    .train_rng = std::move(rng),
    .state = state,
    .observation = observation,
    .agent_context = agent_context,
  };
}

template<class Agent>
TrainingState<Agent> switch_environment(TrainingState<Agent> previous, const GridWalk& env, const Agent& agent) {
  RNG setup_rng = previous.train_rng;
  auto state = env.reset(setup_rng);
  auto observation = env.observe(state);
  typename Agent::Context agent_context{};
  agent.reset(agent_context, observation, setup_rng);
  return TrainingState<Agent>{
    .train_rng = previous.train_rng,
    .state = state,
    .observation = observation,
    .agent_context = agent_context,
    .episode_steps = 0,
    .total_steps = previous.total_steps,
    .next_eval = previous.next_eval,
    .evaluations = std::move(previous.evaluations),
  };
}

template<class Agent>
void run_phase(const GridWalk& env, Agent& agent, const Options& options, std::uint64_t eval_seed, std::int64_t additional_steps, TrainingState<Agent>& training_state) {
  const auto run_due_evaluations = [&] {
    while (training_state.total_steps >= training_state.next_eval) {
      RNG eval_rng(eval_seed + static_cast<std::uint64_t>(training_state.evaluations.size()));
      training_state.evaluations.push_back(evaluate(env, agent, eval_rng, options, training_state.next_eval));
      training_state.next_eval += options.eval_interval;
    }
  };

  run_due_evaluations();
  const auto target_steps = training_state.total_steps + additional_steps;
  while (training_state.total_steps < target_steps) {
    const auto sample = agent.sample(training_state.agent_context, training_state.observation, false, training_state.train_rng);
    const auto step = env.step(training_state.state, sample.action, training_state.train_rng);
    agent.learn(training_state.agent_context, step, training_state.train_rng);
    training_state.state = step.state;
    training_state.observation = step.observation;
    ++training_state.episode_steps;
    ++training_state.total_steps;

    if (step.done() || training_state.episode_steps >= options.max_steps) {
      training_state.state = env.reset(training_state.train_rng);
      training_state.observation = env.observe(training_state.state);
      agent.reset(training_state.agent_context, training_state.observation, training_state.train_rng);
      training_state.episode_steps = 0;
    }
    run_due_evaluations();
  }
}

inline void write_evaluations(const std::filesystem::path& filename, const std::vector<Evaluation>& evaluations) {
  std::filesystem::create_directories(filename.parent_path());
  std::ofstream output(filename);
  require(output.good(), "cannot open output file");
  output << "timestep,reward_mean,reward_std,length_mean,length_std,success_rate,done_rate\n";
  output << std::setprecision(17);
  for (const auto& evaluation : evaluations) {
    const auto episodes = static_cast<double>(evaluation.reward.count);
    output << evaluation.timestep << ','
           << evaluation.reward.mean << ','
           << evaluation.reward.standard_deviation() << ','
           << evaluation.length.mean << ','
           << evaluation.length.standard_deviation() << ','
           << static_cast<double>(evaluation.successes) / episodes << ','
           << static_cast<double>(evaluation.done) / episodes << '\n';
  }
  require(output.good(), "cannot write output file");
}

enum class Experiment { Flat, HDFull, HDPruning, HDRelabel, HDBase };

inline std::string_view experiment_name(Experiment experiment) {
  switch (experiment) {
    case Experiment::Flat: return "gw-flat";
    case Experiment::HDFull: return "gw-hd-full";
    case Experiment::HDPruning: return "gw-hd-pruning";
    case Experiment::HDRelabel: return "gw-hd-relabel";
    case Experiment::HDBase: return "gw-hd-base";
  }
  throw std::runtime_error("unknown experiment");
}

inline std::pair<bool, bool> hd_features(Experiment experiment) {
  switch (experiment) {
    case Experiment::HDFull: return {true, true};
    case Experiment::HDPruning: return {false, true};
    case Experiment::HDRelabel: return {true, false};
    case Experiment::HDBase: return {false, false};
    case Experiment::Flat: break;
  }
  throw std::runtime_error("flat experiment has no HD features");
}

inline std::vector<GridWalk::Config> selected_environments(std::string_view selected, std::span<const GridWalk::Config> all) {
  std::vector<GridWalk::Config> result;
  for (const auto& config : all) {
    if (selected == "all" || selected == config.name) {
      result.push_back(config);
    }
  }
  require(!result.empty(), "unknown environment");
  return result;
}

inline void print_help(
    std::string_view program,
    const Options& defaults,
    bool include_environment) {
  std::cout
    << program << " [options]\n\n"
    << "  --steps N           training steps per run (default: "
    << defaults.total_timesteps << ")\n"
    << "  --eval-interval N   evaluation interval (default: "
    << defaults.eval_interval << ")\n"
    << "  --eval-episodes N   episodes per evaluation (default: "
    << defaults.eval_episodes << ")\n"
    << "  --max-steps N       episode time limit (default: "
    << defaults.max_steps << ")\n"
    << "  --runs N            consecutive seeds (default: "
    << defaults.runs << ")\n"
    << "  --seed N            first training seed (default: "
    << defaults.seed << ")\n"
    << "  --eval-seed N       first evaluation seed (default: "
    << defaults.eval_seed << ")\n";
  if (include_environment) {
    std::cout << "  --env NAME          one environment or all (default: "
              << defaults.env << ")\n";
  }
  std::cout << "  --output PATH       result directory (default: "
            << defaults.output.string() << ")\n";
}

inline void run_standard_case(
    const Options& options,
    Experiment experiment,
    std::span<const GridWalk::Config> environments,
    QLearning::Config flat_config,
    HDAgent<GridWalk>::Config hd_config) {
  const auto name = experiment_name(experiment);
  for (const auto& env_config : selected_environments(options.env, environments)) {
    const GridWalk env(env_config);
    for (std::int64_t run = 0; run < options.runs; ++run) {
      const auto train_seed = options.seed + static_cast<std::uint64_t>(run);
      const auto eval_seed = options.eval_seed + static_cast<std::uint64_t>(run);
      const auto output_dir = options.output / name / env_config.name;
      std::vector<Evaluation> evaluations;
      if (experiment == Experiment::Flat) {
        auto agent = make_flat_agent(env, flat_config);
        evaluations = train(env, agent, options, train_seed, eval_seed);
        write_agent_tables(output_dir, train_seed, agent);
      } else {
        const auto [relabel, pruning] = hd_features(experiment);
        hd_config.high.relabel = relabel;
        hd_config.high.pruning = pruning;
        auto agent = make_hd_agent(env, hd_config);
        evaluations = train(env, agent, options, train_seed, eval_seed);
        write_agent_tables(output_dir, train_seed, agent);
      }

      const auto filename = output_dir / ("seed-" + std::to_string(train_seed) + ".csv");
      write_evaluations(filename, evaluations);
      const auto& final = evaluations.back();
      std::cout << name << ' ' << env_config.name
                << " seed=" << train_seed
                << " success=" << static_cast<double>(final.successes) / static_cast<double>(final.reward.count)
                << " -> " << filename.string() << '\n';
    }
  }
}

inline void run_hindsight_none_case(const Options& options, Experiment experiment, std::span<const GridWalk::Config> environments, HDAgent<GridWalk>::Config hd_config) {
  require(experiment != Experiment::Flat, "flat has no context hindsight");
  const auto base_name = experiment_name(experiment);
  const std::string name = "gw-hindsight-none-" + std::string(base_name.substr(std::string_view{"gw-"}.size()));
  const auto [relabel, pruning] = hd_features(experiment);
  hd_config.high.relabel = relabel;
  hd_config.high.pruning = pruning;
  for (const auto& env_config : selected_environments(options.env, environments)) {
    const GridWalk env(env_config);
    for (std::int64_t run = 0; run < options.runs; ++run) {
      const auto train_seed = options.seed + static_cast<std::uint64_t>(run);
      const auto eval_seed = options.eval_seed + static_cast<std::uint64_t>(run);
      auto agent = make_hd_agent(env, hd_config);
      const auto evaluations = train(env, agent, options, train_seed, eval_seed);
      const auto output_dir = options.output / name / env_config.name;
      write_agent_tables(output_dir, train_seed, agent);
      const auto filename = output_dir / ("seed-" + std::to_string(train_seed) + ".csv");
      write_evaluations(filename, evaluations);
      const auto& final = evaluations.back();
      std::cout << name << ' ' << env_config.name
                << " seed=" << train_seed
                << " success=" << static_cast<double>(final.successes) / static_cast<double>(final.reward.count)
                << " -> " << filename.string() << '\n';
    }
  }
}

}  // namespace hdrl
