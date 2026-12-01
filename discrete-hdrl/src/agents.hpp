#pragma once

#include <cstdint>
#include <utility>

#include "hdrl.hpp"
#include "table.hpp"

namespace hdrl {

class QLearning {
public:
  struct Config {
    double alpha;
    double gamma;
    double epsilon;
  };

  QLearning(std::size_t states, std::size_t actions, Config config) : config(config), q(states, actions, 0.0) {}

  std::int64_t sample(std::int64_t state, bool deterministic, RNG& rng) const {
    if (!deterministic && rng.bernoulli(config.epsilon)) {
      return rng.integer(static_cast<std::int64_t>(q.cols()));
    }
    return argmax(q.row(state));
  }

  void update(std::int64_t state, std::int64_t action, std::int64_t next_state, double reward, bool done) {
    const double target = reward + (done ? 0.0 : config.gamma * max_value(q.row(next_state)));
    q.at(state, action) += config.alpha * (target - q.at(state, action));
  }

  const Table& q_table() const { return q; }

private:
  Config config;
  Table q;
};

class HDModule {
public:
  using State = std::int64_t;
  using Command = std::int64_t;
  using Action = std::int64_t;
  
  struct Config {
    bool relabel;
    bool pruning;
    double alpha;
    double gamma;
    double epsilon;
    double pruning_decay;
    double masking_threshold;
  };

  HDModule(std::size_t states, std::size_t commands, std::size_t actions, Config config)
      : num_states(states), num_commands(commands), num_actions(actions), config(config),
        q(states * commands, actions, 0.0), phi(states * commands, actions, 1.0), mask(states * commands, actions, 1.0)
  {}

  std::int64_t sample(State state, Command command, bool deterministic, RNG& rng) const {
    const auto row = row_of(state, command);
    if (!deterministic && rng.bernoulli(config.epsilon)) {
      return config.pruning ? weighted_choice(rng, mask.row(row)) : rng.integer(static_cast<std::int64_t>(num_actions));
    }
    return config.pruning ? masked_argmax(q.row(row), mask.row(row)) : argmax(q.row(row));
  }

  void update(State state, Command command, Action action, State next_state, Command next_command, double reward, bool done) {
    const auto row = row_of(state, command);
    const auto next_row = row_of(next_state, next_command);
    const double next_value = done ? 0.0 : config.gamma * (config.pruning ? masked_max(q.row(next_row), mask.row(next_row)) : max_value(q.row(next_row)));
    const double target = reward + next_value;
    q.at(row, action) += config.alpha * (target - q.at(row, action));
  }

  void prune(State state, Command command, Action selected, Action realized) {
    if (!config.pruning) {
      return;
    }
    const auto row_index = row_of(state, command);
    phi.at(row_index, realized) = 1.0;
    mask.at(row_index, realized) = 1.0;
    if (selected != realized) {
      phi.at(row_index, selected) *= config.pruning_decay;
      if (phi.at(row_index, selected) < config.masking_threshold) {
        phi.at(row_index, selected) = 0.0;
        mask.at(row_index, selected) = 0.0;
      }
    }
  }

  const Table& q_table() const { return q; }
  const Table& phi_table() const { return phi; }

  std::int64_t row_of(State state, Command command) const {
    require(state >= 0 && static_cast<std::size_t>(state) < num_states, "invalid module state");
    require(command >= 0 && static_cast<std::size_t>(command) < num_commands, "invalid module command");
    return command * static_cast<std::int64_t>(num_states) + state;
  }

  std::size_t num_states;
  std::size_t num_commands;
  std::size_t num_actions;
  Config config;
  Table q;
  Table phi;
  Table mask;
};

template<class Env>
class FlatAgent {
public:
  struct Context {
    std::int64_t state{};
    std::int64_t action{};
  };

  struct Sample {
    std::int64_t action;
  };

  FlatAgent(const Env& env, QLearning::Config config) : env(&env), q(env.num_states(), env.num_actions(), config) {}

  void reset(Context& context, const typename Env::Observation&, RNG&) const { context = {}; }

  Sample sample(Context& context, const typename Env::Observation& observation, bool deterministic, RNG& rng) const {
    context.state = env->flat_state(observation);
    context.action = q.sample(context.state, deterministic, rng);
    return {context.action};
  }

  void learn(const Context& context, const typename Env::Step& step, RNG&) {
    q.update(context.state, context.action, env->flat_state(step.observation), step.reward(), step.done());
  }

  const Table& q_table() const { return q.q_table(); }

  const Env* env;
  QLearning q;
};

template<class Env>
class HDAgent {
public:
  using Observation = typename Env::Observation;
  struct Config {
    HDModule::Config high;
    HDModule::Config low;
    double lambda_reward;
    bool all_commands;
  };

  struct Context {
    Observation observation{};
    std::int64_t high_state{};
    std::int64_t low_state{};
    std::int64_t high_action{};
    std::int64_t low_action{};
  };

  struct Sample {
    std::int64_t action;
  };

  HDAgent(const Env& env, Config config)
      : env(&env),
        q_hi(env.num_high_states(), 1, env.num_commands(), config.high),
        q_lo(env.num_low_states(), env.num_commands(), env.num_actions(), config.low),
        lambda_reward(config.lambda_reward),
        all_commands(config.all_commands)
  {}

  HDAgent(const Env& env, Config config, HDModule low)
      : env(&env),
        q_hi(env.num_high_states(), 1, env.num_commands(), config.high),
        q_lo(std::move(low)),
        lambda_reward(config.lambda_reward),
        all_commands(config.all_commands)
  {}

  void reset(Context& context, const Observation& observation, RNG& rng) const {
    context.observation = observation;
    context.high_state = env->high_state(context.observation);
    context.high_action = q_hi.sample(context.high_state, 0, false, rng);
  }

  Sample sample(Context& context, const Observation& observation, bool deterministic, RNG& rng) const {
    context.observation = observation;
    context.high_state = env->high_state(observation);
    context.low_state = env->low_state(observation);
    context.high_action = q_hi.sample(context.high_state, 0, deterministic, rng);
    context.low_action = q_lo.sample(context.low_state, context.high_action, deterministic, rng);
    return {context.low_action};
  }

  void learn(const Context& context, const typename Env::Step& step, RNG&) {
    const auto next_high_state = env->high_state(step.observation);
    const auto next_low_state = env->low_state(step.observation);
    const auto realized = env->realized_command(context.observation, step.observation);
    const auto high_action = q_hi.config.relabel ? realized : context.high_action;
    const auto high_state = context.high_state;
    
    q_hi.update(high_state, 0, high_action, next_high_state, 0, step.rewards[0], step.dones[0]);
    
    const std::int64_t command_begin = all_commands ? 0 : context.high_action;
    const std::int64_t command_end = all_commands ? static_cast<std::int64_t>(env->num_commands()) : context.high_action + 1;
    const double lo_reward = step.rewards[1];
    const bool lo_done = step.dones[1];
    for (std::int64_t command = command_begin; command < command_end; ++command) {
      const double r_command = lambda_reward * static_cast<double>(env->command_distance(command, realized));
      q_lo.update(context.low_state, command, context.low_action, next_low_state, command, lo_reward - r_command, lo_done);
    }
    q_hi.prune(context.high_state, 0, context.high_action, realized);
  }

  const HDModule& low_module() const { return q_lo; }

  const Table& q_table() const { return q_hi.q_table(); }
  const Table& phi_table() const { return q_hi.phi_table(); }

private:
  const Env* env;
  HDModule q_hi;
  HDModule q_lo;
  const double lambda_reward;
  const bool all_commands;
};

template<class Env>
void write_agent_tables(const std::filesystem::path& directory, std::uint64_t seed, const FlatAgent<Env>& agent) {
  write_table(directory / ("seed-" + std::to_string(seed) + "-q.csv"), agent.q_table());
}

template<class Env>
void write_agent_tables(const std::filesystem::path& directory, std::uint64_t seed, const HDAgent<Env>& agent) {
  const auto prefix = "seed-" + std::to_string(seed);
  write_table(directory / (prefix + "-q.csv"), agent.q_table());
  write_table(directory / (prefix + "-phi.csv"), agent.phi_table());
}

}  // namespace hdrl
