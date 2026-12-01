#pragma once

#include <array>

#include "hdrl.hpp"

namespace hdrl::cartpole {

class CartPole {
public:
  using State = std::array<double, 4>;
  using Observation = std::array<std::int64_t, 4>;

  struct Config {
    std::array<std::int64_t, 4> bins;
    State goal_low;
    State goal_high;
  };

  struct Step {
    State state;
    Observation observation;
    std::array<double, 2> rewards;
    std::array<bool, 2> dones;
    bool success;

    double reward() const {
      double total = 0.0;
      for (double value : rewards) {
        total += value;
      }
      return total;
    }

    bool done() const {
      bool any = false;
      for (bool value : dones) {
        any = any || value;
      }
      return any;
    }
  };

  explicit CartPole(Config config) : bins_(config.bins) {
    goal_low_ = encode(config.goal_low);
    goal_high_ = encode(config.goal_high);
  }

  std::size_t num_states() const {
    std::size_t result = 1;
    for (auto bins : bins_) {
      result *= static_cast<std::size_t>(bins);
    }
    return result;
  }

  static constexpr std::size_t num_actions() { return 3; }
  std::size_t num_high_states() const {
    return static_cast<std::size_t>(bins_[0] * bins_[1]);
  }
  std::size_t num_low_states() const {
    return static_cast<std::size_t>(bins_[2] * bins_[3]);
  }
  static constexpr std::size_t num_commands() { return 5; }

  State reset(RNG& rng) const {
    State state{};
    state[0] = rng.bernoulli(0.5) ? -5.0 : 5.0;
    for (std::size_t i = 0; i < state.size(); ++i) {
      const double initial = kInitLow[i] + rng.uniform() * (kInitHigh[i] - kInitLow[i]);
      if (i == 0) {
        state[i] += initial;
      } else {
        state[i] = initial;
      }
    }
    return state;
  }

  Step step(const State& state, std::int64_t action, RNG&) const {
    require(action >= 0 && action < static_cast<std::int64_t>(num_actions()), "invalid action");
    const double force = -10.0 + 10.0 * static_cast<double>(action);
    const State next_state = integrate(state, force);
    const Observation observation = encode(next_state);

    std::array<bool, 4> boundary_fail{};
    std::array<double, 2> rewards{};
    std::array<bool, 2> dones{};
    for (std::size_t i = 0; i < boundary_fail.size(); ++i) {
      boundary_fail[i] = observation[i] == 0 || observation[i] == bins_[i] - 1;
    }
    const bool success = is_goal(observation);

    rewards[0] += (success ? 10.0 : 0.0) + (boundary_fail[0] ? -10.0 : 0.0) + (boundary_fail[1] ? -10.0 : 0.0);
    rewards[1] += (boundary_fail[2] ? -10.0 : 0.0) + (boundary_fail[3] ? -10.0 : 0.0);

    dones[0] = (success || boundary_fail[0]) || (boundary_fail[1]);
    dones[1] = (boundary_fail[2] || boundary_fail[3]);

    return {
      .state = next_state,
      .observation = observation,
      .rewards = rewards,
      .dones = dones,
      .success = success,
    };
  }

  Observation encode(const State& state) const {
    Observation observation{};
    for (std::size_t i = 0; i < observation.size(); ++i) {
      if (state[i] <= kStateLow[i]) {
        observation[i] = 0;
      } else if (state[i] >= kStateHigh[i]) {
        observation[i] = bins_[i] - 1;
      } else {
        const double t = (state[i] - kStateLow[i]) / (kStateHigh[i] - kStateLow[i]);
        const auto interior_bins = bins_[i] - 2;
        auto index = static_cast<std::int64_t>(t * static_cast<double>(interior_bins));
        if (index >= interior_bins) {
          index = interior_bins - 1;
        }
        observation[i] = 1 + index;
      }
    }
    return observation;
  }

  std::int64_t flat_state(const Observation& observation) const {
    std::int64_t index = 0;
    for (std::size_t i = 0; i < observation.size(); ++i) {
      index = index * bins_[i] + observation[i];
    }
    return index;
  }

  std::int64_t high_state(const Observation& observation) const {
    return observation[0] * bins_[1] + observation[1];
  }

  std::int64_t low_state(const Observation& observation) const {
    return observation[2] * bins_[3] + observation[3];
  }

  static std::int64_t realized_command(const Observation& observation, const Observation& next_observation) {
    const auto delta = next_observation[1] - observation[1];
    require(delta >= -2 && delta <= 2, "velocity delta exceeds command space");
    return delta + 2;
  }

  static std::int64_t command_distance(std::int64_t lhs, std::int64_t rhs) {
    require(lhs >= 0 && lhs < 5 && rhs >= 0 && rhs < 5, "invalid command");
    return std::abs(lhs - rhs);
  }

private:
  static constexpr State kStateLow{-10.0, -6.0, -0.5, -6.0};
  static constexpr State kStateHigh{10.0, 6.0, 0.5, 6.0};
  static constexpr State kInitLow{-0.1, -0.05, -0.02, -0.05};
  static constexpr State kInitHigh{0.1, 0.05, 0.02, 0.05};

  static State integrate(const State& state, double force) {
    constexpr double gravity = 9.8;
    constexpr double cart_mass = 1.0;
    constexpr double pole_mass = 0.1;
    constexpr double pole_half_length = 0.5;
    constexpr double dt = 0.02;
    const auto [position, velocity, angle, angular_velocity] = state;
    const double total_mass = cart_mass + pole_mass;
    const double pole_mass_length = pole_mass * pole_half_length;
    const double sin_theta = std::sin(angle);
    const double cos_theta = std::cos(angle);
    const double temp = (force + pole_mass_length * angular_velocity * angular_velocity * sin_theta) / total_mass;
    const double angle_acc = (gravity * sin_theta - cos_theta * temp) / (pole_half_length * (4.0 / 3.0 - pole_mass * cos_theta * cos_theta / total_mass));
    const double position_acc = temp - pole_mass_length * angle_acc * cos_theta / total_mass;
    return {
      position + dt * velocity,
      velocity + dt * position_acc,
      angle + dt * angular_velocity,
      angular_velocity + dt * angle_acc,
    };
  }

  bool is_goal(const Observation& observation) const {
    for (std::size_t i = 0; i < observation.size(); ++i) {
      if (observation[i] < goal_low_[i] || observation[i] > goal_high_[i]) {
        return false;
      }
    }
    return true;
  }

  std::array<std::int64_t, 4> bins_;
  Observation goal_low_{};
  Observation goal_high_{};
};

} // namespace hdrl::cartpole