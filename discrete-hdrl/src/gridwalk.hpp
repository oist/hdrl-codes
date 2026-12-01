#pragma once

#include <array>
#include <string_view>
#include <span>

#include "hdrl.hpp"

namespace hdrl {

class GridWalk {
public:
  using Mode = std::int64_t;
  using Move = std::int64_t;
  struct Cell {
    bool obstacle;
    bool terminal;
    double reward;
  };

  struct BodyState {
    Mode mode;
    std::int64_t phase;
    std::int64_t offset;
  };

  struct BodyStep {
    BodyState state;
    double reward;
    Mode mode;
  };

  struct WorldState {
    std::int64_t row;
    std::int64_t col;
  };

  struct WorldStep {
    WorldState state;
    double reward;
    bool terminal;
  };

  struct State {
    WorldState world;
    BodyState body;
  };

  using Observation = std::array<std::int64_t, 5>;
  
  Observation observe(const State& state) const {
    return {state.world.row, state.world.col, state.body.mode, state.body.phase, state.body.offset};
  }

  struct Config {
    std::string_view name;
    bool stochastic;
    std::span<const std::string_view> map;
  };

  struct Step {
    State state;
    Observation observation;
    std::array<double, 2> rewards;
    std::array<bool, 2> dones;
    bool success;
    
    double reward() const { double total = 0.0; for (double value : rewards) total += value; return total; }
    bool done() const { bool any = false; for (bool value : dones) any |= value; return any; }
  };

  explicit GridWalk(Config config) : config_(config) {
    const auto map = config_.map;
    require(!map.empty() && !map.front().empty(), "empty map");
    num_rows = map.size();
    num_cols = map.front().size();
    for (std::size_t row = 0; row < map.size(); ++row) {
      require(map[row].size() == num_cols, "ragged map");
      for (std::size_t col = 0; col < map[row].size(); ++col) {
        cells_.push_back(make_cell(map[row][col]));
        if (map[row][col] == 'S') {
          initial_states_.push_back(static_cast<std::int64_t>(row * num_cols + col));
        }
      }
    }
    require(!initial_states_.empty(), "map has no initial state");
  }

  const Config& config() const { return config_; }
  std::size_t num_states() const { return num_rows * num_cols * kNumModes * kNumPhases * kNumOffsets; }
  std::size_t num_actions() const { return kNumTrueActions + kNumFakeActions; }

  State reset(RNG& rng) const {
    const auto index = initial_states_[rng.integer(static_cast<std::int64_t>(initial_states_.size()))];
    const auto phase = rng.integer(static_cast<std::int64_t>(kNumPhases));
    const auto world = WorldState{index / static_cast<std::int64_t>(num_cols), index % static_cast<std::int64_t>(num_cols)};
    const auto body = BodyState{kModeStand, phase, kOffsetCenter};
    return State{world, body};
  }

  Step step(const State& state, std::int64_t action, RNG& rng) const {
    require(action >= 0 && static_cast<std::size_t>(action) < num_actions(), "invalid action");
    const auto body_result = step_body(state.body, action, rng);
    const auto world_result = step_world(state.world, to_move(body_result.mode), rng);
    const auto next_state = State{world_result.state, body_result.state};
    return Step{
      .state = next_state,
      .observation = observe(next_state),
      .rewards = {world_result.reward, body_result.reward},
      .dones = {world_result.terminal, false},
      .success = world_result.terminal && world_result.reward > 0.0,
    };
  }

  std::int64_t flat_state(const Observation& observation) const {
    std::int64_t index = 0;
    const std::array<std::int64_t, 5> sizes{
      static_cast<std::int64_t>(num_rows),
      static_cast<std::int64_t>(num_cols),
      static_cast<std::int64_t>(kNumModes),
      static_cast<std::int64_t>(kNumPhases),
      static_cast<std::int64_t>(kNumOffsets),
    };
    for (std::size_t i = 0; i < sizes.size(); ++i) {
      require(observation[i] >= 0 && observation[i] < sizes[i], "invalid observation");
      index = index * sizes[i] + observation[i];
    }
    return index;
  }

  std::int64_t high_state(const Observation& observation) const {
    return observation[0] * static_cast<std::int64_t>(num_cols) + observation[1];
  }

  static std::int64_t low_state(const Observation& observation) {
    return (observation[2] * static_cast<std::int64_t>(kNumPhases) + observation[3]) * static_cast<std::int64_t>(kNumOffsets) + observation[4];
  }

  std::size_t num_high_states() const { return num_rows * num_cols; }
  static constexpr std::size_t num_low_states() { return kNumModes * kNumPhases * kNumOffsets; }
  static constexpr std::size_t num_commands() { return kCommandBase * kCommandBase; }

  static std::int64_t realized_command(const Observation& observation, const Observation& next_observation) {
    const auto delta_row = next_observation[0] - observation[0];
    const auto delta_col = next_observation[1] - observation[1];
    require(std::abs(delta_row) <= kCommandRadius, "row delta exceeds command space");
    require(std::abs(delta_col) <= kCommandRadius, "column delta exceeds command space");
    return (delta_row + kCommandRadius) * kCommandBase + delta_col + kCommandRadius;
  }

  static std::int64_t command_distance(std::int64_t c1, std::int64_t c2) {
    const auto [c1_row, c1_col] = command_delta(c1);
    const auto [c2_row, c2_col] = command_delta(c2);
    return std::max(std::abs(c1_row - c2_row), std::abs(c1_col - c2_col));
  }

  static std::pair<std::int64_t, std::int64_t> command_delta(std::int64_t command) {
    require(command >= 0 && command < static_cast<std::int64_t>(num_commands()), "invalid command");
    return {command / kCommandBase - kCommandRadius, command % kCommandBase - kCommandRadius};
  }

private:
  static constexpr std::size_t kNumModes       = 6;
  static constexpr std::size_t kNumPhases      = 4;
  static constexpr std::size_t kNumOffsets     = 3;
  static constexpr std::size_t kNumTrueActions = 15;
  static constexpr std::size_t kNumFakeActions = 5;

  static constexpr std::int64_t kOffsetCenter  = 1;
  static constexpr std::int64_t kCommandRadius = 3;
  static constexpr std::int64_t kCommandBase   = 2 * kCommandRadius + 1;

  static constexpr std::int64_t kModeStand = 0;
  static constexpr std::int64_t kModeNorth = 1;
  static constexpr std::int64_t kModeEast  = 2;
  static constexpr std::int64_t kModeWest  = 3;
  static constexpr std::int64_t kModeSouth = 4;
  static constexpr std::int64_t kModeFall  = 5;

  static constexpr std::int64_t kMoveStay  = 0;
  static constexpr std::int64_t kMoveNorth = 1;
  static constexpr std::int64_t kMoveEast  = 2;
  static constexpr std::int64_t kMoveWest  = 3;
  static constexpr std::int64_t kMoveSouth = 4;

  static Cell make_cell(char symbol) {
    switch (symbol) {
      case '.': return {false, false, -0.01};
      case 'S': return {false, false, -0.01};
      case 'G': return {false, true, 10.0};
      case 'W': return {true, false, -0.05};
      case 'P': return {false, true, -10.0};
      default: throw std::runtime_error("unknown map symbol");
    }
  }

  std::int64_t world_state(const Observation& observation) const {
    return observation[0] * static_cast<std::int64_t>(num_cols) + observation[1];
  }

  static BodyState body_state(const Observation& observation) {
    return {
      static_cast<Mode>(observation[2]),
      observation[3],
      observation[4],
    };
  }

  static Move to_move(Mode mode) {
    switch (mode) {
      case kModeNorth: return kMoveNorth;
      case kModeEast:  return kMoveEast;
      case kModeWest:  return kMoveWest;
      case kModeSouth: return kMoveSouth;
      case kModeStand: return kMoveStay;
      case kModeFall:  return kMoveStay;
    }
    throw std::runtime_error("invalid body mode");
  }

  Move drift(Move action, RNG& rng) const {
    if (action == kMoveStay || !rng.bernoulli(config_.stochastic ? 0.1 : 0.0)) {
      return action;
    }
    const bool left_or_right = rng.bernoulli(0.5);
    switch (action) {
      case kMoveNorth: return left_or_right ? kMoveWest : kMoveEast;
      case kMoveEast:  return left_or_right ? kMoveNorth : kMoveSouth;
      case kMoveWest:  return left_or_right ? kMoveSouth : kMoveNorth;
      case kMoveSouth: return left_or_right ? kMoveEast : kMoveWest;
      case kMoveStay:  return kMoveStay;
    }
    throw std::runtime_error("invalid move");
  }

  WorldStep step_world(WorldState state, Move action, RNG& rng) const {
    const Move realized = drift(action, rng);
    constexpr std::array<std::int64_t, 5> delta_row{0, -1, 0, 0, 1};
    constexpr std::array<std::int64_t, 5> delta_col{0, 0, 1, -1, 0};
    const auto move = static_cast<std::size_t>(realized);
    const auto row = state.row + delta_row[move];
    const auto col = state.col + delta_col[move];
    if (row < 0 || row >= static_cast<std::int64_t>(num_rows) || col < 0 || col >= static_cast<std::int64_t>(num_cols)) {
      return {state, -1.0, true};
    }
    const WorldState next_state{row, col};
    const Cell& next_cell = cells_[row * num_cols + col];
    if (next_cell.obstacle) {
      return {state, next_cell.reward, next_cell.terminal};
    }
    return {next_state, next_cell.reward, next_cell.terminal};
  }

  BodyStep step_body(BodyState state, std::int64_t action, RNG& rng) const {
    constexpr std::int64_t offset_lower = 0;
    constexpr std::int64_t offset_upper = 2;
    constexpr double energy_coefficient = -0.001;
    constexpr double mode_coefficient = -0.001;
    constexpr double fall_punishment = -0.02;

    if (action >= static_cast<std::int64_t>(kNumTrueActions)) {
      return {{kModeFall, state.phase, state.offset}, fall_punishment, kModeFall};
    }

    const auto next_mode = static_cast<Mode>(action / 3);
    const auto aimed_offset = state.offset + action % 3 - 1;
    if (aimed_offset < offset_lower || aimed_offset > offset_upper) {
      return {{kModeFall, state.phase, state.offset}, fall_punishment, kModeFall};
    }

    std::int64_t drift_delta = 0;
    if (aimed_offset != offset_lower && aimed_offset != offset_upper && rng.bernoulli(config_.stochastic ? 0.1 : 0.0)) {
      drift_delta = rng.bernoulli(0.5) ? -1 : 1;
    }
    const auto next_phase = (state.phase + 1) % static_cast<std::int64_t>(kNumPhases);
    const auto next_offset = aimed_offset + drift_delta;
    const auto energy_cost = energy_coefficient * static_cast<double>(1 + std::abs(next_offset - kOffsetCenter));
    const auto mode_cost = mode_coefficient * (state.mode != next_mode ? 1.0 : 0.0);

    if (state.mode == kModeFall && next_mode != kModeStand) {
      return {{kModeFall, next_phase, next_offset}, energy_cost, kModeFall};
    }
    return {{next_mode, next_phase, next_offset}, energy_cost + mode_cost, next_mode};
  }

  Config config_;
  std::size_t num_rows{};
  std::size_t num_cols{};
  std::vector<Cell> cells_;
  std::vector<std::int64_t> initial_states_;
};

} // namespace hdrl
