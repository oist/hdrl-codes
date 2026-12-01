#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <numeric>

namespace hdrl {

inline void require(bool condition, std::string_view message) {
  if (!condition) {
    throw std::runtime_error(std::string(message));
  }
}

class RNG {
public:
  explicit RNG(std::uint64_t seed) : engine_(seed) {}

  std::mt19937_64& engine() { return engine_; }

  bool bernoulli(double probability) {
    require(probability >= 0.0 && probability <= 1.0, "invalid probability");
    return std::bernoulli_distribution{probability}(engine_);
  }

  std::int64_t integer(std::int64_t count) {
    require(count > 0, "empty integer range");
    return std::uniform_int_distribution<std::int64_t>{0, count - 1}(engine_);
  }

  double uniform() {
    return std::uniform_real_distribution<double>{0.0, 1.0}(engine_);
  }

private:
  std::mt19937_64 engine_;
};

struct RunningStats {
  std::int64_t count{};
  double mean{};
  double variance_accumulator{};

  void push(double value) {
    const double delta = value - mean;
    count += 1;
    mean += delta / static_cast<double>(count);
    variance_accumulator += delta * (value - mean);
  }

  double standard_deviation() const {
    return count == 0 ? 0.0 :
      std::sqrt(variance_accumulator / static_cast<double>(count));
  }
};

struct Evaluation {
  std::int64_t timestep{};
  RunningStats reward;
  RunningStats length;
  std::int64_t successes{};
  std::int64_t done{};
};

}  // namespace hdrl
