#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>
#include <span>
#include <filesystem>
#include <fstream>

#include "hdrl.hpp"

namespace hdrl {

class Table {
public:
  Table(std::size_t rows, std::size_t cols, double initial)
      : rows_(rows), cols_(cols), values_(rows * cols, initial) {
    require(rows > 0 && cols > 0, "empty table");
  }

  std::span<double> row(std::int64_t index) {
    require(index >= 0 && static_cast<std::size_t>(index) < rows_, "invalid table row");
    return {values_.data() + static_cast<std::size_t>(index) * cols_, cols_};
  }

  std::span<const double> row(std::int64_t index) const {
    require(index >= 0 && static_cast<std::size_t>(index) < rows_, "invalid table row");
    return {values_.data() + static_cast<std::size_t>(index) * cols_, cols_};
  }

  double& at(std::int64_t row_index, std::int64_t col_index) {
    require(row_index >= 0 && static_cast<std::size_t>(row_index) < rows_, "invalid table row");
    require(col_index >= 0 && static_cast<std::size_t>(col_index) < cols_, "invalid table column");
    return values_[static_cast<std::size_t>(row_index) * cols_ + static_cast<std::size_t>(col_index)];
  }

  std::size_t rows() const { return rows_; }
  std::size_t cols() const { return cols_; }

private:
  std::size_t rows_;
  std::size_t cols_;
  std::vector<double> values_;
};

inline void write_table(const std::filesystem::path& filename, const Table& table) {
  std::filesystem::create_directories(filename.parent_path());
  std::ofstream output(filename);
  require(output.good(), "cannot open table output file");
  output << "row";
  for (std::size_t col = 0; col < table.cols(); ++col) {
    output << ",a" << col;
  }
  output << '\n' << std::setprecision(17);
  for (std::size_t row = 0; row < table.rows(); ++row) {
    output << row;
    for (double value : table.row(static_cast<std::int64_t>(row))) {
      output << ',' << value;
    }
    output << '\n';
  }
  require(output.good(), "cannot write table output file");
}

inline std::int64_t argmax(std::span<const double> values) {
  require(!values.empty(), "argmax of empty range");
  std::int64_t best = 0;
  for (std::size_t i = 1; i < values.size(); ++i) {
    if (values[i] > values[static_cast<std::size_t>(best)]) {
      best = static_cast<std::int64_t>(i);
    }
  }
  return best;
}

inline std::int64_t masked_argmax(std::span<const double> values, std::span<const double> mask) {
  require(values.size() == mask.size(), "mask size mismatch");
  std::int64_t best = -1;
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (mask[i] > 0.0 &&
        (best < 0 || values[i] > values[static_cast<std::size_t>(best)])) {
      best = static_cast<std::int64_t>(i);
    }
  }
  require(best >= 0, "all actions are masked");
  return best;
}

inline double max_value(std::span<const double> values) {
  return values[static_cast<std::size_t>(argmax(values))];
}

inline double masked_max(std::span<const double> values, std::span<const double> mask) {
  return values[static_cast<std::size_t>(masked_argmax(values, mask))];
}

inline std::int64_t weighted_choice(RNG& rng, std::span<const double> weights) {
  double total = 0.0;
  for (double weight : weights) {
    require(std::isfinite(weight) && weight >= 0.0, "invalid action weight");
    total += weight;
  }
  require(total > 0.0, "all action weights are zero");
  const double draw = rng.uniform() * total;
  double cumulative = 0.0;
  for (std::size_t i = 0; i < weights.size(); ++i) {
    cumulative += weights[i];
    if (draw < cumulative) {
      return static_cast<std::int64_t>(i);
    }
  }
  for (std::size_t i = weights.size(); i-- > 0;) {
    if (weights[i] > 0.0) {
      return static_cast<std::int64_t>(i);
    }
  }
  throw std::runtime_error("weighted choice failed");
}

}