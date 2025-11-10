#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <numbers>
#include <numeric>

#include "ParODE/ODE/SinusoidalODE.hpp"
#include "ParODE/Output/RawOutput.hpp"
#include "ParODE/State/HeapState.hpp"

template <template <typename, std::size_t> typename StateManager,
          std::floating_point ValueType, std::size_t N>
struct SinusoidalTest : ParODE::SinusoidalODE<ValueType, N> {
  static constexpr auto n_var = 2 * N;
  static constexpr auto angular_frequency = 1.0;
  static constexpr auto initial_phases = [] {
    auto temp = std::array<double, N>{};
    std::iota(temp.begin(), temp.end(), 0.0);
    std::for_each(temp.begin(), temp.end(),
                  [](auto& x) { x *= 2.0 * std::numbers::pi / N; });
    return temp;
  }();
  static constexpr auto amplitudes = [] {
    auto temp = std::array<double, N>{};
    std::iota(temp.begin(), temp.end(), 1.0);
    return temp;
  }();
  static constexpr auto t0 = 0.0;
  static constexpr auto tf = 2.0 * std::numbers::pi / angular_frequency;
  static inline auto const x0_data = [] {
    auto temp = std::array<double, n_var>{};
    for (std::size_t i = 0; i < N; ++i) {
      auto const phase = angular_frequency * t0 + initial_phases[i];
      temp[i] = amplitudes[i] * std::cos(phase);
      temp[i + N] = amplitudes[i] * angular_frequency * std::sin(phase);
    }
    return temp;
  }();
  static inline auto const x0 = StateManager{x0_data};
  static inline auto const xf_reference = [] {
    auto temp = std::array<double, n_var>{};
    for (std::size_t i = 0; i < N; ++i) {
      auto const phase = angular_frequency * tf + initial_phases[i];
      temp[i] = amplitudes[i] * std::cos(phase);
      temp[i + N] = amplitudes[i] * angular_frequency * std::sin(phase);
    }
    return temp;
  }();
  ParODE::RawOutput<ParODE::HeapState<double, n_var>> output{};
};
