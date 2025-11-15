#pragma once

#include <numeric>

#include "ParODE/ODE/ExponentialODE.hpp"
#include "ParODE/Output/RawOutput.hpp"
#include "ParODE/State/HeapState.hpp"

// Defines parameters for Exponential test.
template <template <typename, std::size_t> typename StateManager>
struct ExponentialTest : ParODE::ExponentialODE<double, 10> {
  static constexpr auto x0_data = [] {
    auto temp = State{};
    std::iota(temp.begin(), temp.end(), 0.0);
    return temp;
  }();
  static inline auto const x0 = StateManager<double, n_var>{x0_data};
  static constexpr auto t0 = 0.0;
  static constexpr auto tf = 10.0;
  static constexpr auto tol = 1.0e-6;
  static constexpr auto tol_array = [] {
    auto temp = State{};
    std::fill(temp.begin(), temp.end(), tol);
    return temp;
  }();
  static inline auto const atol = StateManager<double, n_var>{tol_array};
  static inline auto const rtol = atol;
  ParODE::RawOutput<ParODE::HeapState<double, n_var>> output{};
};
