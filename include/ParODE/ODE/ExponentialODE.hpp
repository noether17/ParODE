#pragma once

#include <span>

#include "ParODE/ParallelExecutor/ParallelExecutor.hpp"

namespace ParODE {
template <typename ValueType, int n_var>
struct ExponentialODE {
  void operator()(auto& exe, std::span<ValueType const, n_var> x,
                  std::span<ValueType, n_var> dxdt) {
    call_kernel<exp_ode_kernel>(exe, n_var, x, dxdt);
  }

  static constexpr auto exp_ode_kernel(std::size_t i,
                                       std::span<ValueType const, n_var> x,
                                       std::span<ValueType, n_var> dxdt) {
    dxdt[i] = x[i];
  }
};
}  // namespace ParODE
