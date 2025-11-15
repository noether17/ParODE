#pragma once

#include <array>
#include <concepts>
#include <span>

#include "ParODE/ParallelExecutor/ParallelExecutor.hpp"

namespace ParODE {
template <std::floating_point ValueType, std::size_t n_var_>
struct ExponentialODE {
  static constexpr auto n_var = n_var_;
  using State = std::array<ValueType, n_var>;
  using StateSpan = std::span<ValueType, n_var>;
  using ConstStateSpan = std::span<ValueType const, n_var>;

  constexpr void operator()(auto& exe, ConstStateSpan x, StateSpan dxdt) const {
    call_kernel<detail::exp_ode_kernel>(exe, n_var, x, dxdt);
  }

  struct detail {
    static constexpr auto exp_ode_kernel(std::size_t i, ConstStateSpan x,
                                         StateSpan dxdt) {
      dxdt[i] = x[i];
    }
  };
};
}  // namespace ParODE
