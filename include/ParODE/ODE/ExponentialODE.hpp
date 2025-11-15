#pragma once

#include <array>
#include <span>

#include "ParODE/ParallelExecutor/ParallelExecutor.hpp"

namespace ParODE {
template <typename ValueType, int n_var>
struct ExponentialODE {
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
