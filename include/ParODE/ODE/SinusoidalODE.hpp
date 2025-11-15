#pragma once

#include <array>
#include <concepts>
#include <span>

#include "ParODE/ParallelExecutor/ParallelExecutor.hpp"

namespace ParODE {
template <std::floating_point ValueType, std::size_t n_degrees_of_freedom>
struct SinusoidalODE {
  static constexpr auto n_var = 2 * n_degrees_of_freedom;

  using State = std::array<ValueType, n_var>;
  using StateSpan = std::span<ValueType, n_var>;
  using ConstStateSpan = std::span<ValueType const, n_var>;
  using VectorSpan = std::span<ValueType, n_degrees_of_freedom>;
  using ConstVectorSpan = std::span<ValueType const, n_degrees_of_freedom>;

  ValueType angular_frequency{1.0};

  constexpr void operator()(auto& exe, ConstStateSpan x, StateSpan dxdt) const {
    call_kernel<detail::init_vel_acc_kernel>(exe, n_degrees_of_freedom, vel(x),
                                             pos(dxdt), vel(dxdt));
    call_kernel<detail::acc_kernel>(exe, n_degrees_of_freedom, pos(x),
                                    vel(dxdt),
                                    angular_frequency * angular_frequency);
  }

  constexpr void acc(auto& exe, ConstVectorSpan pos, VectorSpan acc) const {
    call_kernel<detail::zero_vector_kernel>(exe, n_degrees_of_freedom, acc);
    call_kernel<detail::acc_kernel>(exe, n_degrees_of_freedom, pos, acc,
                                    angular_frequency * angular_frequency);
  }

  struct detail {
    static constexpr void zero_vector_kernel(std::size_t i, VectorSpan v) {
      v[i] = {};
    }

    static constexpr void init_vel_acc_kernel(std::size_t i,
                                              ConstVectorSpan vel_in,
                                              VectorSpan vel_out,
                                              VectorSpan acc_out) {
      vel_out[i] = vel_in[i];
      acc_out[i] = {};
    }

    static constexpr void acc_kernel(std::size_t i, ConstVectorSpan pos,
                                     VectorSpan acc, ValueType omega_sq) {
      acc[i] = -omega_sq * pos[i];
    }
  };
};
}  // namespace ParODE
