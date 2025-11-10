#pragma once

#include <concepts>
#include <span>

#include "ParODE/ParallelExecutor/ParallelExecutor.hpp"

namespace ParODE {
template <std::floating_point ValueType, std::size_t n_degrees_of_freedom>
struct SinusoidalODE {
  static constexpr auto n_var = 2 * n_degrees_of_freedom;

  using StateSpan = std::span<ValueType, n_var>;
  using ConstStateSpan = std::span<ValueType const, n_var>;
  using VectorSpan = std::span<ValueType, n_degrees_of_freedom>;
  using ConstVectorSpan = std::span<ValueType const, n_degrees_of_freedom>;

  ValueType angular_frequency{1.0};

  constexpr void operator()(auto& exe, ConstStateSpan pos_vel,
                            StateSpan vel_acc) {
    auto const pos_in = pos_vel.template subspan<0, n_degrees_of_freedom>();
    auto const vel_in =
        pos_vel.template subspan<n_degrees_of_freedom, n_degrees_of_freedom>();
    auto const vel_out = vel_acc.template subspan<0, n_degrees_of_freedom>();
    auto const acc_out =
        vel_acc.template subspan<n_degrees_of_freedom, n_degrees_of_freedom>();

    call_kernel<detail::init_vel_acc_kernel>(exe, n_degrees_of_freedom, vel_in,
                                             vel_out, acc_out);
    call_kernel<detail::acc_kernel>(exe, n_degrees_of_freedom, pos_in, acc_out,
                                    angular_frequency * angular_frequency);
  }

  constexpr void acc(auto& exe, ConstVectorSpan pos, VectorSpan acc) {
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
