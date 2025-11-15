#pragma once

#include <array>
#include <cmath>
#include <span>
#include <type_traits>

#include "ParODE/ParallelExecutor/ParallelExecutor.hpp"

namespace ParODE {
template <typename ValueType, std::size_t n_particles>
struct NBodyODE {
  static constexpr auto n_degrees_of_freedom = n_particles * 3;
  static constexpr auto n_var = n_degrees_of_freedom * 2;

  using State = std::array<ValueType, n_var>;
  using StateSpan = std::span<ValueType, n_var>;
  using ConstStateSpan = std::span<ValueType const, n_var>;
  using VectorSpan = std::span<ValueType, n_degrees_of_freedom>;
  using ConstVectorSpan = std::span<ValueType const, n_degrees_of_freedom>;
  static constexpr auto pos(std::span<ValueType, n_var> s) {
    return std::span<ValueType, n_degrees_of_freedom>{s.data(),
                                                      n_degrees_of_freedom};
  }
  static constexpr auto pos(std::span<ValueType const, n_var> s) {
    return std::span<ValueType const, n_degrees_of_freedom>{
        s.data(), n_degrees_of_freedom};
  }
  static constexpr auto vel(std::span<ValueType, n_var> s) {
    return std::span<ValueType, n_degrees_of_freedom>{
        s.data() + n_degrees_of_freedom, n_degrees_of_freedom};
  }
  static constexpr auto vel(std::span<ValueType const, n_var> s) {
    return std::span<ValueType const, n_degrees_of_freedom>{
        s.data() + n_degrees_of_freedom, n_degrees_of_freedom};
  }

  /* Whenever arbitrarily close approaches are possible, a softening parameter
   * is required to prevent forces from becoming too large so that the step size
   * remains reasonable. The softening parameter represents the length scale at
   * which particles appear as diffuse objects. To minimize the physical impact
   * of the softening parameter, choose it to be roughly the separation between
   * two particles in orbit around each other with all other particles scattered
   * to infinity with zero energy. This is a good approximation of the minimum
   * distance of physical interest in the simulation. */
  ValueType softening{};

  constexpr void operator()(auto& exe, ConstStateSpan x, StateSpan dxdt) const {
    call_kernel<detail::init_vel_acc_kernel>(exe, n_degrees_of_freedom, vel(x),
                                             pos(dxdt), vel(dxdt));
    call_kernel<detail::acc_kernel>(exe, n_particles, pos(x), vel(dxdt),
                                    softening * softening);
  }

  constexpr void acc(auto& exe, ConstVectorSpan pos, VectorSpan acc) const {
    call_kernel<detail::zero_vector_kernel>(exe, n_degrees_of_freedom, acc);
    call_kernel<detail::acc_kernel>(exe, n_particles, pos, acc,
                                    softening * softening);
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
                                     VectorSpan acc, double softening_sq) {
      auto xi = pos[3 * i];
      auto yi = pos[3 * i + 1];
      auto zi = pos[3 * i + 2];

      for (std::size_t j = 0; j < n_particles; ++j) {
        if (i == j) {
          continue;
        }
        auto xj = pos[3 * j];
        auto yj = pos[3 * j + 1];
        auto zj = pos[3 * j + 2];

        auto dx = xj - xi;
        auto dy = yj - yi;
        auto dz = zj - zi;
        auto dist_sq = dx * dx + dy * dy + dz * dz +
                       softening_sq;  // Plummer sphere model.
        auto dist = std::sqrt(dist_sq);
        auto denominator = dist * dist_sq;
        auto ax = dx / denominator;
        auto ay = dy / denominator;
        auto az = dz / denominator;

        acc[3 * i] += ax;
        acc[3 * i + 1] += ay;
        acc[3 * i + 2] += az;
      }
    }
  };
};
}  // namespace ParODE
