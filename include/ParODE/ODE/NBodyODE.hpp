#pragma once

#include <cmath>
#include <span>

#include "ParODE/ParallelExecutor/ParallelExecutor.hpp"

namespace ParODE {
template <typename ValueType, std::size_t n_var>
struct NBodyODE {
  static constexpr auto n_degrees_of_freedom = n_var / 2;
  static constexpr auto n_particles = n_var / 6;

  using state_span = std::span<ValueType, n_var>;
  using const_state_span = std::span<ValueType const, n_var>;
  using vector_span = std::span<ValueType, n_degrees_of_freedom>;
  using const_vector_span = std::span<ValueType const, n_degrees_of_freedom>;

  /* Whenever arbitrarily close approaches are possible, a softening parameter
   * is required to prevent forces from becoming too large so that the step size
   * remains reasonable. The softening parameter represents the length scale at
   * which particles appear as diffuse objects. To minimize the physical impact
   * of the softening parameter, choose it to be roughly the separation between
   * two particles in orbit around each other with all other particles scattered
   * to infinity with zero energy. This is a good approximation of the minimum
   * distance of physical interest in the simulation. */
  ValueType softening{};

  constexpr void operator()(auto& exe, const_state_span pos_vel,
                            state_span vel_acc) const {
    auto const pos_in = pos_vel.template subspan<0, n_degrees_of_freedom>();
    auto const vel_in =
        pos_vel.template subspan<n_degrees_of_freedom, n_degrees_of_freedom>();
    auto const vel_out = vel_acc.template subspan<0, n_degrees_of_freedom>();
    auto const acc_out =
        vel_acc.template subspan<n_degrees_of_freedom, n_degrees_of_freedom>();

    call_kernel<detail::init_vel_acc_kernel>(exe, n_degrees_of_freedom, vel_in,
                                             vel_out, acc_out);
    call_kernel<detail::acc_kernel>(exe, n_particles, pos_in, acc_out,
                                    softening * softening);
  }

  constexpr void acc(auto& exe, const_vector_span pos, vector_span acc) {
    call_kernel<detail::zero_vector_kernel>(exe, n_degrees_of_freedom, acc);
    call_kernel<detail::acc_kernel>(exe, n_particles, pos, acc,
                                    softening * softening);
  }

  struct detail {
    static constexpr void zero_vector_kernel(std::size_t i, vector_span v) {
      v[i] = {};
    }

    static constexpr void init_vel_acc_kernel(std::size_t i,
                                              const_vector_span vel_in,
                                              vector_span vel_out,
                                              vector_span acc_out) {
      vel_out[i] = vel_in[i];
      acc_out[i] = {};
    }

    static constexpr void acc_kernel(std::size_t i, const_vector_span pos,
                                     vector_span acc, double softening_sq) {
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
