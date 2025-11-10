#pragma once

#include <utility>

#include "ParODE/ParallelExecutor/ParallelExecutor.hpp"
#include "ParODE/State/State.hpp"

namespace ParODE {
struct Leapfrog {
  template <State StateType, typename ODE, typename Output,
            typename ParallelExecutor>
  static void integrate(StateType x0, StateValueType<StateType> t0,
                        StateValueType<StateType> tf,
                        StateValueType<StateType> dt, ODE ode, Output& output,
                        ParallelExecutor& exe) {
    static constexpr auto n_var = x0.size();
    static constexpr auto n_dof = n_var / 2;
    auto const n_steps = static_cast<std::size_t>((tf - t0) / dt + 0.5);
    auto t = t0;
    auto& x = x0;
    output.save_state(t, x);
    auto const pos_span = span(x).template subspan<0, n_dof>();
    auto const vel_span = span(x).template subspan<n_dof, n_dof>();

    auto accelerations = StateType{};
    auto const prev_acc_span = span(accelerations).template subspan<0, n_dof>();
    auto const curr_acc_span =
        span(accelerations).template subspan<n_dof, n_dof>();
    ode.acc(exe, pos_span, prev_acc_span);
    for (std::size_t step_index = 0; step_index < n_steps; ++step_index) {
      call_kernel<detail<StateType>::update_position_kernel>(
          exe, n_dof, dt, pos_span, vel_span, prev_acc_span);
      ode.acc(exe, pos_span, curr_acc_span);
      call_kernel<detail<StateType>::update_velocity_kernel>(
          exe, n_dof, dt, vel_span, prev_acc_span, curr_acc_span);
      call_kernel<detail<StateType>::update_acceleration_kernel>(
          exe, n_dof, prev_acc_span, curr_acc_span);

      t += dt;
      output.save_state(t, x);
    }
  }

  template <State StateType>
  struct detail {
    using ValueType = StateValueType<StateType>;
    static constexpr auto n_var = state_size<StateType>();
    static constexpr auto n_dof = n_var / 2;
    using StateSpan = StateSpanType<StateType>;
    using ConstStateSpan = StateConstSpanType<StateType>;

    using DofSpan =
        decltype(std::declval<StateSpan>().template subspan<0, n_dof>());
    using ConstDofSpan =
        decltype(std::declval<ConstStateSpan>().template subspan<0, n_dof>());

    static constexpr void update_position_kernel(std::size_t i, ValueType dt,
                                                 DofSpan pos, ConstDofSpan vel,
                                                 ConstDofSpan acc) {
      pos[i] += dt * (vel[i] + 0.5 * dt * acc[i]);
    }

    static constexpr void update_velocity_kernel(std::size_t i, ValueType dt,
                                                 DofSpan vel, ConstDofSpan acc0,
                                                 ConstDofSpan acc1) {
      vel[i] += 0.5 * dt * (acc0[i] + acc1[i]);
    }

    static constexpr void update_acceleration_kernel(std::size_t i,
                                                     DofSpan acc0,
                                                     ConstDofSpan acc1) {
      acc0[i] = acc1[i];
    }
  };
};
}  // namespace ParODE
