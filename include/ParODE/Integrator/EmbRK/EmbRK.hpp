#pragma once

#include <array>
#include <cmath>
#include <span>
#include <vector>

#include "ParODE/Integrator/EmbRK/ButcherTableau.hpp"
#include "ParODE/ODE/ODE.hpp"
#include "ParODE/ParallelExecutor/ParallelExecutor.hpp"
#include "ParODE/State/State.hpp"

namespace ParODE {
/* This struct template implements the Embedded Runge-Kutta method described in
 * Chapter II Section 4 of Solving Ordinary Differential Equations I by Hairer,
 * et al. */
template <ButcherTableau BT>
struct EmbRK {
  template <typename ODEType, typename Output, typename ParallelExecutor,
            State StateType>
    requires ODE<ODEType, ParallelExecutor, StateSpanType<StateType>>
  static void integrate(StateType x0, StateValueType<StateType> t0,
                        StateValueType<StateType> tf, StateType atol,
                        StateType rtol, ODEType ode, Output& output,
                        ParallelExecutor& exe) {
    static constexpr auto n_var = x0.size();
    static constexpr auto max_step_scale = 6.0;
    static constexpr auto min_step_scale = 0.33;
    static constexpr auto q = std::min(BT::p, BT::pt);
    static auto const safety_factor =
        std::pow(0.38, (1.0 / (1.0 + q)));  // Hairer, page 168.
    auto ks = ResizedState<StateType, BT::n_stages * n_var>{};

    auto dt =
        detail<StateType>::estimate_initial_step(exe, x0, atol, rtol, ode);
    auto t = t0;
    auto x = x0;
    auto temp_state = StateType{};
    auto error_estimate = StateType{};
    auto error_target = StateType{};
    output.save_state(t, x);
    while (t < tf) {
      // evaluate stages
      auto k_stage_view = span(ks).template subspan<0, n_var>();
      ode(exe, span(x0), k_stage_view);
      for (auto stage = 1; stage < BT::n_stages; ++stage) {
        call_kernel<detail<StateType>::rk_stage_kernel>(
            exe, n_var, stage, dt, span(temp_state), span(ks), span(x0));
        k_stage_view = decltype(k_stage_view){ks.data() + stage * n_var, n_var};
        ode(exe, span(temp_state), k_stage_view);
      }

      // advance the state and compute the error estimate
      call_kernel<detail<StateType>::update_state_and_error_kernel>(
          exe, n_var, dt, span(x), span(error_estimate), span(ks), span(x0));

      // estimate error
      call_kernel<detail<StateType>::update_error_target_kernel>(
          exe, n_var, span(error_target), span(atol), span(rtol), span(x),
          span(x0));
      auto scaled_error =
          detail<StateType>::rk_norm(exe, error_estimate, error_target);

      // accept or reject the step
      if (scaled_error <= 1.0) {
        t += dt;
        x0 = x;
        output.save_state(t, x);
      }

      // update step size
      auto dtnew = dt * safety_factor / std::pow(scaled_error, 1.0 / (1.0 + q));
      if (std::abs(dtnew) > max_step_scale * std::abs(dt)) {
        dt *= max_step_scale;
      } else if (std::abs(dtnew) < min_step_scale * std::abs(dt)) {
        dt *= min_step_scale;
      } else if (dtnew / (tf - t0) < 1.0e-12) {
        dt = (tf - t0) * 1.0e-12;
      } else {
        dt = dtnew;
      }

      // detect last step and correct overshooting
      if (t + dt > tf) {
        dt = tf - t;
      }
    }
  }

  template <State StateType>
  struct detail {
    using ValueType = StateValueType<StateType>;
    static constexpr auto n_var = state_size<StateType>();
    using SpanType = StateSpanType<StateType>;
    using ConstSpanType = StateConstSpanType<StateType>;

    static constexpr auto rk_stage_kernel(
        std::size_t i, std::size_t stage, ValueType dt, SpanType temp_state,
        std::span<ValueType const, BT::n_stages * n_var> ks, ConstSpanType x0) {
      constexpr auto a = BT::a;
      temp_state[i] = 0.0;
      for (auto j = 0ul; j < stage; ++j) {
        temp_state[i] += a[stage - 1][j] * ks[j * n_var + i];
      }
      temp_state[i] = x0[i] + temp_state[i] * dt;
    }

    static constexpr auto update_state_and_error_kernel(
        std::size_t i, ValueType dt, SpanType x, SpanType error_estimate,
        std::span<ValueType, BT::n_stages * n_var> ks, ConstSpanType x0) {
      constexpr auto b = BT::b;
      constexpr auto db = [] {
        auto db = BT::b;
        for (auto i = 0; i < BT::n_stages; ++i) {
          db[i] -= BT::bt[i];
        }
        return db;
      }();
      x[i] = 0.0;
      error_estimate[i] = 0.0;
      for (auto j = 0; j < BT::n_stages; ++j) {
        x[i] += b[j] * ks[j * n_var + i];
        error_estimate[i] += db[j] * ks[j * n_var + i];
      }
      x[i] = x0[i] + x[i] * dt;
      error_estimate[i] *= dt;
    }

    static constexpr auto update_error_target_kernel(
        std::size_t i, SpanType error_target, ConstSpanType atol,
        ConstSpanType rtol, ConstSpanType x, ConstSpanType x0) {
      error_target[i] =
          atol[i] + rtol[i] * std::max(std::abs(x[i]), std::abs(x0[i]));
    }

    static constexpr auto scaled_value_squared_kernel(std::size_t i,
                                                      ConstSpanType v,
                                                      ConstSpanType scale) {
      auto scaled_value = v[i] / scale[i];
      return scaled_value * scaled_value;
    }

    static constexpr auto add(ValueType a, ValueType b) { return a + b; }

    /* Hairer, page 168. */
    template <typename ParallelExecutor>
    static auto rk_norm(ParallelExecutor& exe, StateType const& v,
                        StateType const& scale) {
      auto n_var = std::ssize(v);
      return std::sqrt(
          transform_reduce<ValueType, add, scaled_value_squared_kernel>(
              exe, 0.0, n_var, span(v), span(scale)) /
          n_var);
    }

    static constexpr auto compute_error_target_kernel(std::size_t i,
                                                      SpanType error_target,
                                                      ConstSpanType x0,
                                                      ConstSpanType atol,
                                                      ConstSpanType rtol) {
      error_target[i] = std::abs(x0[i]) * rtol[i] + atol[i];
    }

    static constexpr auto euler_step_kernel(std::size_t i, SpanType x1,
                                            ConstSpanType x0, ConstSpanType f0,
                                            ValueType dt0) {
      x1[i] = x0[i] + f0[i] * dt0;
    }

    static constexpr auto difference_kernel(std::size_t i, SpanType df,
                                            ConstSpanType f0) {
      df[i] -= f0[i];
    }

    /* Hairer, page 169. */
    template <typename ODEType, typename ParallelExecutor>
      requires ODE<ODEType, ParallelExecutor, SpanType>
    static auto estimate_initial_step(ParallelExecutor& exe,
                                      StateType const& x0,
                                      StateType const& atol,
                                      StateType const& rtol, ODEType& ode) {
      auto const n_var = std::ssize(x0);

      auto error_target = StateType{};
      call_kernel<compute_error_target_kernel>(
          exe, n_var, span(error_target), span(x0), span(atol), span(rtol));

      auto f0 = StateType{};
      ode(exe, span(x0), span(f0));
      auto d0 = rk_norm(exe, x0, error_target);
      auto d1 = rk_norm(exe, f0, error_target);
      auto dt0 = static_cast<ValueType>(
          (d0 < 1.0e-5 or d1 < 1.0e-5) ? 1.0e-6 : 0.01 * (d0 / d1));

      auto x1 = StateType{};
      call_kernel<euler_step_kernel>(exe, n_var, span(x1), span(x0), span(f0),
                                     dt0);
      auto df = StateType{};
      ode(exe, span(x1), span(df));
      call_kernel<difference_kernel>(exe, n_var, span(df), span(f0));
      auto d2 = rk_norm(exe, df, error_target) / dt0;

      constexpr auto p = BT::p;
      auto dt1 = (std::max(d1, d2) <= static_cast<ValueType>(1.0e-15))
                     ? std::max(static_cast<ValueType>(1.0e-6),
                                dt0 * static_cast<ValueType>(1.0e-3))
                     : std::pow(static_cast<ValueType>(0.01) / std::max(d1, d2),
                                static_cast<ValueType>(1.0 / (1.0 + p)));
      return std::min(static_cast<ValueType>(100.0) * dt0, dt1);
    }
  };
};
}  // namespace ParODE
