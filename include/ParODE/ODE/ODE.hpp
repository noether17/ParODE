#pragma once

#include <concepts>
#include <ranges>

namespace ParODE {
template <typename T, typename ParallelExecutor, typename StateSpan>
concept ODE = std::ranges::contiguous_range<StateSpan> and
              requires { typename StateSpan::value_type; } and
              std::floating_point<typename StateSpan::value_type> and
              requires(T t, ParallelExecutor exe, StateSpan ss) {
                { t(exe, ss, ss) } -> std::same_as<void>;
              };

template <typename T, typename ParallelExecutor, typename StateSpan,
          typename VectorSpan>
concept LeapfrogIntegrable =
    ODE<T, ParallelExecutor, StateSpan> and
    requires(T t, ParallelExecutor exe, VectorSpan vs) {
      { t(exe, vs, vs) } -> std::same_as<void>;
    } and (StateSpan::extent == 2 * VectorSpan::extent);
}  // namespace ParODE
