#pragma once

#include <concepts>
#include <ranges>
#include <utility>

namespace ParODE {
template <typename T, typename ParallelExecutor, typename ContiguousRange>
concept ODE = std::ranges::contiguous_range<ContiguousRange> and
              requires { typename ContiguousRange::value_type; } and
              std::floating_point<typename ContiguousRange::value_type> and
              requires(T t, ParallelExecutor exe, ContiguousRange cr) {
                { t(exe, cr, cr) } -> std::same_as<void>;
              };
}  // namespace ParODE
