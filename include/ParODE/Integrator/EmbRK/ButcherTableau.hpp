#pragma once

#include <concepts>
#include <ranges>

namespace ParODE {
template <typename T>
concept ButcherTableau =
    requires {
      { T::a } -> std::ranges::contiguous_range;
      { T::a[0] } -> std::ranges::contiguous_range;
      { T::b } -> std::ranges::contiguous_range;
      { T::bt } -> std::ranges::contiguous_range;
      { T::p } -> std::convertible_to<std::size_t>;
      { T::pt } -> std::convertible_to<std::size_t>;
      { T::n_stages } -> std::convertible_to<std::size_t>;
    } and (T::a.size() == T::a[0].size()) and
    (T::a.size() == T::b.size() - 1) and (T::b.size() == T::bt.size()) and
    (T::n_stages == T::b.size());
}  // namespace ParODE
