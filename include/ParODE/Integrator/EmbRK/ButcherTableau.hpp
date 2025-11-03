#pragma once

#include <concepts>
#include <ranges>

namespace ParODE {
template <typename T>
concept ButcherTableau = requires {
  { T::a } -> std::ranges::contiguous_range;
  { T::b } -> std::ranges::contiguous_range;
  { T::bt } -> std::ranges::contiguous_range;
  { T::p } -> std::convertible_to<std::size_t>;
  { T::pt } -> std::convertible_to<std::size_t>;
  { T::n_stages } -> std::convertible_to<std::size_t>;
};
}  // namespace ParODE
