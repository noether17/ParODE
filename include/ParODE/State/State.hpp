#pragma once

#include <concepts>
#include <span>
#include <type_traits>
#include <utility>

namespace ParODE {
namespace detail {
template <typename T>
concept HasStaticConstexprSize =
    requires { std::integral_constant<std::size_t, T::size()>{}; };

template <typename T>
concept HasMemberConstexprSize =
    requires { std::integral_constant<std::size_t, T{}.size()>{}; };

template <typename T>
concept HasConstexprSize =
    HasStaticConstexprSize<T> or HasMemberConstexprSize<T>;

template <typename T>
struct StateValueTypeHelper;
template <template <typename, std::size_t> typename StateManager, typename T,
          std::size_t N>
struct StateValueTypeHelper<StateManager<T, N>> {
  using value_type = T;
};

template <typename T, std::size_t M>
struct ResizedStateHelper;

template <template <typename, std::size_t> typename StateManager, typename T,
          std::size_t N, std::size_t M>
struct ResizedStateHelper<StateManager<T, N>, M> {
  using type = StateManager<T, M>;
};
}  // namespace detail

template <typename T>
concept State =
    detail::HasConstexprSize<T> and
    requires { typename detail::StateValueTypeHelper<T>; } and
    std::floating_point<
        typename detail::StateValueTypeHelper<T>::value_type> and
    requires(T t) {
      { t.size() } -> std::same_as<std::size_t>;
      {
        t.data()
      } -> std::same_as<typename detail::StateValueTypeHelper<T>::value_type*>;
      {
        std::as_const(t).data()
      } -> std::same_as<
          typename detail::StateValueTypeHelper<T>::value_type const*>;
    };

template <State StateType>
constexpr std::size_t state_size() {
  if constexpr (detail::HasStaticConstexprSize<StateType>) {
    return StateType::size();
  }
  return std::remove_cvref_t<StateType>{}.size();
}

template <State StateType>
using StateValueType = detail::StateValueTypeHelper<StateType>::value_type;

// Free functions for getting a view of a State.
template <State StateType>
constexpr auto span(StateType& state) {
  using value_type = StateValueType<StateType>;
  constexpr auto size = state_size<StateType>();
  return std::span<value_type, size>{state.data(), state.size()};
}
template <State StateType>
constexpr auto span(StateType const& state) {
  using const_value_type = StateValueType<StateType> const;
  constexpr auto size = state_size<StateType>();
  return std::span<const_value_type, size>{state.data(), state.size()};
}

// The span types associated with a StateType can be customized by specializing
// the span() function templates.
template <State StateType>
using StateSpanType = decltype(span(std::declval<StateType&>()));
template <State StateType>
using StateConstSpanType = decltype(span(std::declval<StateType const&>()));

template <State StateType>
constexpr auto copy_to_span(StateType const& state,
                            StateSpanType<StateType> dest) {
  std::copy(state.data(), state.data() + state.size(), dest.data());
}

template <State StateType, std::size_t M>
using ResizedState = detail::ResizedStateHelper<StateType, M>::type;
}  // namespace ParODE
