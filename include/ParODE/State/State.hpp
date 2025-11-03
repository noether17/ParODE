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
constexpr std::size_t state_size()
  requires HasConstexprSize<T>
{
  if constexpr (HasStaticConstexprSize<T>) {
    return T::size();
  }
  return std::remove_cvref_t<T>{}.size();
}

template <typename T>
struct state_value_type_helper;
template <template <typename, std::size_t> typename StateManager, typename T,
          std::size_t N>
struct state_value_type_helper<StateManager<T, N>> {
  using type = T;
};
template <typename StateType>
using state_value_type = state_value_type_helper<StateType>::type;
}  // namespace detail

template <typename StateType>
constexpr auto span(StateType& state) {
  using value_type = detail::state_value_type<StateType>;
  constexpr auto size = detail::state_size<StateType>();
  return std::span<value_type, size>{state.data(), state.size()};
}

template <typename StateType>
constexpr auto span(StateType const& state) {
  using const_value_type = detail::state_value_type<StateType> const;
  constexpr auto size = detail::state_size<StateType>();
  return std::span<const_value_type, size>{state.data(), state.size()};
}

template <typename T>
class state_traits;

template <template <typename, std::size_t> typename StateManager, typename T,
          std::size_t N>
class state_traits<StateManager<T, N>> {
  template <typename U>
  static auto deduce_span(U&& u) -> decltype(span(std::forward<U>(u)));

 public:
  using type = StateManager<T, N>;
  using value_type = T;
  static constexpr auto size = N;

  using span_type = decltype(deduce_span(std::declval<type&>()));
  using const_span_type = decltype(deduce_span(std::declval<const type&>()));
};

template <typename StateType>
constexpr auto copy_to_span(StateType const& state,
                            typename state_traits<StateType>::span_type dest) {
  std::copy(state.data(), state.data() + state.size(), dest.data());
}

template <typename T>
concept State = requires {
  typename state_traits<T>;
} && std::floating_point<typename state_traits<T>::value_type> &&
requires(T t) {
  { t.size() } -> std::same_as<std::size_t>;
  { t.data() } -> std::same_as<typename state_traits<T>::value_type*>;
  { std::as_const(t).data() } ->
    std::same_as<typename state_traits<T>::value_type const*>;
} && (requires { std::integral_constant<std::size_t, T{}.size()>{}; } ||
      requires { std::integral_constant<std::size_t, T::size()>{}; }) &&
requires {
  typename state_traits<T>::span_type;
  typename state_traits<T>::const_span_type;
} && requires(T t) {
  { span(t) } -> std::same_as<typename state_traits<T>::span_type>;
  { span(std::as_const(t)) } ->
    std::same_as<typename state_traits<T>::const_span_type>;
};

namespace detail {
template <typename T, std::size_t M>
struct resized_state;

template <template <typename, std::size_t> typename StateManager, typename T,
          std::size_t N, std::size_t M>
  requires State<StateManager<T, N>>
struct resized_state<StateManager<T, N>, M> {
  using type = StateManager<T, M>;
};
}  // namespace detail

template <State StateType, std::size_t M>
using ResizedState = detail::resized_state<StateType, M>::type;
}  // namespace ParODE
