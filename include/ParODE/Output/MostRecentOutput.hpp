#pragma once

#include "ParODE/State/State.hpp"

namespace ParODE {
template <State OutputStateType>
class MostRecentOutput {
 public:
  template <State StateType>
  auto save_state(StateValueType<StateType> t, StateType const& x) {
    time_ = t;
    copy_to_span(x, span(state_));
  }

  auto time() const { return time_; }
  auto const& state() const { return state_; }

 private:
  StateValueType<OutputStateType> time_{};
  OutputStateType state_{};
};
}  // namespace ParODE
