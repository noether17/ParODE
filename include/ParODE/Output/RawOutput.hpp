#pragma once

#include <cstring>
#include <vector>

#include "ParODE/State/State.hpp"

namespace ParODE {
template <State OutputStateType>
class RawOutput {
 public:
  // StateType used in computation and OutputStateType may differ, e.g.
  // OutputStateType must store data in system memory, but StateType may store
  // data in video memory.
  template <State StateType>
  auto save_state(StateValueType<StateType> t, StateType const& x) {
    times_.push_back(t);
    states_.push_back({});
    copy_to_span(x, span(states_.back()));
  }

  auto const& times() const { return times_; }
  auto const& states() const { return states_; }

 private:
  std::vector<StateValueType<OutputStateType>> times_{};
  std::vector<OutputStateType> states_{};
};
}  // namespace ParODE
