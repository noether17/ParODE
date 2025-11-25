#include <gtest/gtest.h>

#include <ParODE/State/CudaState.cuh>
#include <limits>

#include "ParODE/Integrator/Leapfrog/Leapfrog.hpp"
#include "ParODE/ParallelExecutor/CudaExecutor.cuh"
#include "ParODE/State/CudaState.cuh"
#include "SinusoidalTest.hpp"

class CudaLeapfrogTest : public testing::Test {
 protected:
  ParODE::CudaExecutor<32> executor{};
};

TEST_F(CudaLeapfrogTest, LeapfrogSinusoidalConsistencyTest) {
  auto test = SinusoidalTest<ParODE::CudaState, double, 2>{};

  static constexpr auto dt = (test.tf - test.t0) / (1 << 10);
  ParODE::Leapfrog::integrate(test.x0, test.t0, test.tf, dt, test, test.output,
                              executor);

  auto const ttol =
      std::numeric_limits<double>::epsilon() * test.output.times().size();
  EXPECT_EQ(1025, test.output.times().size());
  EXPECT_DOUBLE_EQ(0.0, test.output.times().front());
  EXPECT_NEAR(std::numbers::pi,
              test.output.times()[test.output.times().size() / 2], ttol);
  EXPECT_NEAR(2.0 * std::numbers::pi, test.output.times().back(), ttol);

  auto const xtol = ttol * test.output.times().size();
  EXPECT_EQ(1025, test.output.states().size());
  EXPECT_DOUBLE_EQ(test.x0_data[0], test.output.states().front()[0]);
  EXPECT_DOUBLE_EQ(test.x0_data[1], test.output.states().front()[1]);
  EXPECT_NEAR(-test.x0_data[0],
              test.output.states()[test.output.states().size() / 2][0], xtol);
  EXPECT_NEAR(-test.x0_data[1],
              test.output.states()[test.output.states().size() / 2][1], xtol);
  EXPECT_NEAR(test.x0_data[0], test.output.states().back()[0], xtol);
  EXPECT_NEAR(test.x0_data[1], test.output.states().back()[1], xtol);
}
