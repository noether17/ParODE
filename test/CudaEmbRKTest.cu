#include <gtest/gtest.h>

#include <limits>

#include "ExponentialTest.hpp"
#include "NBodyTest.hpp"
#include "ParODE/Integrator/EmbRK/DOPRI5.hpp"
#include "ParODE/Integrator/EmbRK/DVERK.hpp"
#include "ParODE/Integrator/EmbRK/EmbRK.hpp"
#include "ParODE/Integrator/EmbRK/HE21.hpp"
#include "ParODE/Integrator/EmbRK/RKF45.hpp"
#include "ParODE/Integrator/EmbRK/RKF78.hpp"
#include "ParODE/Output/RawOutput.hpp"
#include "ParODE/ParallelExecutor/CudaExecutor.cuh"
#include "ParODE/State/CudaState.cuh"
#include "VanDerPolTest.hpp"

class CudaRKEmbeddedTest : public testing::Test {
 protected:
  ParODE::CudaExecutor<32> executor{};
};

/* Consistency tests (testing for double equality) are to ensure no accidental
 * algorithm changes are made during refactoring. These tests are far stricter
 * than the actual requirements. If an intentional change in algorithm results
 * in small differences in output, these values may be updated. */
TEST_F(CudaRKEmbeddedTest, HE21VanDerPolConsistencyTest) {
  auto test = VanDerPolTest<ParODE::CudaState>{};

  ParODE::EmbRK<ParODE::HE21>::integrate(test.x0, test.t0, test.tf, test.atol,
                                         test.rtol, test, test.output,
                                         executor);

  EXPECT_EQ(183012, test.output.times().size());
  EXPECT_DOUBLE_EQ(0.0, test.output.times().front());
  EXPECT_DOUBLE_EQ(0.92749583938957947,
                   test.output.times()[test.output.times().size() / 2]);
  EXPECT_DOUBLE_EQ(2.0, test.output.times().back());

  EXPECT_EQ(183012, test.output.states().size());
  EXPECT_DOUBLE_EQ(2.0, test.output.states().front()[0]);
  EXPECT_DOUBLE_EQ(0.0, test.output.states().front()[1]);
  EXPECT_DOUBLE_EQ(1.5633864957649997,
                   test.output.states()[test.output.states().size() / 2][0]);
  EXPECT_DOUBLE_EQ(-0.74391761303142623,
                   test.output.states()[test.output.states().size() / 2][1]);
  EXPECT_DOUBLE_EQ(0.32331666707212042, test.output.states().back()[0]);
  EXPECT_DOUBLE_EQ(-1.8329745679629208, test.output.states().back()[1]);
}

// This test contains small, but nonzero differences from single-threaded.
TEST_F(CudaRKEmbeddedTest, HE21ExponentialConsistencyTest) {
  auto test = ExponentialTest<ParODE::CudaState>{};

  ParODE::EmbRK<ParODE::HE21>::integrate(test.x0, test.t0, test.tf, test.atol,
                                         test.rtol, test, test.output,
                                         executor);

  EXPECT_EQ(11026, test.output.times().size());
  EXPECT_DOUBLE_EQ(0.0, test.output.times().front());
  EXPECT_DOUBLE_EQ(5.0636296424493379,
                   test.output.times()[test.output.times().size() / 2]);
  EXPECT_DOUBLE_EQ(10.0, test.output.times().back());

  EXPECT_EQ(11026, test.output.states().size());
  EXPECT_DOUBLE_EQ(0.0, test.output.states().front()[0]);
  EXPECT_DOUBLE_EQ(5.0, test.output.states().front()[test.n_var / 2]);
  EXPECT_DOUBLE_EQ(9.0, test.output.states().front()[test.n_var - 1]);
  EXPECT_DOUBLE_EQ(0.0,
                   test.output.states()[test.output.states().size() / 2][0]);
  EXPECT_DOUBLE_EQ(
      790.81720024690196,
      test.output.states()[test.output.states().size() / 2][test.n_var / 2]);
  EXPECT_DOUBLE_EQ(
      1423.4709604444181,
      test.output.states()[test.output.states().size() / 2][test.n_var - 1]);
  EXPECT_DOUBLE_EQ(0.0, test.output.states().back()[0]);
  EXPECT_DOUBLE_EQ(110132.17777934125,
                   test.output.states().back()[test.n_var / 2]);
  EXPECT_DOUBLE_EQ(198237.92000281205,
                   test.output.states().back()[test.n_var - 1]);
}

TEST_F(CudaRKEmbeddedTest, RKF45VanDerPolConsistencyTest) {
  auto test = VanDerPolTest<ParODE::CudaState>{};

  ParODE::EmbRK<ParODE::RKF45>::integrate(test.x0, test.t0, test.tf, test.atol,
                                          test.rtol, test, test.output,
                                          executor);

  EXPECT_EQ(83, test.output.times().size());
  EXPECT_DOUBLE_EQ(0.0, test.output.times().front());
  EXPECT_DOUBLE_EQ(0.65364467697913309,
                   test.output.times()[test.output.times().size() / 2]);
  EXPECT_DOUBLE_EQ(2.0, test.output.times().back());

  EXPECT_EQ(83, test.output.states().size());
  EXPECT_DOUBLE_EQ(2.0, test.output.states().front()[0]);
  EXPECT_DOUBLE_EQ(0.0, test.output.states().front()[1]);
  EXPECT_DOUBLE_EQ(1.7493089059389617,
                   test.output.states()[test.output.states().size() / 2][0]);
  EXPECT_DOUBLE_EQ(-0.61420762229567305,
                   test.output.states()[test.output.states().size() / 2][1]);
  EXPECT_DOUBLE_EQ(0.3233166649781048, test.output.states().back()[0]);
  EXPECT_DOUBLE_EQ(-1.8329745707118286, test.output.states().back()[1]);
}

// This test contains small, but nonzero differences from single-threaded.
TEST_F(CudaRKEmbeddedTest, RKF45ExponentialConsistencyTest) {
  auto test = ExponentialTest<ParODE::CudaState>{};

  ParODE::EmbRK<ParODE::RKF45>::integrate(test.x0, test.t0, test.tf, test.atol,
                                          test.rtol, test, test.output,
                                          executor);

  EXPECT_EQ(50, test.output.times().size());
  EXPECT_DOUBLE_EQ(0.0, test.output.times().front());
  EXPECT_DOUBLE_EQ(5.0888631842530918,
                   test.output.times()[test.output.times().size() / 2]);
  EXPECT_DOUBLE_EQ(10.0, test.output.times().back());

  EXPECT_EQ(50, test.output.states().size());
  EXPECT_DOUBLE_EQ(0.0, test.output.states().front()[0]);
  EXPECT_DOUBLE_EQ(5.0, test.output.states().front()[test.n_var / 2]);
  EXPECT_DOUBLE_EQ(9.0, test.output.states().front()[test.n_var - 1]);
  EXPECT_DOUBLE_EQ(0.0,
                   test.output.states()[test.output.states().size() / 2][0]);
  EXPECT_DOUBLE_EQ(
      811.03335805960103,
      test.output.states()[test.output.states().size() / 2][test.n_var / 2]);
  EXPECT_DOUBLE_EQ(
      1459.8600445072816,
      test.output.states()[test.output.states().size() / 2][test.n_var - 1]);
  EXPECT_DOUBLE_EQ(0.0, test.output.states().back()[0]);
  EXPECT_DOUBLE_EQ(110134.06230636722,
                   test.output.states().back()[test.n_var / 2]);
  EXPECT_DOUBLE_EQ(198241.312151461,
                   test.output.states().back()[test.n_var - 1]);
}

TEST_F(CudaRKEmbeddedTest, DOPRI5VanDerPolConsistencyTest) {
  auto test = VanDerPolTest<ParODE::CudaState>{};

  ParODE::EmbRK<ParODE::DOPRI5>::integrate(test.x0, test.t0, test.tf, test.atol,
                                           test.rtol, test, test.output,
                                           executor);

  EXPECT_EQ(76, test.output.times().size());
  EXPECT_DOUBLE_EQ(0.0, test.output.times().front());
  EXPECT_DOUBLE_EQ(0.6714969756893634,
                   test.output.times()[test.output.times().size() / 2]);
  EXPECT_DOUBLE_EQ(2.0, test.output.times().back());

  EXPECT_EQ(76, test.output.states().size());
  EXPECT_DOUBLE_EQ(2.0, test.output.states().front()[0]);
  EXPECT_DOUBLE_EQ(0.0, test.output.states().front()[1]);
  EXPECT_DOUBLE_EQ(1.7382670271628891,
                   test.output.states()[test.output.states().size() / 2][0]);
  EXPECT_DOUBLE_EQ(-0.62280413462679141,
                   test.output.states()[test.output.states().size() / 2][1]);
  EXPECT_DOUBLE_EQ(0.32331666704309209, test.output.states().back()[0]);
  EXPECT_DOUBLE_EQ(-1.8329745679718148, test.output.states().back()[1]);
}

// This test contains small, but nonzero differences from single-threaded.
TEST_F(CudaRKEmbeddedTest, DOPRI5ExponentialConsistencyTest) {
  auto test = ExponentialTest<ParODE::CudaState>{};

  ParODE::EmbRK<ParODE::DOPRI5>::integrate(test.x0, test.t0, test.tf, test.atol,
                                           test.rtol, test, test.output,
                                           executor);

  EXPECT_EQ(45, test.output.times().size());
  EXPECT_DOUBLE_EQ(0.0, test.output.times().front());
  EXPECT_DOUBLE_EQ(4.9896555947727883,
                   test.output.times()[test.output.times().size() / 2]);
  EXPECT_DOUBLE_EQ(10.0, test.output.times().back());

  EXPECT_EQ(45, test.output.states().size());
  EXPECT_DOUBLE_EQ(0.0, test.output.states().front()[0]);
  EXPECT_DOUBLE_EQ(5.0, test.output.states().front()[test.n_var / 2]);
  EXPECT_DOUBLE_EQ(9.0, test.output.states().front()[test.n_var - 1]);
  EXPECT_DOUBLE_EQ(0.0,
                   test.output.states()[test.output.states().size() / 2][0]);
  EXPECT_DOUBLE_EQ(
      734.42960844961965,
      test.output.states()[test.output.states().size() / 2][test.n_var / 2]);
  EXPECT_DOUBLE_EQ(
      1321.9732952093148,
      test.output.states()[test.output.states().size() / 2][test.n_var - 1]);
  EXPECT_DOUBLE_EQ(0.0, test.output.states().back()[0]);
  EXPECT_DOUBLE_EQ(110132.46804595251,
                   test.output.states().back()[test.n_var / 2]);
  EXPECT_DOUBLE_EQ(198238.44248271445,
                   test.output.states().back()[test.n_var - 1]);
}

TEST_F(CudaRKEmbeddedTest, DVERKVanDerPolConsistencyTest) {
  auto test = VanDerPolTest<ParODE::CudaState>{};

  ParODE::EmbRK<ParODE::DVERK>::integrate(test.x0, test.t0, test.tf, test.atol,
                                          test.rtol, test, test.output,
                                          executor);

  EXPECT_EQ(42, test.output.times().size());
  EXPECT_DOUBLE_EQ(0.0, test.output.times().front());
  EXPECT_DOUBLE_EQ(0.6633134538972123,
                   test.output.times()[test.output.times().size() / 2]);
  EXPECT_DOUBLE_EQ(2.0, test.output.times().back());

  EXPECT_EQ(42, test.output.states().size());
  EXPECT_DOUBLE_EQ(2.0, test.output.states().front()[0]);
  EXPECT_DOUBLE_EQ(0.0, test.output.states().front()[1]);
  EXPECT_DOUBLE_EQ(1.7433476889102977,
                   test.output.states()[test.output.states().size() / 2][0]);
  EXPECT_DOUBLE_EQ(-0.61887401627929084,
                   test.output.states()[test.output.states().size() / 2][1]);
  EXPECT_DOUBLE_EQ(0.32331666651502444, test.output.states().back()[0]);
  EXPECT_DOUBLE_EQ(-1.8329745684699745, test.output.states().back()[1]);
}

TEST_F(CudaRKEmbeddedTest, DVERKExponentialConsistencyTest) {
  auto test = ExponentialTest<ParODE::CudaState>{};

  ParODE::EmbRK<ParODE::DVERK>::integrate(test.x0, test.t0, test.tf, test.atol,
                                          test.rtol, test, test.output,
                                          executor);

  EXPECT_EQ(32, test.output.times().size());
  EXPECT_DOUBLE_EQ(0.0, test.output.times().front());
  EXPECT_DOUBLE_EQ(5.1178634788750603,
                   test.output.times()[test.output.times().size() / 2]);
  EXPECT_DOUBLE_EQ(10.0, test.output.times().back());

  EXPECT_EQ(32, test.output.states().size());
  EXPECT_DOUBLE_EQ(0.0, test.output.states().front()[0]);
  EXPECT_DOUBLE_EQ(5.0, test.output.states().front()[test.n_var / 2]);
  EXPECT_DOUBLE_EQ(9.0, test.output.states().front()[test.n_var - 1]);
  EXPECT_DOUBLE_EQ(0.0,
                   test.output.states()[test.output.states().size() / 2][0]);
  EXPECT_DOUBLE_EQ(
      834.89108324038477,
      test.output.states()[test.output.states().size() / 2][test.n_var / 2]);
  EXPECT_DOUBLE_EQ(
      1502.8039498326918,
      test.output.states()[test.output.states().size() / 2][test.n_var - 1]);
  EXPECT_DOUBLE_EQ(0.0, test.output.states().back()[0]);
  EXPECT_DOUBLE_EQ(110132.30512693933,
                   test.output.states().back()[test.n_var / 2]);
  EXPECT_DOUBLE_EQ(198238.14922849069,
                   test.output.states().back()[test.n_var - 1]);
}

TEST_F(CudaRKEmbeddedTest, RKF78VanDerPolConsistencyTest) {
  auto test = VanDerPolTest<ParODE::CudaState>{};

  ParODE::EmbRK<ParODE::RKF78>::integrate(test.x0, test.t0, test.tf, test.atol,
                                          test.rtol, test, test.output,
                                          executor);

  EXPECT_EQ(15, test.output.times().size());
  EXPECT_DOUBLE_EQ(0.0, test.output.times().front());
  EXPECT_DOUBLE_EQ(0.72815440043062785,
                   test.output.times()[test.output.times().size() / 2]);
  EXPECT_DOUBLE_EQ(2.0, test.output.times().back());

  EXPECT_EQ(15, test.output.states().size());
  EXPECT_DOUBLE_EQ(2.0, test.output.states().front()[0]);
  EXPECT_DOUBLE_EQ(0.0, test.output.states().front()[1]);
  EXPECT_DOUBLE_EQ(1.7022176470385422,
                   test.output.states()[test.output.states().size() / 2][0]);
  EXPECT_DOUBLE_EQ(-0.64964274849420467,
                   test.output.states()[test.output.states().size() / 2][1]);
  EXPECT_DOUBLE_EQ(0.32331666665543596, test.output.states().back()[0]);
  EXPECT_DOUBLE_EQ(-1.8329745686289227, test.output.states().back()[1]);
}

TEST_F(CudaRKEmbeddedTest, RKF78ExponentialConsistencyTest) {
  auto test = ExponentialTest<ParODE::CudaState>{};

  ParODE::EmbRK<ParODE::RKF78>::integrate(test.x0, test.t0, test.tf, test.atol,
                                          test.rtol, test, test.output,
                                          executor);

  EXPECT_EQ(13, test.output.times().size());
  EXPECT_DOUBLE_EQ(0.0, test.output.times().front());
  EXPECT_DOUBLE_EQ(4.4481779636137997,
                   test.output.times()[test.output.times().size() / 2]);
  EXPECT_DOUBLE_EQ(10.0, test.output.times().back());

  EXPECT_EQ(13, test.output.states().size());
  EXPECT_DOUBLE_EQ(0.0, test.output.states().front()[0]);
  EXPECT_DOUBLE_EQ(5.0, test.output.states().front()[test.n_var / 2]);
  EXPECT_DOUBLE_EQ(9.0, test.output.states().front()[test.n_var - 1]);
  EXPECT_DOUBLE_EQ(0.0,
                   test.output.states()[test.output.states().size() / 2][0]);
  EXPECT_DOUBLE_EQ(
      427.35448790129726,
      test.output.states()[test.output.states().size() / 2][test.n_var / 2]);
  EXPECT_DOUBLE_EQ(
      769.23807822233516,
      test.output.states()[test.output.states().size() / 2][test.n_var - 1]);
  EXPECT_DOUBLE_EQ(0.0, test.output.states().back()[0]);
  EXPECT_DOUBLE_EQ(110131.78807367253,
                   test.output.states().back()[test.n_var / 2]);
  EXPECT_DOUBLE_EQ(198237.21853261057,
                   test.output.states().back()[test.n_var - 1]);
}

TEST_F(CudaRKEmbeddedTest, RKF78NBodyTest) {
  auto test = NBodyTest<ParODE::CudaState>{};

  ParODE::EmbRK<ParODE::RKF78>::integrate(test.x0, test.t0, test.tf, test.atol,
                                          test.rtol, test, test.output,
                                          executor);

  // midpoint requires looser tolerance because errors resulting from
  // differences in the order operations are executed may result in the midpoint
  // being evaluated at a slightly different time.
  auto const midpoint_tol =
      1.657666 * test.tol * test.output.times().size() / 2;
  EXPECT_EQ(172, test.output.times().size());
  EXPECT_DOUBLE_EQ(0.0, test.output.times().front());
  EXPECT_NEAR(3.1699354066499978,
              test.output.times()[test.output.times().size() / 2],
              midpoint_tol);
  EXPECT_DOUBLE_EQ(6.3, test.output.times().back());

  EXPECT_EQ(172, test.output.states().size());
  EXPECT_DOUBLE_EQ(1.657666, test.output.states().front()[0]);
  EXPECT_DOUBLE_EQ(0.439775, test.output.states().front()[3]);
  EXPECT_DOUBLE_EQ(-1.268608, test.output.states().front()[6]);
  EXPECT_DOUBLE_EQ(-1.268608, test.output.states().front()[9]);
  EXPECT_DOUBLE_EQ(0.439775, test.output.states().front()[12]);
  EXPECT_NEAR(-1.657049151812777,
              test.output.states()[test.output.states().size() / 2][0],
              midpoint_tol);
  EXPECT_NEAR(-0.4911121490063145,
              test.output.states()[test.output.states().size() / 2][3],
              midpoint_tol);
  EXPECT_NEAR(1.2323209910919632,
              test.output.states()[test.output.states().size() / 2][6],
              midpoint_tol);
  EXPECT_NEAR(1.3042855418414452,
              test.output.states()[test.output.states().size() / 2][9],
              midpoint_tol);
  EXPECT_NEAR(-0.38844523211431509,
              test.output.states()[test.output.states().size() / 2][12],
              midpoint_tol);
  EXPECT_NEAR(1.6573213121279662, test.output.states().back()[0], test.tol);
  EXPECT_NEAR(0.46802604979077689, test.output.states().back()[3], test.tol);
  EXPECT_NEAR(-1.2481480178176445, test.output.states().back()[6], test.tol);
  EXPECT_NEAR(-1.2883624086182086, test.output.states().back()[9], test.tol);
  EXPECT_NEAR(0.41116306451711232, test.output.states().back()[12], test.tol);
}
