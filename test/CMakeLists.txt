set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED True)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall -Wextra -Wpedantic -Werror -O3")

add_library(ExponentialTest INTERFACE ExponentialTest.hpp)
target_include_directories(ExponentialTest
  INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}
)
target_link_libraries(ExponentialTest INTERFACE ParODE::ParODE)

add_library(NBodyTest INTERFACE NBodyTest.hpp)
target_include_directories(NBodyTest
  INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}
)
target_link_libraries(NBodyTest INTERFACE ParODE::ParODE)

add_library(SinusoidalTest INTERFACE SinusoidalTest.hpp)
target_include_directories(SinusoidalTest
  INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}
)
target_link_libraries(SinusoidalTest INTERFACE ParODE::ParODE)

add_library(VanDerPolTest INTERFACE VanDerPolTest.hpp)
target_include_directories(VanDerPolTest
  INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}
)
target_link_libraries(VanDerPolTest INTERFACE ParODE::ParODE)

add_executable(SingleThreadedEmbRKTest SingleThreadedEmbRKTest.cpp)
target_link_libraries(SingleThreadedEmbRKTest
  GTest::GTest
  GTest::Main
  ParODE::ParODE
  ExponentialTest
  NBodyTest
  VanDerPolTest
)
add_test(NAME SingleThreadedEmbRKTest COMMAND SingleThreadedEmbRKTest)

add_executable(SingleThreadedLeapfrogTest SingleThreadedLeapfrogTest.cpp)
target_link_libraries(SingleThreadedLeapfrogTest
  GTest::GTest
  GTest::Main
  ParODE::ParODE
  ExponentialTest
  NBodyTest
  VanDerPolTest
)
add_test(NAME SingleThreadedLeapfrogTest COMMAND SingleThreadedLeapfrogTest)

add_executable(ThreadPoolLeapfrogTest ThreadPoolLeapfrogTest.cpp)
target_link_libraries(ThreadPoolLeapfrogTest
  GTest::GTest
  GTest::Main
  ParODE::ParODE
  ExponentialTest
  NBodyTest
  VanDerPolTest
)
add_test(NAME ThreadPoolLeapfrogTest COMMAND ThreadPoolLeapfrogTest)

add_executable(ThreadPoolEmbRKTest ThreadPoolEmbRKTest.cpp)
target_link_libraries(ThreadPoolEmbRKTest
  GTest::GTest
  GTest::Main
  ParODE::ParODE
  ExponentialTest
  NBodyTest
  VanDerPolTest
)
add_test(NAME ThreadPoolEmbRKTest COMMAND ThreadPoolEmbRKTest)

include(CheckLanguage)
check_language(CUDA)
if (CMAKE_CUDA_COMPILER)
  message(STATUS "CUDA is available; including CUDA tests.")
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 20)
  set(CMAKE_CUDA_STANDARD_REQUIRED True)
  set(CMAKE_CUDA_ARCHITECTURES native)
  add_executable(CudaEmbRKTest CudaEmbRKTest.cu)
  target_link_libraries(CudaEmbRKTest
    GTest::GTest
    GTest::Main
    ParODE::ParODE
    ExponentialTest
    NBodyTest
    VanDerPolTest
  )
  add_test(NAME CudaEmbRKTest COMMAND CudaEmbRKTest)

  add_executable(CudaLeapfrogTest CudaLeapfrogTest.cu)
  target_link_libraries(CudaLeapfrogTest
    GTest::GTest
    GTest::Main
    ParODE::ParODE
    ExponentialTest
    NBodyTest
    VanDerPolTest
  )
  add_test(NAME CudaLeapfrogTest COMMAND CudaLeapfrogTest)

  set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} \
    -Xcompiler -Wall \
    -Xcompiler -Wextra \
    -Xcompiler -Werror \
    -Xcompiler -O3 \
    --expt-relaxed-constexpr")
else()
  message(STATUS "CUDA unavailable; skipping CUDA tests.")
endif()
