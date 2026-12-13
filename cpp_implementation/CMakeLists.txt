cmake_minimum_required(VERSION 3.16)
project(sensor_fusion_tum6 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Eigen3 3.3 REQUIRED NO_MODULE)

add_library(sf
  src/eskf.cpp
  src/fixed_lag_smoother.cpp
  src/metrics.cpp
  src/tumvi.cpp)
target_include_directories(sf PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(sf PUBLIC Eigen3::Eigen)
if(MSVC)
  target_compile_options(sf PUBLIC /bigobj /permissive-)
else()
  target_compile_options(sf PRIVATE -Wall -Wextra)
endif()

add_executable(replay_tumvi apps/replay_tumvi.cpp)
target_link_libraries(replay_tumvi PRIVATE sf)

add_executable(sim_consistency apps/sim_consistency.cpp)
target_link_libraries(sim_consistency PRIVATE sf)

enable_testing()
add_executable(test_jacobians tests/test_jacobians.cpp)
target_link_libraries(test_jacobians PRIVATE sf)
add_test(NAME jacobians COMMAND test_jacobians)
add_test(NAME sim_consistency COMMAND sim_consistency 3 30)
