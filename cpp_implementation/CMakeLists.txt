cmake_minimum_required(VERSION 3.16)
project(sensor_fusion_tum6 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Eigen: an installed package (Eigen3Config.cmake), or a plain source/header tree via -DEIGEN3_INCLUDE_DIR=...
find_package(Eigen3 3.3 QUIET NO_MODULE)
if(NOT TARGET Eigen3::Eigen)
  find_path(EIGEN3_INCLUDE_DIR Eigen/Dense PATH_SUFFIXES eigen3)
  if(NOT EIGEN3_INCLUDE_DIR)
    message(FATAL_ERROR "Eigen not found: set Eigen3_DIR or EIGEN3_INCLUDE_DIR")
  endif()
  add_library(Eigen3::Eigen INTERFACE IMPORTED)
  set_target_properties(Eigen3::Eigen PROPERTIES INTERFACE_INCLUDE_DIRECTORIES "${EIGEN3_INCLUDE_DIR}")
endif()

add_library(sf
  src/eskf.cpp
  src/fail_operational.cpp
  src/faults.cpp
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

add_executable(fail_op_replay apps/fail_op_replay.cpp)
target_link_libraries(fail_op_replay PRIVATE sf)

add_executable(sim_consistency apps/sim_consistency.cpp)
target_link_libraries(sim_consistency PRIVATE sf)

enable_testing()
add_executable(test_jacobians tests/test_jacobians.cpp)
target_link_libraries(test_jacobians PRIVATE sf)
add_test(NAME jacobians COMMAND test_jacobians)
add_executable(test_fail_operational tests/test_fail_operational.cpp)
target_link_libraries(test_fail_operational PRIVATE sf)
add_test(NAME fail_operational COMMAND test_fail_operational)
add_test(NAME sim_consistency COMMAND sim_consistency 3 30)
