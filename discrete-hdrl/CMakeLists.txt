cmake_minimum_required(VERSION 3.21)

project(hdrl_codes LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

function(add_experiment target source)
  add_executable(${target} ${source})
  target_include_directories(${target} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  if(MSVC)
    target_compile_options(${target} PRIVATE /W4)
  else()
    target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
  endif()
endfunction()

add_experiment(gw-standard             src/main-gw-standard.cc)
add_experiment(gw-hindsight-none       src/main-gw-hindsight-none.cc)
add_experiment(gw-goal-change          src/main-gw-goal-change.cc)
add_experiment(gw-lolevel-reuse        src/main-gw-lolevel-reuse.cc)
add_experiment(cartpole-discretized    src/main-cartpole-discretized.cc)

include(CTest)
if(BUILD_TESTING)
  add_test(
    NAME smoke-gw-standard
    COMMAND gw-standard
      --steps 20
      --eval-interval 10
      --eval-episodes 2
      --max-steps 20
      --runs 1
      --env four_rooms-deterministic
      --output ${CMAKE_CURRENT_BINARY_DIR}/test-results)
  add_test(
    NAME smoke-gw-hindsight-none
    COMMAND gw-hindsight-none
      --steps 20
      --eval-interval 10
      --eval-episodes 2
      --max-steps 20
      --runs 1
      --env four_rooms-deterministic
      --output ${CMAKE_CURRENT_BINARY_DIR}/test-results)
  add_test(
    NAME smoke-gw-goal-change
    COMMAND gw-goal-change
      --steps 10
      --eval-interval 10
      --eval-episodes 2
      --max-steps 20
      --runs 1
      --output ${CMAKE_CURRENT_BINARY_DIR}/test-results)
  add_test(
    NAME smoke-gw-lolevel-reuse
    COMMAND gw-lolevel-reuse
      --steps 2000
      --eval-interval 500
      --eval-episodes 2
      --max-steps 20
      --runs 1
      --output ${CMAKE_CURRENT_BINARY_DIR}/test-results)
  add_test(
    NAME smoke-cartpole-discretized
    COMMAND cartpole-discretized
      --steps 20
      --eval-interval 10
      --eval-episodes 2
      --max-steps 20
      --runs 1
      --output ${CMAKE_CURRENT_BINARY_DIR}/test-results)
endif()
