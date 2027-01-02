cmake_minimum_required(VERSION 3.16)
project(lbp3-runtime CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(lbp3-runtime
  counters/counters.cpp
  guest/guest_memory.cpp
  kernel/kernel.cpp
  kernel/log.cpp
  platform/linux/linux_platform.cpp
  runtime.cpp
  services/boot_services.cpp
  services/files.cpp
  spu/spu_dma.cpp
)
target_include_directories(lbp3-runtime PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(lbp3-runtime PRIVATE -Wall -Wextra -Werror)

add_executable(lbp3-boot main.cpp)
target_link_libraries(lbp3-boot PRIVATE lbp3-runtime)
target_compile_options(lbp3-boot PRIVATE -Wall -Wextra -Werror)

option(LBP3_BUILD_TESTS "Build host unit tests" ON)
if(LBP3_BUILD_TESTS)
  enable_testing()
  add_executable(lbp3-runtime-tests ../tests/runtime/test_runtime.cpp)
  target_link_libraries(lbp3-runtime-tests PRIVATE lbp3-runtime)
  target_compile_options(lbp3-runtime-tests PRIVATE -Wall -Wextra -Werror)
  add_test(NAME runtime COMMAND lbp3-runtime-tests)
endif()
