cmake_minimum_required(VERSION 3.16)
project(hipatia_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(HIPATIA_SANITIZE "Build with AddressSanitizer and UndefinedBehaviorSanitizer" OFF)

if(CMAKE_BUILD_TYPE STREQUAL "Sanitize")
  set(HIPATIA_SANITIZE ON)
endif()

add_library(hipatia_cpp SHARED
  src/view/hipatia_view.cpp
)

target_include_directories(hipatia_cpp PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)

add_executable(test_view_sanitize
  tests/test_view_sanitize.cpp
)

target_link_libraries(test_view_sanitize PRIVATE hipatia_cpp)

if(HIPATIA_SANITIZE)
  set(HIPATIA_SAN_FLAGS
    -O1
    -g
    -Wall
    -Wextra
    -Werror
    -fsanitize=address,undefined
    -fno-omit-frame-pointer
  )
  target_compile_options(hipatia_cpp PRIVATE ${HIPATIA_SAN_FLAGS})
  target_link_options(hipatia_cpp PRIVATE -fsanitize=address,undefined)
  target_compile_options(test_view_sanitize PRIVATE ${HIPATIA_SAN_FLAGS})
  target_link_options(test_view_sanitize PRIVATE -fsanitize=address,undefined)
else()
  set(HIPATIA_REL_FLAGS -O3 -Wall -Wextra -Werror)
  target_compile_options(hipatia_cpp PRIVATE ${HIPATIA_REL_FLAGS})
  target_compile_options(test_view_sanitize PRIVATE ${HIPATIA_REL_FLAGS})
  find_package(OpenMP QUIET)
  if(OpenMP_CXX_FOUND)
    target_link_libraries(hipatia_cpp PRIVATE OpenMP::OpenMP_CXX)
  endif()
endif()
