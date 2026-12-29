cmake_minimum_required(VERSION 3.16)
project(hipatia_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(HIPATIA_SANITIZE "Build with AddressSanitizer and UndefinedBehaviorSanitizer" OFF)

if(CMAKE_BUILD_TYPE STREQUAL "Sanitize")
  set(HIPATIA_SANITIZE ON)
endif()

find_package(OpenMP REQUIRED)
find_package(MPI REQUIRED COMPONENTS CXX)

find_package(PkgConfig QUIET)
if(PkgConfig_FOUND)
  pkg_check_modules(OPENBLAS QUIET openblas)
  pkg_check_modules(LAPACKE QUIET lapacke)
endif()

if(NOT OPENBLAS_FOUND)
  find_library(OPENBLAS_LIBRARY NAMES openblas REQUIRED)
  find_path(OPENBLAS_INCLUDE_DIR NAMES cblas.h PATH_SUFFIXES openblas-pthread openblas)
  set(OPENBLAS_LINK_LIBRARIES ${OPENBLAS_LIBRARY})
  set(OPENBLAS_INCLUDE_DIRS ${OPENBLAS_INCLUDE_DIR})
else()
  set(OPENBLAS_LINK_LIBRARIES ${OPENBLAS_LINK_LIBRARIES} ${OPENBLAS_LIBRARIES})
endif()

if(NOT LAPACKE_FOUND)
  find_library(LAPACKE_LIBRARY NAMES lapacke REQUIRED)
  find_path(LAPACKE_INCLUDE_DIR NAMES lapacke.h)
  set(LAPACKE_LINK_LIBRARIES ${LAPACKE_LIBRARY})
  set(LAPACKE_INCLUDE_DIRS ${LAPACKE_INCLUDE_DIR})
else()
  set(LAPACKE_LINK_LIBRARIES ${LAPACKE_LINK_LIBRARIES} ${LAPACKE_LIBRARIES})
endif()

add_library(hipatia_cpp SHARED
  src/mpi/hipatia_mpi.cpp
  src/view/hipatia_view.cpp
  src/rad/hipatia_rad.cpp
  src/thermal/hipatia_thermal.cpp
)

target_compile_definitions(hipatia_cpp PRIVATE
  OMPI_SKIP_MPICXX=1
  MPICH_SKIP_MPICXX=1
)

target_include_directories(hipatia_cpp PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_include_directories(hipatia_cpp SYSTEM PRIVATE
  ${OPENBLAS_INCLUDE_DIRS}
  ${LAPACKE_INCLUDE_DIRS}
  ${MPI_CXX_INCLUDE_DIRS}
)

target_link_libraries(hipatia_cpp PRIVATE
  ${LAPACKE_LINK_LIBRARIES}
  ${OPENBLAS_LINK_LIBRARIES}
  OpenMP::OpenMP_CXX
  MPI::MPI_CXX
)

add_executable(test_view_sanitize
  tests/test_view_sanitize.cpp
)
target_link_libraries(test_view_sanitize PRIVATE hipatia_cpp OpenMP::OpenMP_CXX)

add_executable(test_rad_sanitize
  tests/test_rad_sanitize.cpp
)
target_link_libraries(test_rad_sanitize PRIVATE hipatia_cpp OpenMP::OpenMP_CXX)

add_executable(test_thermal_sanitize
  tests/test_thermal_sanitize.cpp
)
target_link_libraries(test_thermal_sanitize PRIVATE hipatia_cpp OpenMP::OpenMP_CXX)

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
  target_compile_options(test_rad_sanitize PRIVATE ${HIPATIA_SAN_FLAGS})
  target_link_options(test_rad_sanitize PRIVATE -fsanitize=address,undefined)
  target_compile_options(test_thermal_sanitize PRIVATE ${HIPATIA_SAN_FLAGS})
  target_link_options(test_thermal_sanitize PRIVATE -fsanitize=address,undefined)
else()
  set(HIPATIA_REL_FLAGS -O3 -Wall -Wextra -Werror)
  target_compile_options(hipatia_cpp PRIVATE ${HIPATIA_REL_FLAGS})
  target_compile_options(test_view_sanitize PRIVATE ${HIPATIA_REL_FLAGS})
  target_compile_options(test_rad_sanitize PRIVATE ${HIPATIA_REL_FLAGS})
  target_compile_options(test_thermal_sanitize PRIVATE ${HIPATIA_REL_FLAGS})
endif()
