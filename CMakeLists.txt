cmake_minimum_required(VERSION 3.20)

# ------------------------------------------------------------
# Project configuration
# ------------------------------------------------------------
project(IANE LANGUAGES CXX)

option(IANE_ENABLE_CUDA "Enable CUDA support" ON)
if(IANE_ENABLE_CUDA)
	enable_language(CUDA)
endif()

# Default to C++20 for host and device code
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Enable extended lambdas in CUDA (optional but useful)
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --expt-extended-lambda")

# ------------------------------------------------------------
# IANE header-only interface library
# ------------------------------------------------------------

find_package(Threads REQUIRED)
add_library(iane INTERFACE)
target_link_libraries(iane INTERFACE Threads::Threads)

target_include_directories(iane INTERFACE
	$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)

# Require C++20 for consumers of the headers.
target_compile_features(iane INTERFACE cxx_std_20)
option(IANE_ENABLE_VULKAN "Enable Vulkan image transfers" OFF)
if(IANE_ENABLE_VULKAN)
	find_package(Vulkan REQUIRED)
	add_library(iane_vulkan INTERFACE)
	target_link_libraries(iane_vulkan INTERFACE iane Vulkan::Vulkan)
endif()

# Let CUDA propagate host/device flags correctly for INTERFACE targets
set_target_properties(iane PROPERTIES
	INTERFACE_COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>"
)

option(IANE_ENABLE_FFT "Enable FFTW and optional cuFFT support" OFF)
if(IANE_ENABLE_FFT)
	find_path(IANE_FFTW_INCLUDE_DIR fftw3.h REQUIRED)
	find_library(IANE_FFTW_LIBRARY NAMES fftw3f REQUIRED)
	add_library(iane_fft INTERFACE)
	target_include_directories(iane_fft INTERFACE "${IANE_FFTW_INCLUDE_DIR}")
	target_link_libraries(iane_fft INTERFACE iane "${IANE_FFTW_LIBRARY}")
	if(IANE_ENABLE_CUDA)
		find_package(CUDAToolkit REQUIRED)
		target_link_libraries(iane_fft INTERFACE CUDA::cufft)
	endif()
endif()

# ------------------------------------------------------------
# Options for building tests and tools
# ------------------------------------------------------------
option(IANE_BUILD_TESTS "Build IANE unit tests" ON)
option(IANE_BUILD_EXAMPLES "Build example programs" ON)
option(IANE_BUILD_BENCHMARKS "Build benchmark programs" OFF)

# ------------------------------------------------------------
# Unit tests
# ------------------------------------------------------------
if(IANE_BUILD_TESTS)
	enable_testing()

	find_package(Boost CONFIG REQUIRED COMPONENTS unit_test_framework)

	add_subdirectory(test)
endif()

# ------------------------------------------------------------
# Examples and CLI tools
# ------------------------------------------------------------
if(IANE_BUILD_EXAMPLES)
	add_subdirectory(examples)
endif()

if(IANE_BUILD_BENCHMARKS)
	add_subdirectory(benchmarks)
endif()
