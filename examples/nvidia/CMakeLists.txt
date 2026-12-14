# NVIDIA CUDA Examples CMakeLists

cmake_minimum_required(VERSION 3.18)

# Use CMAKE_CUDA_ARCHITECTURES if set by parent, otherwise set a default
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
    set(CMAKE_CUDA_ARCHITECTURES 70 CACHE STRING "CUDA architectures" FORCE)
    message(STATUS "No CUDA architectures specified, defaulting to sm_70")
endif()

# Matrix multiplication examples
add_executable(matmul_cuda matrix_multiply.cu)
target_link_libraries(matmul_cuda PRIVATE CUDA::cudart)
set_target_properties(matmul_cuda PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}"
)

add_executable(matmul_cuda_shared matrix_multiply_shared.cu)
target_link_libraries(matmul_cuda_shared PRIVATE CUDA::cudart)
set_target_properties(matmul_cuda_shared PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}"
)

add_executable(matmul_cuda_cublas matrix_multiply_cublas.cu)
target_link_libraries(matmul_cuda_cublas PRIVATE
    CUDA::cudart
    CUDA::cublas
)
set_target_properties(matmul_cuda_cublas PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}"
)

# Stencil operation examples
add_executable(stencil_2d_benchmark stencil_2d_benchmark.cu)
target_link_libraries(stencil_2d_benchmark PRIVATE CUDA::cudart)
set_target_properties(stencil_2d_benchmark PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}"
)

add_executable(stencil_2d_tiled_benchmark stencil_2d_tiled_benchmark.cu)
target_link_libraries(stencil_2d_tiled_benchmark PRIVATE CUDA::cudart)
set_target_properties(stencil_2d_tiled_benchmark PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}"
)

add_executable(stencil_2d_compare stencil_2d_tiled_optimized.cu)
target_link_libraries(stencil_2d_compare PRIVATE CUDA::cudart)
set_target_properties(stencil_2d_compare PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}"
)

# Tensor Core WMMA example
add_executable(tensor_core_wmma tensor_core_wmma.cu)
target_link_libraries(tensor_core_wmma PRIVATE CUDA::cudart)
set_target_properties(tensor_core_wmma PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}"
)

# Apply line info flag if enabled
if(ENABLE_LINEINFO)
    target_compile_options(matmul_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
    target_compile_options(matmul_cuda_shared PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
    target_compile_options(matmul_cuda_cublas PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
    target_compile_options(stencil_2d_benchmark PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
    target_compile_options(stencil_2d_tiled_benchmark PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
    target_compile_options(stencil_2d_compare PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
    target_compile_options(tensor_core_wmma PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
endif()

message(STATUS "NVIDIA examples configured with architectures: ${CMAKE_CUDA_ARCHITECTURES}")
