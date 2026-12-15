cmake_minimum_required(VERSION 3.23)
project(engine_kernels LANGUAGES CUDA CXX)

find_package(CUDAToolkit REQUIRED)

add_library(engine_kernels STATIC src/kernels.cu src/gemv.cu src/moe.cu src/hc.cu src/gdn.cu src/qsa.cu src/embed.cu src/moe_q.cu)
set_target_properties(engine_kernels PROPERTIES
    CUDA_STANDARD 20
    CUDA_ARCHITECTURES 89
    POSITION_INDEPENDENT_CODE ON
    OUTPUT_NAME engine_kernels)
target_include_directories(engine_kernels PUBLIC include)
