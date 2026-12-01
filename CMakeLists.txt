cmake_minimum_required(VERSION 3.22)
project(CERTA LANGUAGES CXX)
option(CERTA_CUDA "Build the optional CUDA backend" OFF)

function(certa_library target)
    set_target_properties(${target} PROPERTIES PREFIX "")
    foreach(kind LIBRARY RUNTIME)
        set_target_properties(${target} PROPERTIES
            ${kind}_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/certa")
        foreach(config DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
            set_target_properties(${target} PROPERTIES
                ${kind}_OUTPUT_DIRECTORY_${config} "${CMAKE_SOURCE_DIR}/certa")
        endforeach()
    endforeach()
endfunction()

add_library(certa_native SHARED core/pdhg.cpp)
target_compile_features(certa_native PRIVATE cxx_std_17)
certa_library(certa_native)

if(CERTA_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    add_library(certa_cuda_native SHARED core/cuda.cu)
    target_link_libraries(certa_cuda_native PRIVATE CUDA::cudart CUDA::cusparse CUDA::cublas)
    set_target_properties(certa_cuda_native PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
    certa_library(certa_cuda_native)
endif()

