cmake_minimum_required(VERSION 3.16)
project(figure5_bandwidth LANGUAGES CXX)

find_package(Threads REQUIRED)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/cann" CACHE PATH "CANN installation path")
set(SOC_VERSION "Ascend910_9382" CACHE STRING "Compatibility with the original launcher; no kernel compilation")

# Figure 5 only needs the original host-side SDMA probe, not the AIV/Mooncake targets.
add_executable(dma_probe dma_probe.cpp)
target_include_directories(dma_probe PRIVATE "${ASCEND_CANN_PACKAGE_PATH}/include")
target_link_directories(dma_probe PRIVATE "${ASCEND_CANN_PACKAGE_PATH}/lib64")
target_link_libraries(dma_probe PRIVATE ascendcl Threads::Threads)
set_target_properties(dma_probe PROPERTIES BUILD_RPATH "${ASCEND_CANN_PACKAGE_PATH}/lib64")
