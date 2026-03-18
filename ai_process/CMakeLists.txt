cmake_minimum_required(VERSION 3.10)

project(ai_process LANGUAGES CXX CUDA)

# C++ 标准
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 查找 CUDA
find_package(CUDAToolkit REQUIRED)

# AI 演示程序
add_executable(ai_demo ai_consumer_demo.cpp)

target_include_directories(ai_demo PRIVATE
    ${CMAKE_SOURCE_DIR}/components/shm/include
)

target_link_directories(ai_demo PRIVATE
    ${CMAKE_BINARY_DIR}/components/shm
)

target_link_libraries(ai_demo PRIVATE
    stitch_ipc
    CUDA::cudart
    pthread
    rt
)

# 设置输出目录
set_target_properties(ai_demo PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../build
)

message(STATUS "AI 消费者程序配置完成: ai_demo")
