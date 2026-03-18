cmake_minimum_required(VERSION 3.10)

project(stitch_ipc LANGUAGES CXX CUDA)

# ============================================================================
# 依赖
# ============================================================================

find_package(CUDAToolkit REQUIRED)

# ============================================================================
# 库：stitch_ipc
# ============================================================================

set(SHM_INCLUDE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/include)
set(SHM_SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src)

set(SHM_SOURCES
    ${SHM_SRC_DIR}/stitch_ipc_producer.cpp
    ${SHM_SRC_DIR}/stitch_ipc_consumer.cpp
)

set(SHM_HEADERS
    ${SHM_INCLUDE_DIR}/stitch_ipc_common.h
    ${SHM_INCLUDE_DIR}/stitch_ipc_producer.h
    ${SHM_INCLUDE_DIR}/stitch_ipc_consumer.h
)

# 创建库
add_library(stitch_ipc SHARED ${SHM_SOURCES} ${SHM_HEADERS})

# 为 stitch_ipc 库明确导出符号（覆盖全局的 hidden 设置）
set_target_properties(stitch_ipc PROPERTIES
    CXX_VISIBILITY_PRESET default
    VISIBILITY_INLINES_HIDDEN OFF
)

target_include_directories(stitch_ipc
    PUBLIC
        ${SHM_INCLUDE_DIR}
    PRIVATE
        ${SHM_SRC_DIR}
)

target_link_libraries(stitch_ipc
    PUBLIC
        CUDA::cudart
    PRIVATE
        rt  # POSIX shm 库
        pthread
)

# C++ 标准
target_compile_features(stitch_ipc PRIVATE cxx_std_17)

# CUDA 设置
set_target_properties(stitch_ipc PROPERTIES
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON
)

# ============================================================================
# 示例可执行文件（可选）
# ============================================================================

# 注意：示例代码是伪代码，实际编译需要补充定义

# add_executable(stitch_producer_example
#     example/producer_example.cpp
# )
# target_link_libraries(stitch_producer_example stitch_ipc)

# add_executable(ai_process
#     example/consumer_example.cpp
# )
# target_link_libraries(ai_process stitch_ipc)

# ============================================================================
# 安装
# ============================================================================

install(TARGETS stitch_ipc
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
)

install(FILES ${SHM_HEADERS} DESTINATION include/stitch_ipc)

# ============================================================================
# 信息输出
# ============================================================================

message(STATUS "Stitch IPC module configured:")
message(STATUS "  - Producer/Consumer libraries")
message(STATUS "  - POSIX shm + CUDA IPC support")
message(STATUS "  - GPU data plane + CPU control plane")
