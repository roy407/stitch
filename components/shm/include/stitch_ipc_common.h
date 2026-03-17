#pragma once

#ifndef STITCH_IPC_COMMON_H
#define STITCH_IPC_COMMON_H

#include <cstdint>
#include <cuda_runtime.h>
#include <sys/types.h>

#define STITCH_IPC_MAGIC 0x5449504B  // "STIPK"
#define STITCH_IPC_VERSION 2  // 升级支持多消费者
#define MAX_RING_SIZE 8
#define MAX_CONSUMERS 4  // 最多 4 个并发消费者
#define IPC_SHM_NAME "/stitch_ipc_ctrl"
#define IPC_SHM_FLAGS (O_CREAT | O_RDWR)
#define IPC_SHM_MODE 0666

/**
 * @brief GPU 帧格式枚举
 */
enum class PixelFormat : uint32_t {
    YUV420 = 0,   // NV12: Y plane + UV combined
    YUV420P = 1   // YUV420P: Y + U + V separate
};

/**
 * @brief 单个 ring 槽位的元数据
 * 大小约 256 字节，放在 POSIX shm 里
 */
typedef struct {
    uint32_t slot_id;                        // [0, ring_size)
    uint64_t frame_id;                       // 全局帧号
    uint64_t pts;                            // PTS（us）
    uint32_t stride_y;                       // Y 平面行跨度
    uint32_t stride_uv;                      // UV 平面行跨度
    volatile uint32_t ready_flag;            // 1=数据写入完成，0=正在写入
    uint64_t publish_seq;                    // 发布序号（单调递增）
    uint64_t timestamp_ns;                   // 发布时刻 (ns)
    
    // CUDA IPC 句柄（每槽导出一次，不变）
    cudaIpcMemHandle_t gpu_mem_handle;       // GPU 显存句柄
    cudaIpcEventHandle_t gpu_event_handle;   // GPU event 句柄
} SlotMetadata;

/**
 * @brief 控制块头部：全局配置信息
 * 所有消费者都读这个头部来了解管道配置
 */
typedef struct {
    uint32_t magic;                    // 0x5449504B (STIPK)
    uint32_t version;                  // 协议版本号
    uint32_t pipeline_id;              // pipeline 标识
    uint32_t gpu_device_id;            // 使用的 GPU ID
    uint32_t frame_width;              // 拼接图宽
    uint32_t frame_height;             // 拼接图高
    PixelFormat pixel_format;          // 像素格式
    uint32_t ring_size;                // ring buffer 槽位总数
    pid_t producer_pid;                // 生产者进程 PID
    uint64_t producer_heartbeat_ns;    // 生产者心跳时间戳 (ns)
} ControlBlockHeader;

/**
 * @brief 单个消费者的状态跟踪（前向声明）
 */
typedef struct {
    uint32_t consumer_id;                    // 消费者 ID (0-3)
    pid_t consumer_pid;                      // 消费者进程 PID
    volatile uint64_t consumer_seq;          // 该消费者消费到的帧号
    volatile uint64_t last_heartbeat_ns;     // 最后心跳时间戳
    volatile uint32_t valid_flag;            // 1=有效, 0=已死亡/空闲
    uint32_t frames_consumed;                // 统计：已消费帧数
    uint64_t padding[2];                     // 对齐到 128 字节
} ConsumerState;

/**
 * @brief 整个共享内存控制块
 * 大小 = 头部 + ring_size * SlotMetadata + 消费者管理区
 * 支持多消费者，约 2.6 KB（非常小）
 */
typedef struct {
    ControlBlockHeader header;
    
    // 发布状态（全局）
    volatile uint64_t latest_publish_seq;    // 最新发布的 seq（全局递增）
    volatile uint32_t latest_slot_id;        // 最新发布的 slot_id
    volatile uint32_t total_frames_published; // 累计发布帧数
    volatile uint32_t total_frames_dropped;  // 累计丢弃帧数
    
    // 多消费者管理（新增）
    volatile uint32_t num_consumers;         // 当前活跃消费者数
    volatile uint32_t next_consumer_id;      // 下一个新消费者的 ID
    volatile uint64_t min_consumer_seq;      // 所有消费者中的最小序列号
    uint32_t padding0[1];
    
    // 消费者状态数组（每个 128 字节，对齐良好）
    ConsumerState consumers[MAX_CONSUMERS];   // 最多 4 个并发消费者
    
    // 环形队列槽位
    SlotMetadata slots[MAX_RING_SIZE];
} SharedMemControlBlock;

/**
 * @brief FrameMetadata：供消费者使用的帧信息
 */
typedef struct {
    uint64_t frame_id;
    uint64_t pts;
    uint32_t width;
    uint32_t height;
    uint32_t stride_y;
    uint32_t stride_uv;
    PixelFormat format;
    uint8_t* gpu_ptr;  // 导入后的 GPU 显存指针
} FrameMetadata;

#endif // STITCH_IPC_COMMON_H
